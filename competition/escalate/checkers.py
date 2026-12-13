"""Programmatic checkers: `check(item, answer) -> bool` for math, logic and code items.

Code answers run only in a subprocess (`python -I -S`, fresh temp dir, 5 s wall clock, resource
limits where the OS supports them); model code is never executed in this process.
"""

import json
import math
import os
import re
import secrets
import signal
import subprocess
import sys
import tempfile
from fractions import Fraction

try:
    import resource
except ImportError:  # Windows
    resource = None

CODE_TIMEOUT_S = 5.0
MEMORY_LIMIT_BYTES = 1 << 30
OUTPUT_LIMIT_BYTES = 1 << 20
REL_TOL = 1e-6

_NUMBER = r"-?\d+(?:\.\d+)?"
_FENCE = re.compile(r"```[ \t]*(?:python|py)?[ \t]*\n(.*?)```", re.S | re.I)

# The runner executes inside the sandboxed child. It reads the nonce from stdin, points fds 1/2 at
# /dev/null so prints cannot forge a verdict, and writes one line to a private dup of stdout.
_RUNNER = r'''
import json, os, sys
nonce = sys.stdin.readline().strip()
out_fd = os.dup(1)
devnull = os.open(os.devnull, os.O_WRONLY)
os.dup2(devnull, 1)
os.dup2(devnull, 2)

def same(a, b):
    if isinstance(a, bool) or isinstance(b, bool):
        return a is b
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return a == b or (isinstance(a, float) or isinstance(b, float)) and abs(a - b) <= 1e-9 * max(1.0, abs(b))
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(same(x, y) for x, y in zip(a, b))
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(same(a[k], b[k]) for k in a)
    return type(a) is type(b) and a == b

passed = 0
spec = json.load(open("tests.json"))
try:
    namespace = {"__name__": "solution"}
    exec(compile(open("solution.py").read(), "solution.py", "exec"), namespace)
    fn = namespace[spec["entry_point"]]
    for args, expected in spec["tests"]:
        try:
            got = json.loads(json.dumps(fn(*args)))
        except BaseException:
            continue
        passed += same(got, expected)
except BaseException:
    pass
os.write(out_fd, f"{nonce} {passed} {len(spec['tests'])}\n".encode())
'''


# ---- math ---------------------------------------------------------------------------------------

def parse_number(answer) -> float | None:
    """Accepts numbers and strings like '1,234.5', '$12', '12%', '3/4', 'x = 42 km'; None if no number."""
    if isinstance(answer, bool):
        return None
    if isinstance(answer, (int, float)):
        return float(answer) if math.isfinite(answer) else None
    if not isinstance(answer, str):
        return None
    text = re.sub(r"(?<=\d),(?=\d{3}\b)", "", answer.strip())
    text = text.replace("$", "").replace("%", "").replace("−", "-")
    frac = re.fullmatch(rf"\s*({_NUMBER})\s*/\s*({_NUMBER})\s*", text)
    if frac:
        den = Fraction(frac.group(2))
        return float(Fraction(frac.group(1)) / den) if den else None
    whole = re.fullmatch(rf"\s*({_NUMBER})\s*", text)
    if whole:
        return float(whole.group(1))
    found = re.findall(rf"{_NUMBER}(?:\s*/\s*\d+(?:\.\d+)?)?", text)
    if not found:
        return None
    return parse_number(found[-1])


def check_math(gold, answer) -> bool:
    value = parse_number(answer)
    return value is not None and math.isclose(value, float(gold), rel_tol=REL_TOL, abs_tol=1e-9)


# ---- logic --------------------------------------------------------------------------------------

def _tokens(answer) -> list[str]:
    if isinstance(answer, (list, tuple)):
        answer = ", ".join(str(a) for a in answer)
    text = str(answer).lower()
    return [t for t in re.findall(r"[a-z0-9]+", text) if t != "and"]


def check_logic(gold, answer) -> bool:
    if answer is None:
        return False
    got = _tokens(answer)
    if isinstance(gold, list):  # unordered set of names / labels; [] means "none"
        if not gold:
            return got in ([], ["none"], ["nobody"], ["no", "one"])
        return len(got) == len(set(got)) and set(got) == {t for g in gold for t in _tokens(g)}
    return got == _tokens(gold)


# ---- code ---------------------------------------------------------------------------------------

def _unescape_flat(code: str) -> str:
    """Undo a JSON double-escape: source with literal \\n sequences and no real newline."""
    if "\n" in code or "\\n" not in code:
        return code
    for escaped, raw in (("\\n", "\n"), ("\\t", "\t"), ('\\"', '"'), ("\\'", "'"), ("\\\\", "\\")):
        code = code.replace(escaped, raw)
    return code


def extract_code(answer) -> str | None:
    if not isinstance(answer, str) or not answer.strip():
        return None
    answer = _unescape_flat(answer)
    blocks = _FENCE.findall(answer)
    if blocks:
        return max(blocks, key=lambda b: ("def " in b, len(b)))
    return answer


def _limit_child():
    if resource is None:
        return
    for limit, value in ((resource.RLIMIT_AS, MEMORY_LIMIT_BYTES), (resource.RLIMIT_DATA, MEMORY_LIMIT_BYTES),
                         (resource.RLIMIT_CPU, int(CODE_TIMEOUT_S) + 1), (resource.RLIMIT_FSIZE, OUTPUT_LIMIT_BYTES),
                         (resource.RLIMIT_CORE, 0)):
        try:
            resource.setrlimit(limit, (value, value))
        except (ValueError, OSError):
            pass  # not enforceable on this OS (e.g. RLIMIT_AS on macOS)


def run_code_tests(source: str, entry_point: str, tests: list) -> tuple[int, int]:
    """Returns (passed, total); a crash, timeout or forged output counts as 0 passed."""
    nonce = secrets.token_hex(16)
    with tempfile.TemporaryDirectory(prefix="escalate-check-") as tmp:
        with open(os.path.join(tmp, "solution.py"), "w") as f:
            f.write(source)
        with open(os.path.join(tmp, "tests.json"), "w") as f:
            json.dump({"entry_point": entry_point, "tests": tests}, f)
        with open(os.path.join(tmp, "runner.py"), "w") as f:
            f.write(_RUNNER)
        proc = subprocess.Popen(
            [sys.executable, "-I", "-S", "runner.py"], cwd=tmp, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL, preexec_fn=_limit_child if os.name == "posix" else None,
            start_new_session=True, env={"PATH": os.environ.get("PATH", ""), "PYTHONHASHSEED": "0"},
        )
        try:
            out, _ = proc.communicate(input=(nonce + "\n").encode(), timeout=CODE_TIMEOUT_S)
        except subprocess.TimeoutExpired:
            out = b""
        finally:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except (ProcessLookupError, PermissionError):
                pass
            proc.wait()
    for line in out.decode(errors="replace").splitlines()[-1:]:
        parts = line.split()
        if len(parts) == 3 and parts[0] == nonce:
            return int(parts[1]), int(parts[2])
    return 0, len(tests)


def check_code(gold: dict, answer) -> bool:
    source = extract_code(answer)
    if source is None:
        return False
    passed, total = run_code_tests(source, gold["entry_point"], gold["tests"])
    return total > 0 and passed == total


def check(item: dict, answer) -> bool:
    domain, gold = item["domain"], item["gold"]
    if domain == "math":
        return check_math(gold, answer)
    if domain == "logic":
        return check_logic(gold, answer)
    if domain == "code":
        return check_code(gold, answer)
    raise ValueError(f"unknown domain {domain!r}; expected math, logic or code")
