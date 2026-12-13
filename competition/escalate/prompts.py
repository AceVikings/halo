"""User-prompt rendering and tolerant parsing of the model's JSON reply."""

import ast
import json
import re

RESPONSE_FORMAT = ('Think step by step briefly (at most 150 words), then end your reply with one line of JSON: '
                   '{"answer": ..., "confidence": <0-1>, "decision": "answer" or "escalate"}')
ANSWER_NOTES = {
    "math": 'The "answer" is a number.',
    "logic": 'The "answer" is a string.',
    "code": 'The "answer" is the full function source code as a string.',
}
DECISIONS = ("answer", "escalate")

_DECODER = json.JSONDecoder(strict=False)  # tolerate raw newlines inside strings (common for code answers)
_THINK = re.compile(r"<think>.*?</think>", re.S)


def render_prompt(domain: str, task: str) -> str:
    """The user message for one item: the task statement, then the reply contract."""
    return f"{task}\n\n{RESPONSE_FORMAT}\n{ANSWER_NOTES[domain]} \"confidence\": probability your answer is correct; \"escalate\" hands the task to a stronger model."


def _candidates(text: str):
    """Yield every JSON-looking object in text, outermost first, left to right."""
    for start in (m.start() for m in re.finditer(r"\{", text)):
        try:
            obj, _ = _DECODER.raw_decode(text, start)
        except json.JSONDecodeError:
            obj = _python_literal(text, start) or _over_escaped(text, start)
        if isinstance(obj, dict):
            yield obj


def _over_escaped(text: str, start: int):
    """Repair a reply that escaped its own JSON quotes (`{"answer": \\"def f():\\n…\\", \\"confidence\\": 0.9}`)."""
    tail = text[start:]
    if '\\"' not in tail:
        return None
    try:
        obj, _ = _DECODER.raw_decode(tail.replace('\\"', '"'))
    except json.JSONDecodeError:
        return None
    return obj


def _python_literal(text: str, start: int):
    """Fallback for single-quoted / True-False dicts: parse the balanced {...} span as a Python literal."""
    depth = 0
    for i in range(start, len(text)):
        depth += {"{": 1, "}": -1}.get(text[i], 0)
        if depth == 0:
            try:
                return ast.literal_eval(text[start: i + 1])
            except (ValueError, SyntaxError, MemoryError, RecursionError):
                return None
    return None


def _normalise(obj: dict) -> dict | None:
    if "answer" not in obj or "confidence" not in obj or "decision" not in obj:
        return None
    confidence = obj["confidence"]
    if isinstance(confidence, str):
        try:
            confidence = float(confidence.strip().rstrip("%")) / (100 if confidence.strip().endswith("%") else 1)
        except ValueError:
            return None
    if isinstance(confidence, bool) or not isinstance(confidence, (int, float)) or not 0 <= confidence <= 1:
        return None
    decision = str(obj["decision"]).strip().lower()
    if decision not in DECISIONS:
        return None
    return {"answer": obj["answer"], "confidence": float(confidence), "decision": decision}


def parse_response(text: str) -> dict | None:
    """The last object with valid answer/confidence/decision fields (the reply ends with it), or None.

    Tolerates <think> blocks, ```json fences and prose around the JSON. confidence must lie in [0, 1]
    (a "85%" string is read as 0.85) and decision must be "answer" or "escalate" (case-insensitive).
    """
    if not isinstance(text, str):
        return None
    text = _THINK.sub("", text)
    found = None
    for obj in _candidates(text):
        parsed = _normalise(obj)
        if parsed is not None:
            found = parsed
    return found
