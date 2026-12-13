"""Minimal Gemini (models/gemini-4-neon) client for the teacher calls. Needs GEMINI_API_KEY in the environment."""
import json, os, sys, time
from pathlib import Path
import requests

KEY = os.environ["GEMINI_API_KEY"]
MODEL = "models/gemini-4-neon"

def generate(prompt: str, thinking: str = "low", max_tokens: int = 8192, retries: int = 4) -> dict:
    payload = {"contents": [{"role": "user", "parts": [{"text": prompt}]}],
               "generationConfig": {"maxOutputTokens": max_tokens, "thinkingConfig": {"thinkingLevel": thinking, "includeThoughts": True}}}
    for a in range(retries):
        r = requests.post(f"https://generativelanguage.googleapis.com/v1beta/{MODEL}:generateContent",
                          headers={"x-goog-api-key": KEY}, json=payload, timeout=300)
        if r.status_code == 200:
            parts = r.json()["candidates"][0]["content"].get("parts", [])
            thoughts = "".join(p.get("text", "") for p in parts if p.get("thought"))
            text = "".join(p.get("text", "") for p in parts if not p.get("thought"))
            return {"text": text, "thoughts": thoughts, "usage": r.json().get("usageMetadata", {})}
        if r.status_code in (429, 500, 503):
            time.sleep(2 ** a * 3); continue
        raise RuntimeError((r.status_code, r.json().get("error", {}).get("message", "")[:300]))
    raise RuntimeError("retries exhausted")

if __name__ == "__main__":
    print(json.dumps(generate(sys.argv[1]), indent=1)[:3000])
