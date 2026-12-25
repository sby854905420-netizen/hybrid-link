"""Fail closed on damaged model input without rewriting user text or TeX."""
import json
import re

# These two replacement characters are literal source data in Spider2's
# META_KAGGLE.DATASETTASKS Description sample. Never rewrite model input.
SPIDER_SAMPLE_END = "in the fridge for my next meal \ufffd\ufffd"

# Keep tabs and newlines. Literal byte strings (e.g. bytearray(b'\x01'))
# are valid metadata. Never apply unicode_escape to a decoded prompt.
_DAMAGE = re.compile(
    r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f\ud800-\udfff\ufffd]"
    r"|[ÃÂ][\x80-\xbf]|â€[™œ“”–¦]|ðŸ|ï»¿|锟斤拷|\t(?:ext\{|imes\b)"
)


def verify_prompt(text):
    checked = text.replace(SPIDER_SAMPLE_END, SPIDER_SAMPLE_END[:-2] + "  ") if "\ufffd" in text else text
    match = _DAMAGE.search(checked)
    if match:
        codes = " ".join(f"U+{ord(c):04X}" for c in match[0])
        raise ValueError(f"Damaged prompt text at offset {match.start()} ({codes})")
    text.encode("utf-8", errors="strict")


def verify_messages(messages):
    """Check the decoded model input, including tool observations and history."""
    for msg in messages:
        verify_prompt(msg["content"])
    payload = json.dumps(messages, ensure_ascii=False, allow_nan=False).encode("utf-8")
    if json.loads(payload) != messages:
        raise ValueError("Prompt changed during UTF-8 JSON serialization")
