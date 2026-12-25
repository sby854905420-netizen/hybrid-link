"""Normalize knowledge after JSON decoding and before any whitespace handling."""
import re

FIELDS = ("knowledge", "description", "definition")

# A JSON decoder reads \f, \t and \b as controls when a TeX backslash
# was not doubled. Restore only identifiable commands, never decode the
# entire string a second time (this would corrupt valid TeX and UTF-8).
_COMMAND = re.compile(
    r"\frac(?=\s*\{)|\text(?=\s*\{)|\times(?![A-Za-z])"
    r"|\x08ar(?=\s*\{)|\x08eta(?![A-Za-z])|\x08egin(?=\s*\{)"
)
_ESCAPE = {"\f": r"\f", "\t": r"\t", "\b": r"\b"}
_INVALID = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f\ufffd]|(?<![\w\\])(?:rac|ext|egin)\{")
_CASES = re.compile(r"\\begin\{cases\}(.*?)(?<![\\\w])end\{cases\}", re.S)
_UNICODE = re.compile(r"(?<![\w\\])\\u([0-9a-fA-F]{4})")


def _cases(match):
    # Recover missing escapes only inside an explicitly damaged cases block.
    body = re.sub(r"(?<=\})\s+\\(?=\s+[^&\\]+&)", r" \\\\", match[1])
    return r"\begin{cases}" + body + r"\end{cases}"


def _letter(match):
    char = chr(int(match[1], 16))
    return char if not char.isascii() and char.isalpha() else match[0]


def clean_hint(text):
    """Keep valid whitespace, literal paths and already escaped formulas intact."""
    if not isinstance(text, str) or not text:
        return text
    if "\f" in text or "\t" in text or "\b" in text:
        text = _COMMAND.sub(lambda m: _ESCAPE[m[0][0]] + m[0][1:], text)
        text = re.sub(r"(?<=\\frac\{)sum(?=\s+\\text\{)", r"\\sum", text)
        text = _CASES.sub(_cases, text)
    if r"\u" in text:
        text = _UNICODE.sub(_letter, text)
    if _INVALID.search(text):
        raise ValueError("Unresolved escape damage in knowledge. Check the source before rendering.")
    return text


def definition(row):
    def line(key):
        return " ".join(s.strip() for s in clean_hint(row.get(key) or "").splitlines() if s.strip())

    fields = [line(key) for key in FIELDS]
    return " | ".join(fields) if any(fields) else ""

HINT_HEADER = "Knowledge Name|Description|Definition"


def database_hints(knowledge):
    hints = {}
    for db, entries in (knowledge or {}).items():
        lines = list(filter(None, map(definition, entries)))
        if lines:
            hints[db] = "\n".join([
                f"External knowledge for database {db} only (use if relevant):",
                HINT_HEADER, *lines,
            ])
    return hints


def question_hint(text):
    """Treat missing or whitespace-only evidence as absent. Preserve real evidence verbatim."""
    return text if text and text.strip() else ""


def with_hint(text, hint):
    if not hint:
        return text
    return text + "\n\n" + hint if text else hint
