"""Parse AutoLink tool calls without executing model output."""
import re


# Count unknown calls as invalid even if the turn also contains a valid tool.
_CALL = re.compile(r"^[ \t]*@(\w+)[ \t]*\(", re.M)
_ARG = re.compile(r"(\w+)\s*[:=]\s*(.*)", re.S)


def _arguments(text, start):
    """Split on outer commas only. SQL quotes and parentheses are payload."""
    depth = 1
    parts = []
    pos = start
    while pos < len(text):
        ch = text[pos]
        if text.startswith("--", pos):
            end = text.find("\n", pos + 2)
            if end < 0:
                return None
            pos = end + 1
            continue
        if text.startswith("/*", pos):
            end = text.find("*/", pos + 2)
            if end < 0:
                return None
            pos = end + 2
            continue
        if ch in ("'", '"'):
            quote = ch * 3 if text.startswith(ch * 3, pos) else ch
            pos += len(quote)
            while pos < len(text) and not text.startswith(quote, pos):
                pos += 2 if text[pos] == "\\" else 1
            pos += len(quote)
            continue
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
            if depth == 0:
                parts.append(text[start:pos])
                return pos + 1, parts
        elif ch == "," and depth == 1:
            parts.append(text[start:pos])
            start = pos + 1
        pos += 1
    return None


def _value(raw):
    for quote in ('"""', "'''", '"', "'"):
        if raw.startswith(quote) and raw.endswith(quote) and len(raw) >= 2 * len(quote):
            value = raw[len(quote):-len(quote)]
            return value.replace("\\" + quote, quote)
    return raw


def parse_model_output(output: str):
    lines, actions = [], []
    pos = 0
    while match := _CALL.search(output, pos):
        tool = match[1]
        parsed = _arguments(output, match.end())
        if parsed is None:
            # Keep the unmatched line so the adapter rejects an incomplete turn.
            lines.append(output[match.start():].strip())
            break
        pos, parts = parsed
        lines.append(output[match.start():pos].strip())
        if tool == "stop":
            if len(parts) == 1 and not parts[0].strip():
                actions.append({"tool": "stop"})
        elif tool in ("sql_execution", "sql_draft"):
            # Keep commas in the upstream unquoted SQL form as well.
            query = re.fullmatch(r"query\s*[:=]\s*(.+)", ",".join(parts).strip(), re.S)
            if not query:
                continue
            raw = query[1].strip()
            if raw.startswith(("'", '"')):
                if len(parts) != 1 or _value(raw) == raw:
                    continue
            else:
                # In an unquoted SELECT list "status='ok'" is a projection,
                # whereas a trailing ", limit=5" is a second tool argument.
                body = re.sub(r"^(?:\s|--[^\n]*\n|/\*.*?\*/)*", "", raw, flags=re.S)
                if not re.match(r"(?:select|with)\b", body, re.I):
                    continue
                if len(parts) > 1 and _ARG.fullmatch(parts[-1].strip()) and not re.search(
                        r"\bFROM\b", parts[-1], re.I):
                    continue
            if _value(raw).strip():
                actions.append({"tool": tool, "query": _value(raw)})
        elif tool == "schema_retrieval":
            fields = {}
            for part in parts:
                arg = _ARG.fullmatch(part.strip())
                if not arg or arg[1] in fields or arg[1] not in ("table", "column", "description"):
                    break
                value = _value(arg[2])
                if value == arg[2] or not value.strip():
                    break
                fields[arg[1]] = value
            else:
                if len(fields) == 3:
                    actions.append({"tool": tool, **fields})
    if len(actions) > 1 and any(a["tool"] == "stop" for a in actions):
        return lines, []
    return lines, actions
