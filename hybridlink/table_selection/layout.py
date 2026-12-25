"""Compact rendering of column metadata and sample values."""
import json
import re


def pack(value):
    return json.dumps(value, ensure_ascii=False, separators=(',', ':'), allow_nan=False)


def identifier(name):
    # Ordinary SQL identifiers need no decoration in this plain-text prompt.
    return pack(name) if any(c in name for c in '.,|"\r\n\t') or name.strip() != name else name


def _value(x):
    # Keep punctuation inside a literal distinct from separators between samples.
    if isinstance(x, str) and x not in ('', '-', 'null') and x.strip() == x and not any(c in x for c in ',"\n\r\t'):
        return x
    return pack(x)


def _fields(obj, prefix=()):
    for key, item in obj.items():
        path = prefix + (identifier(key),)
        if isinstance(item, dict) and item:
            yield from _fields(item, path)
        else:
            yield '.'.join(path), item


def _escape(cell):
    return cell.replace("|", r"\|").replace("\r", r"\r").replace("\n", r"\n").replace("\t", r"\t")


def cells(name, description):
    if description is None:
        description = "-"
    elif not isinstance(description, str):
        description = pack(description)
    return _escape(name) + "|" + _escape(description)


def _row(name, description, samples):
    return cells(name, description) + "|" + _escape(",".join(samples) or "-")


TYPE = re.compile(
    r"^(?:text|real|int(?:eger)?|smallint|bigint|bigserial|serial|boolean|numeric|decimal|jsonb?|"
    r"varchar|character varying|character|double precision|date|timestamp(?:tz)?|time|inet|\w+_enum)"
    r"(?: (?:without|with) time zone)?(?: array)?(?:\(\d+(?:,\s*\d+)?\))?(?: column)?\.\s+", re.I
)
EXAMPLE = re.compile(r"\s+Example:\s+[^\n]*$", re.I)


def format_example(x):
    # Preserve object structure for nested examples instead of rendering escaped JSON strings.
    if isinstance(x, str) and x.lstrip().startswith(('{', '[')):
        try:
            obj = json.loads(x)
            pack(obj)
            return obj
        except (ValueError, RecursionError):
            pass
    return x


def meaning(value, observed):
    if isinstance(value, dict):
        return {name: meaning(text, False) for name, text in value.items()}
    if isinstance(value, list):
        return [meaning(text, False) for text in value]
    if not isinstance(value, str):
        return value
    text = TYPE.sub('', value.strip())
    # Only remove a conventional terminal example when real samples are shown.
    m = EXAMPLE.search(text)
    if observed and m and m.start() > 0 and not re.search(r'\*\*|\.\s+[A-Z]|\bNULL\b', m.group()):
        text = text[:m.start()].strip()
    return text or None


def examples(rows, column):
    """Keep the first three distinct nonblank values in the first five public rows."""
    values = []
    for row in rows[:5]:
        value = row.get(column)
        if value is None or (isinstance(value, str) and not value.strip()):
            continue
        if value not in values:
            values.append(value)
        if len(values) == 3:
            break
    return values
