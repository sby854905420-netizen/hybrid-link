import re


def parse_database(raw, candidates):
    """Prefer an exact name, then accept one distinct candidate mentioned in prose."""
    choices = {d.casefold(): d for d in candidates}
    exact = choices.get(raw.strip().strip("`'\"").casefold())
    if exact is not None:
        return exact

    matches = [name for name in candidates
               if re.search(r"(?<!\w)" + re.escape(name) + r"(?!\w)", raw, re.I)]
    return matches[0] if len(matches) == 1 else None
