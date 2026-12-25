"""Single-column key hypotheses from schema names, order and SQL types only."""
from collections import Counter, defaultdict
from math import isfinite, log1p
import re

_REFERENCE = {"ref", "fk", "link", "pointer"}
_SUFFIX = _REFERENCE | {"registry", "identifier", "id", "key", "no", "nr", "code", "number", "uuid", "guid", "pk", "sk"}
_GENERIC = _SUFFIX | {"data", "table", "dim", "fact", "tbl", "the", "of", "to", "by"}
_BOUNDARY = re.compile(r"(?<=[a-z0-9])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])")
_PART = re.compile(r"[^\W_]+")


def tokens(name):
    words = _PART.findall(_BOUNDARY.sub(" ", name).casefold())
    if words and words[-1] not in {"valid", "paid", "void", "grid", "uuid", "guid"}:
        for suffix in ("registry", "ref", "id"):
            if words[-1].endswith(suffix) and len(words[-1]) >= len(suffix) + 2:
                words[-1:] = [words[-1][:-len(suffix)], suffix]
                break
    return tuple(w[:-3] + "y" if len(w) > 4 and w.endswith("ies") else
                 w[:-1] if len(w) > 3 and w.endswith("s") and not w.endswith(("ss","us","is")) else w
                 for w in words)


def family(kind):
    t = re.split(r"[ (]", str(kind).casefold())[0]
    if t in {"int","integer","bigint","smallint","number","numeric","decimal","real","float","double"}:
        return "numeric"
    if t in {"text","varchar","char","character","string","nvarchar"}:
        return "string"
    return t


class KeyIndex:
    """BM25 over candidate target table and key names. Ignore generic terms."""
    def __init__(self, docs):
        self.postings = defaultdict(dict)
        self.idf = {}
        avg = sum(map(len, docs.values())) / max(1, len(docs)) or 1
        for j, terms in docs.items():
            norm = 1.2 * (0.25 + 0.75 * len(terms) / avg)
            for term, tf in Counter(terms).items():
                self.postings[term][j] = 2.2 * tf / (tf + norm)
        for term, hits in self.postings.items():
            self.idf[term] = log1p((len(docs) - len(hits) + 0.5) / (len(hits) + 0.5))

    def rank(self, terms):
        scores = Counter()
        for term in sorted(terms):
            for j, weight in self.postings.get(term, {}).items():
                scores[j] += self.idf[term] * weight
        return scores


def sample_conflict(values):
    """A repeated scalar is counterevidence. Missing or disjoint samples prove nothing."""
    seen = set()
    for value in values:
        if not isinstance(value, (int, float, str)) or isinstance(value, bool):
            continue
        if isinstance(value, float) and not isfinite(value):
            continue
        if value in seen:
            return True
        seen.add(value)
    return False


def infer(db, *, use_bm25=True, samples=None):
    """Return physical column offsets. Never change declared keys or use question data."""
    tables = db["table_names"]
    cols = db["column_names"]
    types = db.get("column_types") or [""] * len(cols)
    # Keep versioned snapshots (e.g. ASSAYS_23, DOCS_23) together.
    namespaces, entities = [], []
    for table in tables:
        schema, _, leaf = table.rpartition(".")
        version = re.search(r"_([0-9]{2,8})$", leaf)
        namespaces.append((schema, version[1] if version else ""))
        base = leaf[:version.start()] if version else leaf
        entities.append(tuple(w for w in tokens(base) if w not in _GENERIC))
    by_table = defaultdict(list)
    names, kinds = {}, {}
    for j, (t, c) in enumerate(cols):
        if t >= 0 and c != "*":
            by_table[t].append(j)
            names[j], kinds[j] = tokens(c), family(types[j])
    frequency = Counter(names.values())
    heads = Counter(names[fields[0]] for fields in by_table.values())
    entity_names = {frozenset(e) for e in entities}
    declared = defaultdict(set)
    for group in db.get("primary_keys", []):
        for j in group if isinstance(group, list) else [group]:
            declared[cols[j][0]].add(j)
    known = {a for a, b in db.get("foreign_keys", [])}
    targets, primary, vetoed = {}, [], set()
    for t, fields in by_table.items():
        if t in declared:
            if len(declared[t]) == 1:
                targets[next(iter(declared[t]))] = t
            continue
        options = []
        for pos, j in enumerate(fields):
            words = names[j]
            if (j in known or not words or words[-1] not in _SUFFIX - _REFERENCE
                    or kinds[j] not in {"", "numeric", "string", "uuid"}):
                continue
            stem = set(words) - _GENERIC
            # A leading customer_id on an orders or customer_events table
            # is weak evidence of identity, even when it is the first field.
            entity = entities[t]
            own = bool(entity) and entity[-1] in stem and stem.issubset(entity)
            abbreviated = (pos == 0 and len(stem) == 1 and bool(entity)
                           and any(len(w) >= 3 and entity[-1].startswith(w) for w in stem))
            bare = words in {("id",), ("uuid",), ("pk",), ("key",)}
            fallback = (pos == 0 and heads[words] == 1 and frequency[words] <= 5
                        and stem and frozenset(stem) not in entity_names
                        and words[-1] in {"id", "key", "code", "pk", "registry", "identifier"} and not namespaces[t][1])
            if own or bare or abbreviated or fallback:
                score = 3 * own + 3 * bare + (pos == 0) + (words[-1] == "id")
                options.append((score, j))
        options.sort(reverse=True)
        if options and (len(options) == 1 or options[0][0] > options[1][0]):
            j = options[0][1]
            # Abstain rather than promote the runner-up after a contradiction.
            table, column = tables[t], cols[j][1]
            values = (samples or {}).get(table, {}).get(column, ())
            rows = db.get("sample_rows", {}).get(table, ())
            targets[j] = t
            if sample_conflict(values) or sample_conflict(row.get(column) for row in rows):
                vetoed.add(j)
            else:
                primary.append(j)

    docs = {j: entities[t] + tuple(w for w in names[j] if w not in _GENERIC)
            for j, t in targets.items()}
    index = KeyIndex(docs)
    foreign = []
    for i, words in names.items():
        if i in known or (i in targets and i not in vetoed) or not words or words[-1] not in _SUFFIX:
            continue
        query = set(words) - _GENERIC
        if not query:
            continue
        ranked = []
        for j, bm in index.rank(query).items():
            t = targets[j]
            if cols[i][0] == t or namespaces[cols[i][0]] != namespaces[t]:
                continue
            if (kinds[i] and kinds[j] and kinds[i] != kinds[j]):
                continue
            key = set(names[j]) - _GENERIC
            exact = words == names[j]
            # A repeated identifier can be a reference on the many side.
            # Require an unambiguous exact name for this reversal.
            if i in vetoed and not exact:
                continue
            entity = bool(entities[t]) and set(entities[t]) <= query
            reference = words[-1] in _REFERENCE
            strong = exact or entity or key == query or (reference and bool(key) and key <= query)
            # Allow partial entity matches only with explicit reference markers.
            if not strong and not (use_bm25 and reference and bm >= 3.5):
                continue
            if not exact and not reference and names[j][-1:] != words[-1:]:
                continue
            score = 2 * exact + entity + bool(strong) + (bm / (1 + bm) if use_bm25 else 0)
            ranked.append((score, j))
        if i in vetoed and len(ranked) != 1:
            continue
        ranked.sort(reverse=True)
        if (ranked and ranked[0][1] not in vetoed
                and (len(ranked) == 1 or ranked[0][0] - ranked[1][0] >= 0.25)):
            foreign.append([i, ranked[0][1]])
    return dict(primary=primary, foreign=foreign)
