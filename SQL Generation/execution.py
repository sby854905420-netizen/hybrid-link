"""Question-level EX rules. Physical table/column overlap is never a score input."""
from collections import Counter
import re

# BIRD and MMQA lack an order flag. Match requests for a particular output
# sequence, not references to purchases, ranks, or a top-k membership filter.
_ORDER = re.compile(
    r"\b(?:ascend(?:ing)?|descend(?:ing)?|alphabetical(?:ly)?|chronological(?:ly)?"
    r"|sort(?:ed|ing)?|order\s+(?:the\s+)?(?:results?\s+)?by"
    r"|ordered\s+by\s+(?!(?:the\s+)?(?:club members|customers?)\b)"
    r"|listed\s+by\s+(?:highest|lowest)|^(?:please\s+)?rank\s+.+?\s+by"
    r"|from\s+(?:the\s+)?(?:highest\s+to\s+lowest|lowest\s+to\s+highest"
    r"|most\s+to\s+least|least\s+to\s+most|earliest\s+to\s+latest"
    r"|latest\s+to\s+earliest|newest\s+to\s+oldest|oldest\s+to\s+newest))\b",
    re.IGNORECASE,
)


def requires_order(question):
    return bool(_ORDER.search(question))


def matches(expected, actual, ordered):
    """Compare rows exactly, preserving column positions and duplicate counts."""
    if len(expected) != len(actual):
        return False
    return expected == actual if ordered else Counter(expected) == Counter(actual)
