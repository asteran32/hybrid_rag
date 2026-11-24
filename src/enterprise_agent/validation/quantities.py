"""Compare written measurements without converting between scales or dropping units."""

import re
from decimal import Decimal
from unicodedata import normalize

TIME_UNITS = {
    name: canonical
    for canonical, names in {
        "ms": ("ms", "millisecond", "milliseconds"),
        "s": ("s", "sec", "secs", "second", "seconds"),
        "min": ("min", "mins", "minute", "minutes"),
        "h": ("h", "hr", "hrs", "hour", "hours"),
        "day": ("d", "day", "days"),
        "%": ("%", "percent"),
    }.items()
    for name in names
}
DATA_UNITS = {
    prefix + word + suffix: symbol + letter
    for prefix, symbol in (
        ("", ""),
        ("kilo", "k"),
        ("mega", "M"),
        ("giga", "G"),
        ("tera", "T"),
        ("kibi", "Ki"),
        ("mebi", "Mi"),
        ("gibi", "Gi"),
        ("tebi", "Ti"),
    )
    for word, letter in (("byte", "B"), ("bit", "b"))
    for suffix in ("", "s")
}
WORDS = {**TIME_UNITS, **DATA_UNITS}
UNIT_PATTERN = "|".join(
    re.escape(word) for word in sorted(WORDS, key=len, reverse=True)
)
MEASUREMENT = re.compile(
    r"(?<![\w.])(?P<number>[+-]?(?:(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?|\.\d+)(?:[eE][+-]?\d+)?)"
    rf"[ \t]*(?P<unit>(?:[kKMGT]i?)?[Bb]|(?i:{UNIT_PATTERN}))"
    r"(?P<rate>/s|ps)?(?![\w/])"
)
# A speaker can state the unit once, then give further thresholds on the same line.
# An intervening subject, a new line, or an explicit unit ends the continuation.
FOLLOWING_DURATION = re.compile(
    r"""[ \t,;."“”‘’'-]*(?:(?:and|or|but|then|a|if|otherwise|sometimes|usually|occasionally)\b[ \t"“”‘’'-]+)*"""
    r"(?:up to|at least|at most|longer than|shorter than|less than|more than|under|over)"
    r"[ \t]+(\d+(?:\.\d+)?)(?!\d|\.\d)(?=[ \t]*(?:[,;.!?…“”’\"')]|$))",
    re.IGNORECASE,
)


def measurements(text: str) -> tuple[set[tuple[Decimal, str]], str]:
    pairs = set()

    def replace(match: re.Match[str]) -> str:
        value = match["number"].replace(",", "")
        unit = match["unit"]
        if unit.casefold() in WORDS:
            unit = WORDS[unit.casefold()]
        elif unit in {"KB", "Kb"}:
            unit = "k" + unit[-1]
        elif unit.startswith("ki"):
            unit = "Ki" + unit[-1]
        if match["rate"]:
            unit += "/s"
        number = Decimal(value)
        pairs.add((number, unit))
        if unit in {"ms", "s", "min", "h", "day"}:
            pos = match.end()
            while following := FOLLOWING_DURATION.match(match.string, pos):
                pairs.add((Decimal(following[1]), unit))
                pos = following.end()
        return f"{number} {unit}"

    spaced = MEASUREMENT.sub(replace, normalize("NFKC", text).replace("−", "-"))
    return pairs, spaced
