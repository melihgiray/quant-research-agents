"""Deterministic checks on model-written prose; no model judges the text.

Policy: every number written with digits must be traceable to the experiment, its
configuration, or a cited note, and must not be attributed to the wrong metric or
variant. Prose about a synthetic run must not assert real market data or alpha.
This is pattern matching, not language understanding. The README lists the gaps.
"""

import re
import unicodedata
from collections.abc import Iterator
from dataclasses import dataclass, replace

# Display rounding is accepted, but never when it moves a value by over 10%:
# 0.5859 may be written 0.59 or 0.6, not 1.
MAX_ROUNDING_ERROR = 0.10
VARIANTS = {
    "baseline": r"\bbaseline\b|\bunscaled\b",
    "volatility_scaled": r"\b(?:volatility|vol|risk)[-_ ]?scal\w+|\bvol(?:atility)?[- ]"
    r"(?:managed|targeted|targeting)\b|\bscal(?:ed|ing)\b",
}
METRICS = {
    "total_return": r"\b(?:total|cumulative|overall)\s+(?:net\s+)?(?:returns?|gains?)\b",
    "sharpe": r"\bsharpes?\b",
    "annual_volatility": r"\bvol(?:atility|atilities)?\b|\bstandard deviations?\b",
    "max_drawdown": r"\bdrawdowns?\b|\bpeak-to-trough\b",
    "annual_return": r"\breturn(?:s|ed)?\b|\bcagr\b|\bgain(?:s|ed)?\b|\bearn(?:s|ed)?\b"
    r"|\byield(?:s|ed)?\b|\bprofits?\b|\blos(?:s|ses|t)\b",
}
NOT_COMPUTED = (
    r"\balpha\b|\bsortino\b|\bcalmar\b|\binformation ratio\b|\bt-?stat\w*|\bp-?values?\b"
    r"|\b(?:win|hit) rate\b|\bconfidence\b"
)
CONFIG = {
    "lookback": r"\blook-?back\b|\bformation\b",
    "skip": r"\bskip\w*",
    "rebalance": r"\brebalanc\w*",
    "cost_bps": r"\bcosts?\b|\bcost_bps\b|\bfees?\b|\bnet of\b|\bfrictions?\b",
}
CHANGE = (
    r"\bby\b|\bdifferen\w+|\bgap\b|\bimprov\w+|\bhigher\b|\blower\b|\bmore\b|\bless\b|\bbetter\b"
    r"|\bworse\b|\bsmaller\b|\blarger\b|\bshallower\b|\bdeeper\b|\breduc\w+|\bincreas\w+"
    r"|\bdecreas\w+|\boutperform\w*|\bpoints?\b|\bpp\b"
)
CLAUSE_BREAK = r",(?!\d)|[;:()]|\s[-/]\s|\b(?:and|but|while|whereas|versus|vs|against|compared|than|with|at|when|because)\b"
CONTRAST = r"(?:versus|vs|against|compared|than)"
ABOVE = r"\b(?:above|over|exceed(?:s|ed|ing)?|(?:greater|higher|more) than|at least)\s+$"
BELOW = r"\b(?:below|under|(?:less|lower|fewer) than|at most)\s+$"
MONTH = r"(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\.?"
DIGIT_WORDS = {
    word: str(i)
    for i, word in enumerate("zero one two three four five six seven eight nine".split())
}
WORD = "|".join(DIGIT_WORDS)
NUMBER = re.compile(r"([+-]?)(\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?|\.\d+)")
UNIT = re.compile(
    r"[\s-]*(?:(?P<points>percentage[\s-]points?\b|pp\b)|(?P<percent>%|percent\b|per cent\b|pct\b)"
    r"|(?P<bps>basis[\s-]points?\b|bps?\b)"
    r"|(?P<days>(?:(?:trading|business|daily)[\s-])?(?:days?|sessions?|observations?)\b)"
    r"|(?P<years>years?\b))"
)
SCALE = {"percent": 0.01, "points": 0.01, "bps": 0.0001}


@dataclass(frozen=True)
class Number:
    start: int
    end: int
    text: str
    value: float
    decimals: int
    unit: str | None

    def rounds(self, actual: float, unit: str | None = None) -> bool:
        """Whether this is a fair display rounding of actual."""
        scale = SCALE.get(unit or self.unit, 1.0)
        error = abs(self.value * scale - actual)
        return error <= 5e-5 or (
            error <= 0.5 * 10**-self.decimals * scale + 1e-12
            and error <= MAX_ROUNDING_ERROR * abs(actual)
        )


def _normalize(text: str) -> str:
    text = unicodedata.normalize("NFKC", text)
    text = "".join(c for c in text if unicodedata.category(c) != "Cf")
    text = re.sub("[\u2010-\u2012\u2212]", "-", text)
    # Models also write a minus as an en dash: "returned \u20139.58%", but not "3\u20135%".
    text = re.sub(r"(?:(?<=[\s(=~:])|^)\u2013(?=\.?\d)", "-", text)
    text = re.sub("[\u2013\u2014]", " - ", text)
    text = re.sub(r"[*`]", "", text.replace("\u2019", "'")).lower()
    text = re.sub(r"\b(vs|approx|max|ann|vol)\.", r"\1", text)
    text = re.sub(
        rf"\b({WORD}) point ((?:{WORD})(?: (?:{WORD}))*)\b",
        lambda m: f"{DIGIT_WORDS[m[1]]}.{''.join(DIGIT_WORDS[w] for w in m[2].split())}",
        text,
    )
    return re.sub(
        rf"\b({WORD})(?=[\s-](?:percent|per cent|basis point))", lambda m: DIGIT_WORDS[m[1]], text
    )


def _sentences(text: str) -> list[str]:
    return [s.strip() for s in re.split(r"(?<=[.!?;])\s+|\n+", text) if s.strip()]


def _numbers(text: str) -> list[Number]:
    found = []
    for match in NUMBER.finditer(text):
        start = match.start(2)
        sign = match[1] if start < 2 or text[match.start() - 1] in " \t(=~:" else ""
        unit = UNIT.match(text, match.end())
        kind = unit.lastgroup if unit else None
        # "3.2k", "2x" and "sharpe3.2" are not plain values, so nothing vouches for them.
        glued = (match.start() and text[match.start() - 1].isalpha()) or (
            unit is None and re.match(r"[a-z]", text[match.end() :])
        )
        digits = match[2].replace(",", "")
        found.append(
            Number(
                match.start(),
                match.end(),
                (sign + match[2] + (unit[0] if unit else "")).strip(),
                float(sign + digits),
                len(digits.partition(".")[2]),
                "glued" if glued else kind,
            )
        )
    return found


def _blank(pattern: str, text: str) -> str:
    return re.sub(pattern, lambda m: " " * len(m[0]), text)


def _mentions(patterns: dict[str, str], text: str) -> list[tuple[int, int, str]]:
    return sorted(
        (m.start(), m.end(), name) for name, p in patterns.items() for m in re.finditer(p, text)
    )


def _distance(number: Number, start: int, end: int) -> int:
    return max(start - number.end, number.start - end, 0)


def _metric_mentions(text: str) -> list[tuple[int, int, str]]:
    # "volatility-scaled" names a variant, and "total return" is not the annual return.
    text = _blank("|".join(VARIANTS.values()), text)
    totals = _mentions({"total_return": METRICS["total_return"]}, text)
    rest = {k: v for k, v in METRICS.items() if k != "total_return"}
    return sorted(totals + _mentions(rest, _blank(METRICS["total_return"], text)))


class _Facts:
    def __init__(self, result: dict, evidence: list[dict], macro_context: dict | None):
        self.manifest = result["manifest"]
        self.config = self.manifest["config"]
        self.levels = {
            (variant, metric): value
            for variant, metrics in result["metrics"].items()
            for metric, value in metrics.items()
            if value is not None
        }
        for variant, rows in result["series"].items():
            growth = 1.0
            for row in rows:
                growth *= 1 + row["net"]
            self.levels[variant, "total_return"] = growth - 1
        self.identifiers = [
            self.manifest["dataset_id"],
            result["experiment_id"],
            *(item["id"] for item in evidence),
        ]
        notes = _normalize("\n".join(item.get("text", "") for item in evidence))
        self.notes = {(n.value, n.unit) for n in _numbers(notes)}
        observations = (macro_context or {}).get("observations") or []
        self.macro_dates = {row["date"] for row in observations}
        self.macro = [float(row["value"]) for row in observations if row["value"] is not None]

    def mask(self, text: str) -> str:
        """Blank identifiers and correct dates so their digits are not read as results."""
        for identifier in sorted(self.identifiers, key=len, reverse=True):
            text = _blank(rf"(?<![\w-]){re.escape(identifier.lower())}(?![\w-])", text)
        text = _blank(r"\bt[+-]1\b|\bsyn_[1-6]\b|^\s*\d+[.)]\s", text)
        first, last = self.manifest["evaluation_start"], self.manifest["evaluation_end"]

        def blank_date(match):
            day = match[0]
            known = first <= day <= last or day in self.macro_dates
            return " " * len(day) if known else day

        def blank_year(match):
            known = first[:4] <= match["year"] <= last[:4]
            return " " * len(match[0]) if known else match[0]

        text = re.sub(r"\b\d{4}-\d\d-\d\d\b", blank_date, text)
        text = re.sub(
            rf"\b(?:\d{{1,2}}\s+)?{MONTH}\s+(?:\d{{1,2}},?\s+)?(?P<year>\d{{4}})\b",
            blank_year,
            text,
        )
        return re.sub(
            r"(?<![\w.,$+-])(?P<year>(?:19|20)\d\d)(?![\w%]|[.,]\d|[\s-]*(?:%|percent|bps|basis|"
            r"trading|business|days?|observations|sessions))",
            blank_year,
            text,
        )

    def variants(self, number: Number, metrics: set[str], clause: str, before: str) -> set[str]:
        """Variants for which this number is a true value of one of the named metrics."""
        found = set()
        for (variant, metric), actual in self.levels.items():
            if metric not in metrics:
                continue
            if metric.endswith("return") and actual > 0 and re.search(r"\blost\b", clause):
                continue
            # A ratio is not written as a percentage.
            if metric == "sharpe" and number.unit is not None:
                continue
            options = [actual]
            if metric == "max_drawdown" or (
                actual < 0 and re.search(r"\blos(?:s|ses|t)\b|\bdeclin\w+|\bnegative\b", clause)
            ):
                options.append(abs(actual))
            value = number.value * SCALE.get(number.unit, 1.0)
            size = abs(actual) if metric == "max_drawdown" and value > 0 else actual
            if (
                any(number.rounds(option) for option in options)
                or (re.search(ABOVE, before) and size > value)
                or (re.search(BELOW, before) and size < value)
            ):
                found.add(variant)
        return found

    def is_change(self, number: Number, metrics: set[str]) -> bool:
        for metric in metrics:
            a, b = (self.levels.get((v, metric)) for v in VARIANTS)
            if a is None or b is None:
                continue
            size = replace(number, value=abs(number.value))
            if not (metric == "sharpe" and number.unit) and size.rounds(abs(b - a)):
                return True
            if number.unit == "percent" and any(
                base and size.rounds(abs((b - a) / base)) for base in (a, b)
            ):
                return True
        return False

    def is_context(self, number: Number, clause: str, offset: int, metric_gap: float) -> bool:
        """Whether this is a true setting, sample size, or number from a cited note."""
        value, unit = number.value, number.unit
        local = replace(number, start=number.start - offset, end=number.end - offset)
        settings = _mentions(CONFIG, clause)
        gap = min((_distance(local, s, e) for s, e, _ in settings), default=float("inf"))
        if unit == "bps":
            return value == self.config["cost_bps"] and (bool(settings) or metric_gap == gap)
        if unit == "percent" and settings and gap < metric_gap:
            return any(name == "cost_bps" for _, _, name in settings) and (
                abs(value * 100 - self.config["cost_bps"]) < 1e-9
            )
        if unit == "years":
            return number.rounds(self.manifest["observations"] / 252)
        if unit in {None, "days"} and settings and (unit or gap < metric_gap):
            return value in {self.config[name] for _, _, name in settings}
        if unit is None and metric_gap < float("inf"):
            return False
        known = {self.config[k] for k in ("lookback", "skip", "rebalance")}
        if unit == "days":
            about = re.search(r"\b(?:about|around|roughly|approximately|nearly|some)\b|~", clause)
            size = self.manifest["observations"]
            return (
                value in known | {1, size}
                or (bool(about) and abs(value - size) <= 0.01 * size)
                or (value, unit) in self.notes
            )
        if value == 0 and re.search(r"\brisk-free\b", clause):
            return True
        if metric_gap < float("inf"):
            return False
        return (
            (value == 2 and bool(re.search(r"\b(?:variants|strategies|portfolios)\b", clause)))
            or (value, unit) in self.notes
            or any(number.rounds(actual, "none") for actual in self.macro)
        )


def _clauses(sentence: str) -> Iterator[tuple[int, str, str]]:
    start, joiner = 0, ""
    for match in re.finditer(CLAUSE_BREAK, sentence):
        yield start, sentence[start : match.start()], joiner
        start, joiner = match.end(), match[0]
    yield start, sentence[start:], joiner


def _number_issues(sentence: str, facts: _Facts) -> Iterator[str]:
    masked = facts.mask(sentence)
    # In "0.52 (baseline)" or "baseline (0.52)" the name and number belong together.
    masked = re.sub(r"\(([^()\s]+(?: [^()\s]+)?)\)", r" \1 ", masked)
    numbers = _numbers(masked)
    if not numbers:
        return
    all_metrics = {name for _, _, name in _metric_mentions(masked)}
    changing = bool(re.search(CHANGE, masked))
    named = _mentions(VARIANTS, masked)
    levels = []  # (number, true variants, variant its clause attributes it to)
    carried = None
    for offset, clause, joiner in _clauses(masked):
        inside = [n for n in numbers if offset <= n.start < offset + len(clause)]
        mentions = _metric_mentions(clause)
        variants = _mentions(VARIANTS, clause)
        owners = {name for _, _, name in variants}
        if re.fullmatch(CONTRAST, joiner):
            carried = None  # "3.95% (vs 3.76% for baseline)" does not change the subject.
        elif owners:
            carried = next(iter(owners)) if len(owners) == 1 else None
        clause_levels = []
        for number in inside:
            local = replace(number, start=number.start - offset, end=number.end - offset)
            gap = min((_distance(local, s, e) for s, e, _ in mentions), default=float("inf"))
            metrics = {name for _, _, name in mentions} or all_metrics or set(METRICS)
            quote = f'"{number.text}" in "{sentence[:200]}"'
            if number.unit == "glued":
                yield f"{quote} is not a plain value that can be checked"
                continue
            if re.search(NOT_COMPUTED, clause) and not mentions:
                yield f"{quote} describes a statistic this experiment does not compute"
                continue
            if facts.is_context(number, clause, offset, gap):
                continue
            if number.unit in {"days", "years"}:
                yield f"{quote} does not match the experiment settings or sample"
                continue
            before = masked[: number.start]
            readings = [number]
            # "3.76 and 3.95%": the first number may borrow the unit of the second.
            follower = next((n for n in numbers if n.start > number.end), None)
            if (
                number.unit is None
                and follower
                and follower.unit in SCALE
                and re.fullmatch(
                    r"\s*(?:and|to|or|vs|versus|,|-|/)?\s*", masked[number.end : follower.start]
                )
            ):
                readings.append(replace(number, unit=follower.unit))
            true_for = set()
            for reading in readings:
                true_for |= facts.variants(reading, metrics, clause, before)
            if changing and any(facts.is_change(r, metrics) for r in readings):
                continue
            if not true_for:
                yield f"{quote} does not match the computed " + (
                    ", ".join(sorted(metrics & all_metrics)) or "results"
                )
                continue
            clause_levels.append((number, true_for))
        paired = len(variants) == len(clause_levels)
        for i, (number, true_for) in enumerate(clause_levels):
            owner = None
            if len(owners) == 1:
                # Only the number closest to the name is attributed to it.
                closest = min(
                    clause_levels,
                    key=lambda item: min(
                        _distance(item[0], s + offset, e + offset) for s, e, _ in variants
                    ),
                )
                owner = next(iter(owners)) if closest[0] is number else None
            elif len(owners) == 2 and paired:
                owner = variants[i][2]
            elif not owners and mentions:
                owner = carried
            if re.search(r"\bfrom\s+$", masked[: number.start]) or re.search(
                r"\bfrom\s+\S+\s+(?:percent\s+)?to\s+$", masked[: number.start]
            ):
                owner = None
            levels.append((number, true_for, owner))
    in_order = len(named) == len(levels) and all(
        name in true_for for (_, _, name), (_, true_for, _) in zip(named, levels, strict=True)
    )
    # "The baseline and scaled variants returned X and Y" lists values in name order.
    listed = len(named) == 2 and masked[named[0][1] : named[1][0]].strip() == "and"
    if ("respectively" in masked or listed) and len(named) == len(levels):
        levels = [
            (number, true_for, name)
            for (number, true_for, _), (_, _, name) in zip(levels, named, strict=True)
        ]
    for number, true_for, owner in levels:
        if owner and owner not in true_for and not in_order:
            yield (
                f'"{number.text}" in "{sentence[:200]}" is attributed to {owner} '
                f"but was computed for {', '.join(sorted(true_for))}"
            )


# Real-data claims. Negation handling follows the NegEx idea: a cue negates later
# terms in its own clause, and "pseudo-negations" such as "not only" do not count.
MARKET = (
    r"(?:data|markets?|etfs?|stocks?|equit(?:y|ies)|prices?|securit(?:y|ies)|assets?|trading|"
    r"money|returns?|alpha|investments?|funds?|tickers?|sectors?)"
)
REAL_CLAIM = re.compile(
    rf"\b(?:real|genuine|real-world|live)[\s-]+(?:[\w&]+[\s-]+){{0,2}}{MARKET}\b"
    rf"|\bactual\s+(?:market|etf|stock|historical|exchange)\b"
    rf"|\b(?:data|prices|returns|etfs?|results)\s+(?:is|are|was|were)\s+(?:all\s+)?"
    rf"(?:real|genuine|historical|not simulated)\b"
    r"|\balpha\b"
    r"|\bs&p(?:\s*500)?\b|\bnasdaq\b|\bnyse\b|\brussell\s+\d+\b|\bdow jones\b|\bbloomberg\b"
    r"|\byahoo finance\b|\bcrsp\b|\bspy\b|\bqqq\b|\bxl[bcefikpuvy]\b"
)
# Ordinary words for the fixture too, so a "synthetic" in the same clause explains them.
SOFT_CLAIM = re.compile(
    r"\betfs?\b|\bhistorical\s+(?:market|price|stock|equity|data|returns?)\b|\bmarket data\b"
)
DENIES_SYNTHETIC = re.compile(
    r"(?:\bnot|n't|\bnever|\brather than|\binstead of)\s+(?:(?:a|an|the|on|using|based|from|"
    r"merely|just|only|purely)\s+)*(?:synthetic|simulated)\b|\bnon-?synthetic\b"
)
PSEUDO_NEGATION = r"\bnot (?:only|just|merely)\b|\bno (?:doubt|question)\b|\bwithout (?:a )?doubt\b"
NEGATION = re.compile(
    r"\b(?:not|no|never|none|neither|nor|without|cannot|lacks?|unlike|unavailable)\b|n't\b"
    r"|\brather than\b|\binstead of\b"
)
# "A claim about alpha would require real data" asserts neither, wherever the cue sits.
HYPOTHETICAL = re.compile(r"\b(?:would|should|needs?|requires?|future)\b")
SCOPE_BREAK = re.compile(r"([,;:()]|\s-\s|\b(?:but|however|yet|although|though|while|and|or)\b)")
VERB = re.compile(
    r"\b(?:is|are|was|were|has|have|had|it|this|we|they|show\w*|demonstrat\w+|us(?:e|es|ed)|"
    r"achiev\w+|deliver\w*|generat\w+|earn\w*|beats?|confirm\w*|prov\w+|captur\w+|produc\w+)\b"
)


def _data_issues(sentence: str) -> Iterator[str]:
    quote, ending = f'"{sentence[:200]}"', "but the run used the synthetic fixture"
    if DENIES_SYNTHETIC.search(sentence):
        yield f"{quote} denies that the data is synthetic, {ending}"
        return
    text = _blank(PSEUDO_NEGATION, sentence)
    negated = False
    joiner = ""
    for part in SCOPE_BREAK.split(text):
        if SCOPE_BREAK.fullmatch(part):
            joiner = part.strip() or joiner
            continue
        # A list such as "not evidence of real returns, alpha, or skill" shares one
        # negation; a segment with its own verb, or after "but", starts a new claim.
        if joiner in {"but", "however", "yet", "although", "though", ";", ":"} or VERB.search(part):
            negated = False
        cue = NEGATION.search(part)
        synthetic = re.search(r"\b(?:synthetic|simulated|fixture)\b", part)
        for pattern in (REAL_CLAIM, SOFT_CLAIM):
            for claim in pattern.finditer(part):
                denied = negated or HYPOTHETICAL.search(part) or (cue and cue.start() < claim.end())
                # "Real ETF data was not used" puts the negation right after the subject.
                denied = denied or re.match(
                    r"\s+(?:\w+\s+)?(?:(?:is|are|was|were|has|have|had|do|does|did|can|could)\s*"
                    r"(?:not\b|n't)|cannot\b|(?:is|are|was|were) (?:never|unavailable)\b)",
                    part[claim.end() :],
                )
                if not denied and not (pattern is SOFT_CLAIM and synthetic):
                    yield f'{quote} claims "{claim[0]}", {ending}'
                    return
        negated = negated or bool(cue)


def prose_issues(
    texts: list[str], result: dict, evidence: list[dict], macro_context: dict | None = None
) -> list[str]:
    """Return every unsupported statement found, so one correction can fix them all."""
    facts = _Facts(result, evidence, macro_context)
    issues = []
    for text in texts:
        for sentence in _sentences(_normalize(text)):
            issues += _number_issues(sentence, facts)
            if facts.manifest["synthetic"]:
                issues += _data_issues(sentence)
    return list(dict.fromkeys(issues))
