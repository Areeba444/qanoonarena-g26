"""M2 structured fact memory for user-provided case details."""
from __future__ import annotations

import re

from .base import Memory, MemoryRead

_MONTHS = r"January|February|March|April|May|June|July|August|September|October|November|December"
_DATE = rf"\b(?:\d{{4}}-\d{{2}}-\d{{2}}|\d{{1,2}}\s+(?:{_MONTHS})(?:\s+\d{{4}})?)\b"
_ACT = (
    r"Pakistan Penal Code|Code of Civil Procedure|Contract Act|Limitation Act|"
    r"Specific Relief Act|Transfer of Property Act|Arms Act|PPC|CPC|CA|LA|SRA|TPA|AA"
)
_PATTERNS = {
    "section": rf"\b(?:section\s+\d+[a-z]*(?:\s+of\s+(?:the\s+)?(?:{_ACT})(?:,\s*\d{{4}})?)?|(?:{_ACT})-\d+[a-z]*|SHC-\d+(?:-\d+)?)\b",
    "date": _DATE,
    "party": r"\b(?:my|our|the)\s+(?:neighbou?r|landlord|tenant|employer|employee|brother-in-law|brother|sister|seller|buyer|borrower|lender|partner)\b",
    "matter": (
        r"\b(?:about|concerning|regarding)\s+([^?.!;]+)|"
        r"\b((?:stole|took|borrowed|sold|bought|signed|breached|dishonou?red|"
        r"damaged|evicted|refused to pay)\s+[^?.!;]+)"
    ),
}
_IMPORTANCE = {"section": 1.0, "matter": 0.9, "date": 0.75, "party": 0.65}
_STOP_WORDS = set("a an and as at by for from i in is it me my of on or the to was we you".split())


def _terms(text):
    return set(re.findall(r"[a-z0-9]+", text.casefold())) - _STOP_WORDS


def _score(kind, value, query, age):
    words = _terms(value)
    relevance = len(words & _terms(query)) / max(1, len(words))
    recency = 1 / (1 + age)
    return round(0.45 * relevance + 0.20 * recency + 0.35 * _IMPORTANCE[kind], 4)


def _extract(text):
    for kind, pattern in _PATTERNS.items():
        for match in re.finditer(pattern, text, re.IGNORECASE):
            value = next((group for group in match.groups() if group), match.group())
            if kind == "matter" and (text[match.end():].startswith("?") or len(value.split()) > 20):
                continue
            yield kind, value.strip(" ,:")


class FactMemory(Memory):
    code = "M2"

    def __init__(self, max_facts=12):
        self.max_facts = max_facts
        self.facts: dict[str, list[dict]] = {}
        self.turns: dict[str, int] = {}

    def reset(self, session_id):
        self.facts.pop(session_id, None)
        self.turns.pop(session_id, None)

    def read(self, session_id, query, budget_tokens, count_tokens) -> MemoryRead:
        turn = self.turns.get(session_id, 0)
        ranked = [
            {**fact, "score": _score(fact["type"], fact["value"], query, turn - fact["turn"])}
            for fact in self.facts.get(session_id, [])
        ]
        ranked.sort(key=lambda fact: (fact["score"], fact["turn"]), reverse=True)
        selected, lines = [], []
        for fact in ranked:
            line = f"{fact['type']}: {fact['value']}"
            if count_tokens("\n".join([*lines, line])) <= budget_tokens:
                lines.append(line)
                selected.append(fact)
        hint = " ".join(
            fact["value"] for fact in selected if fact["type"] in {"section", "matter"}
        )
        return MemoryRead(text="\n".join(lines), items=selected, retrieval_hint=hint)

    def write(self, session_id, turn, user_msg, answer, state):
        self.turns[session_id] = turn
        text = " ".join(user_msg.split())
        correction = re.search(r",?\s+(?:not|instead of)\s+(.+)$", text, re.IGNORECASE)
        excluded = list(_extract(correction[1])) if correction else []
        # Only interpret a contrast as a correction when both sides contain the same fact type.
        candidates = list(_extract(text[:correction.start()])) if correction else list(_extract(text))
        corrected_types = {kind for kind, _ in candidates} & {kind for kind, _ in excluded}
        if correction and not corrected_types:
            candidates = list(_extract(text))
        facts = {
            (fact["type"], fact["value"].casefold()): fact
            for fact in self.facts.get(session_id, [])
        }
        inferred_year = None
        for kind, value in excluded:
            if kind not in corrected_types:
                continue
            key = kind, value.casefold()
            if key in facts:
                del facts[key]
            elif kind == "date" and re.fullmatch(rf"\d{{1,2}} (?:{_MONTHS})", value, re.I):
                matches = [
                    stored for stored in facts
                    if stored[0] == "date" and re.fullmatch(re.escape(key[1]) + r" \d{4}", stored[1])
                ]
                if len(matches) == 1:
                    inferred_year = facts.pop(matches[0])["value"].rsplit(" ", 1)[-1]
        written = set()
        short_dates = [value for kind, value in candidates if kind == "date"]
        for kind, value in candidates:
            if (kind == "date" and inferred_year and len(short_dates) == 1
                    and re.fullmatch(rf"\d{{1,2}} (?:{_MONTHS})", value, re.I)):
                value = f"{value} {inferred_year}"
            key = kind, value.casefold()
            facts[key] = {"type": kind, "value": value, "turn": turn}
            written.add(key)
        for fact in facts.values():
            fact["score"] = _score(fact["type"], fact["value"], text, turn - fact["turn"])
        ranked = sorted(facts.items(), key=lambda item: (item[1]["score"], item[1]["turn"]), reverse=True)
        kept = ranked[:self.max_facts]
        self.facts[session_id] = [fact for _, fact in kept]
        return [dict(fact) for key, fact in kept if key in written]
