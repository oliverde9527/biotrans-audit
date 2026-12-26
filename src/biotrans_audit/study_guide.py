"""Study-guide distillation engine: any clinical / regulatory text -> evidence-bound HTML study guide.

Division of labour (the model never writes HTML or JS):
  1. Contract   STUDY_GUIDE_JSON_SCHEMA + few-shot prompt pack (prompts/study_guide_fewshot.yaml)
                teach a local model to emit one JSON object.
  2. Validator  validate_study_guide_against_segments() checks every claim deterministically:
                seg_id exists, verbatim_quote occurs in that paragraph, every number in the claim
                occurs in the cited paragraphs. Failures are kept and shown as [UNVERIFIED CLAIM].
  3. Renderer   render_study_guide_html() builds a single offline HTML file (no CDN), joining the
                guide, the bilingual aligned paragraphs and the AuditReport gate badges, with the
                3x SHA-256 provenance from the audit plus the guide's own hash.

CLI:
  python -m biotrans_audit.study_guide demo
  python -m biotrans_audit.study_guide render  --source doc.txt --guide guide.json [--translation zh.json] --out x.html
  python -m biotrans_audit.study_guide generate --source doc.txt [--profile <name>] --out guide.json [--html x.html]

Model roles: translation uses models/profiles.yaml `default_profile` (a translation model);
the study guide uses `default_study_guide_profile` (an instruction-following general model),
falling back to 'qwen3.6-35b-a3b'. Glossary: core_v0.5 if present, else core_v0.4, core_v0.3, core_v0.2.
"""

from __future__ import annotations

import argparse
import hashlib
import html
import json
import re
import sys
import unicodedata
import urllib.error
import urllib.request
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable

import yaml

import subprocess

from .gate import SEVERITY_HARD_FAIL, SEVERITY_WARN, AuditReport, extract_numbers
from .glossary import SENSE_OTHER, SENSE_OWN, GlossaryTerm, load_glossary, match_terms_in_text, term_sense
from .segmenter import Segment, segment_file
from .translator import (LocalModelConfig, decode_child_message, child_utf8_env, decode_child_output,
                         load_model_profile, strip_thinking_trace)

SCHEMA_VERSION = "study-guide/0.1"
REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_FEWSHOT = REPO_ROOT / "prompts" / "study_guide_fewshot.yaml"
DEFAULT_PROFILES = REPO_ROOT / "models" / "profiles.yaml"
FALLBACK_STUDY_GUIDE_PROFILE = "qwen3.6-35b-a3b"


def default_glossary_path() -> Path:
    """Default controlled glossary for the --glossary option: core_v0.5, else core_v0.4, core_v0.3, core_v0.2."""
    for name in ("core_v0.5.yaml", "core_v0.4.yaml", "core_v0.3.yaml", "core_v0.2.yaml"):
        p = REPO_ROOT / "glossary" / name
        if p.exists():
            return p
    raise FileNotFoundError("No glossary/core_v0.5.yaml, core_v0.4.yaml, core_v0.3.yaml or core_v0.2.yaml found.")

# ---------------------------------------------------------------------------------- contract
_EVIDENCE = {
    "type": "array",
    "minItems": 1,
    "items": {
        "type": "object",
        "required": ["seg_id", "verbatim_quote"],
        "properties": {
            "seg_id": {"type": "string", "pattern": "^P\\d{3}$"},
            "verbatim_quote": {"type": "string", "minLength": 3},
        },
    },
}
_FIELD = {"type": "object", "required": ["value_zh", "evidence"], "properties": {"value_zh": {"type": "string"}, "evidence": _EVIDENCE}}
ANATOMY_KEYS = ("phase", "design", "population", "biomarker", "dosing", "analysis_sets", "assessment")
OUTCOME_KINDS = ("primary", "key_secondary", "safety")

STUDY_GUIDE_JSON_SCHEMA: dict[str, Any] = {
    "$schema": "http://json-schema.org/draft-07/schema#",
    "title": "BioTrans-Audit study guide",
    "type": "object",
    "required": ["schema_version", "doc_id", "title_zh", "tldr_plain_zh", "trial_anatomy", "headline_outcomes",
                 "equity_research_takeaways", "regulatory_ra_takeaways", "term_explainer"],
    "properties": {
        "schema_version": {"const": SCHEMA_VERSION},
        "doc_id": {"type": "string"},
        "title_zh": {"type": "string"},
        "tldr_plain_zh": {
            "type": "array", "minItems": 3, "maxItems": 3,
            "items": {"type": "object", "required": ["text_zh", "evidence"], "properties": {"text_zh": {"type": "string"}, "evidence": _EVIDENCE}},
        },
        "trial_anatomy": {
            "type": "object",
            "required": list(ANATOMY_KEYS),
            "properties": {k: {"oneOf": [_FIELD, {"type": "null"}]} for k in ANATOMY_KEYS},
        },
        "headline_outcomes": {
            "type": "array", "minItems": 1,
            "items": {
                "type": "object",
                "required": ["kind", "endpoint_zh", "result_zh", "plain_zh", "evidence"],
                "properties": {
                    "kind": {"enum": list(OUTCOME_KINDS)},
                    "endpoint_zh": {"type": "string"},
                    "result_zh": {"type": "string"},
                    "effect": {
                        "type": "object",
                        "properties": {"measure": {"type": "string"}, "value": {"type": "string"}, "ci": {"type": "string"},
                                       "p": {"type": "string"}, "sidedness": {"enum": ["one-sided", "two-sided", "nominal", "not reported"]}},
                    },
                    "plain_zh": {"type": "string"},
                    "evidence": _EVIDENCE,
                },
            },
        },
        "equity_research_takeaways": {"type": "array", "items": {"$ref": "#/definitions/takeaway"}},
        "regulatory_ra_takeaways": {"type": "array", "items": {"$ref": "#/definitions/takeaway"}},
        "term_explainer": {
            "type": "array",
            "items": {"type": "object", "required": ["term", "zh", "plain_zh"],
                      "properties": {"term": {"type": "string"}, "zh": {"type": "string"}, "plain_zh": {"type": "string"}}},
        },
    },
    "definitions": {
        "takeaway": {"type": "object", "required": ["tag", "point_zh", "evidence"],
                     "properties": {"tag": {"type": "string"}, "point_zh": {"type": "string"}, "evidence": _EVIDENCE}},
    },
}

# ---------------------------------------------------------------------------------- validation
VERIFIED, VERIFIED_NORMALIZED, UNVERIFIED = "verified", "verified_normalized", "unverified"
PENDING_INTERPRETATION = "pending_interpretation"
_RANK = {VERIFIED: 0, VERIFIED_NORMALIZED: 1, UNVERIFIED: 2}
_QUALITATIVE_INFERENCE = re.compile(
    r"(?:数据|证据|随访|生存(?:数据)?)(?:已|尚|仍|较|相对|比较|不够|趋于|足够|已经|尚未|还不|充分|不){0,4}成熟"
    r"|(?:数据|证据|随访)成熟度|临床(?:获益|意义)(?:明确|有限|显著)|(?:有望|可能)改变(?:治疗)?(?:实践|格局)"
)


@dataclass
class Issue:
    path: str
    code: str  # SCHEMA | UNKNOWN_SEG | QUOTE_NOT_FOUND | NUMBER_NOT_IN_EVIDENCE | TERM_NOT_IN_SOURCE | NORMALIZED_QUOTE
    severity: str  # error | note
    message: str


@dataclass
class ValidationResult:
    item_status: dict[str, str] = field(default_factory=dict)
    issues: list[Issue] = field(default_factory=list)
    quotes: list[dict[str, str]] = field(default_factory=list)  # {qid, seg_id, quote, path, status}

    @property
    def ok(self) -> bool:
        return not any(i.severity == "error" for i in self.issues)

    def counts(self) -> dict[str, int]:
        out = {VERIFIED: 0, VERIFIED_NORMALIZED: 0, PENDING_INTERPRETATION: 0, UNVERIFIED: 0}
        for s in self.item_status.values():
            out[s] += 1
        return out

    def to_dict(self) -> dict[str, Any]:
        return {"ok": self.ok, "counts": self.counts(), "item_status": self.item_status,
                "issues": [asdict(i) for i in self.issues], "quotes": self.quotes}


def _ws(s: str) -> str:
    return re.sub(r"\s+", " ", s or "").strip()


_LOOSE_MAP = str.maketrans({"·": ".", "–": "-", "—": "-", "−": "-", "‐": "-", "’": "'", "‘": "'", "“": '"', "”": '"', " ": " "})


def _loose(s: str) -> str:
    return _ws(unicodedata.normalize("NFKC", s).translate(_LOOSE_MAP)).lower()


def _match_quote(quote: str, seg_text: str) -> str:
    q = _ws(quote)
    if q and q in _ws(seg_text):
        return VERIFIED
    if q and _loose(q) in _loose(seg_text):
        return VERIFIED_NORMALIZED
    return UNVERIFIED


def _norm_num(n: str) -> str:
    """'13.0' -> '13', '0.80' -> '0.8', '007' -> '7', '0.25' stays '0.25'."""
    n = n.replace(",", "")
    whole, _, frac = n.partition(".")
    whole = whole.lstrip("0") or "0"
    frac = frac.rstrip("0")
    return f"{whole}.{frac}" if frac else whole


_CJK_LATIN_RE = re.compile(r"(?<=[㐀-鿿])(?=[A-Za-z])|(?<=[A-Za-z0-9])(?=[㐀-鿿])")


def _numbers(text: str, is_zh: bool) -> set[str]:
    if is_zh:
        # "抗PD-1" has no regex word boundary between 抗 and P, so the drug/target code is not
        # masked and a stray "1" appears; separate CJK from Latin before extracting.
        text = _CJK_LATIN_RE.sub(" ", text or "")
    return {_norm_num(n) for n in extract_numbers(text or "", is_zh=is_zh)}


_UNITS = {w: i for i, w in enumerate("zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen "
                                     "fifteen sixteen seventeen eighteen nineteen".split())}
_TENS = {w: 10 * i for i, w in enumerate("_ _ twenty thirty forty fifty sixty seventy eighty ninety".split()) if w != "_"}
_NUMWORD = "|".join(sorted(list(_UNITS) + list(_TENS) + ["hundred", "thousand"], key=len, reverse=True))
_NUMWORD_RUN_RE = re.compile(rf"\b(?:{_NUMWORD})(?:(?:\s+and\s+|[\s-]+)(?:{_NUMWORD}))*\b(?!-sided)", re.I)


def _words_to_int(run: str) -> int | None:
    total, cur = 0, 0
    for w in re.split(r"[\s-]+", run.lower()):
        if w == "and" or not w:
            continue
        if w in _UNITS:
            cur += _UNITS[w]
        elif w in _TENS:
            cur += _TENS[w]
        elif w == "hundred":
            cur = (cur or 1) * 100
        elif w == "thousand":
            total += (cur or 1) * 1000
            cur = 0
        else:
            return None
    return total + cur


def _spelled_numbers(text: str) -> set[str]:
    """English spelled-out numbers ('One hundred and seven', 'Fifty-eight', 'eight [3%]') -> digits."""
    out = set()
    for m in _NUMWORD_RUN_RE.finditer(text):
        v = _words_to_int(m.group(0))
        if v is not None:
            out.add(str(v))
    return out


_ROMAN = {"I": "1", "II": "2", "III": "3", "IV": "4", "V": "5"}
_EN_ROMAN_RE = re.compile(r"\b(phase|grade|stage|class|type)\s+(IV|V|I{1,3})(?=[\s,./;:)]|$)", re.I)
_MONTHS = ["january", "february", "march", "april", "may", "june", "july", "august", "september", "october", "november", "december"]
_ZH_DATE_RE = re.compile(r"(\d{4})\s*年\s*(\d{1,2})\s*月(?:\s*(\d{1,2})\s*日)?")


def _source_numbers(text: str) -> set[str]:
    """Numbers in an English source paragraph, plus Roman phase/grade numerals ('phase II' -> 2),
    so a Chinese claim '2期' is not falsely flagged."""
    nums = _numbers(text, is_zh=False)
    nums |= {_ROMAN[m.group(2).upper()] for m in _EN_ROMAN_RE.finditer(text)}
    nums |= _spelled_numbers(text)
    return nums


_MON_ALT = "|".join(f"{m[:3]}(?:{m[3:]})?\\.?" for m in _MONTHS)
_EN_DATE_MDY = re.compile(rf"\b({_MON_ALT})\s+(\d{{1,2}}),?\s+(\d{{4}})\b", re.I)   # May 10, 2021
_EN_DATE_DMY = re.compile(rf"\b(\d{{1,2}})[\s-]+({_MON_ALT})[\s,-]+(\d{{4}})\b", re.I)  # 10 May 2021 / 15-Nov-2019
_EN_DATE_MY = re.compile(rf"\b({_MON_ALT})\s+(\d{{4}})\b", re.I)                     # May 2021


def _month_no(token: str) -> int:
    return [m[:3] for m in _MONTHS].index(token.lower()[:3]) + 1


def _english_dates(text: str) -> set[tuple[int, int, int | None]]:
    out: set[tuple[int, int, int | None]] = set()
    for m in _EN_DATE_MDY.finditer(text):
        out.add((int(m.group(3)), _month_no(m.group(1)), int(m.group(2))))
    for m in _EN_DATE_DMY.finditer(text):
        out.add((int(m.group(3)), _month_no(m.group(2)), int(m.group(1))))
    for m in _EN_DATE_MY.finditer(text):
        out.add((int(m.group(2)), _month_no(m.group(1)), None))
    return out


def _check_zh_dates(claim: str, cited_text: str, cited_nums: set[str]) -> tuple[str, list[str]]:
    """Verify Chinese dates (2021年5月10日 / 2021年5月) against the exact English dates in the cited
    paragraphs (May 10, 2021 / 10 May 2021 / 15-Nov-2019 / May 2021): year, month and day must
    match one date together. Returns the claim with dates removed (so their parts are not
    re-checked as bare numbers) and the list of dates that could not be matched."""
    dates = _english_dates(cited_text)
    bad = []
    for m in _ZH_DATE_RE.finditer(claim):
        y, mo, d = int(m.group(1)), int(m.group(2)), (int(m.group(3)) if m.group(3) else None)
        ok = (y, mo, d) in dates if d is not None else any(dy == y and dm == mo for dy, dm, _ in dates)
        if not ok:
            bad.append(m.group(0))
    return _ZH_DATE_RE.sub(" ", claim), bad


def _schema_check(guide: Any, issues: list[Issue]) -> bool:
    """Light structural check (no jsonschema dependency). Returns False if unusable."""
    if not isinstance(guide, dict):
        issues.append(Issue("$", "SCHEMA", "error", "Study guide is not a JSON object."))
        return False
    for k in STUDY_GUIDE_JSON_SCHEMA["required"]:
        if k not in guide:
            issues.append(Issue(f"$.{k}", "SCHEMA", "error", f"Missing required key '{k}'."))
    if guide.get("schema_version") != SCHEMA_VERSION:
        issues.append(Issue("$.schema_version", "SCHEMA", "error", f"schema_version must be '{SCHEMA_VERSION}'."))
    tl = guide.get("tldr_plain_zh")
    if not isinstance(tl, list) or len(tl) != 3:
        issues.append(Issue("$.tldr_plain_zh", "SCHEMA", "error", "tldr_plain_zh must contain exactly 3 items."))
    an = guide.get("trial_anatomy")
    if not isinstance(an, dict):
        issues.append(Issue("$.trial_anatomy", "SCHEMA", "error", "trial_anatomy must be an object."))
    else:
        for k in ANATOMY_KEYS:
            if k not in an:
                issues.append(Issue(f"$.trial_anatomy.{k}", "SCHEMA", "error", f"trial_anatomy.{k} missing (use null if not reported)."))
    for i, o in enumerate(guide.get("headline_outcomes") or []):
        if not isinstance(o, dict) or o.get("kind") not in OUTCOME_KINDS:
            issues.append(Issue(f"$.headline_outcomes[{i}].kind", "SCHEMA", "error", f"kind must be one of {OUTCOME_KINDS}."))
    if not guide.get("headline_outcomes"):
        issues.append(Issue("$.headline_outcomes", "SCHEMA", "error", "At least one headline outcome is required."))
    return True


def _evidence_items(guide: dict[str, Any]):
    """Yield (path, claim_texts, evidence_list) for every evidence-bound item."""
    for i, t in enumerate(guide.get("tldr_plain_zh") or []):
        if isinstance(t, dict):
            yield f"$.tldr_plain_zh[{i}]", [t.get("text_zh", "")], t.get("evidence")
    for k, v in (guide.get("trial_anatomy") or {}).items():
        if isinstance(v, dict):
            yield f"$.trial_anatomy.{k}", [v.get("value_zh", "")], v.get("evidence")
    for i, o in enumerate(guide.get("headline_outcomes") or []):
        if isinstance(o, dict):
            eff = o.get("effect") or {}
            texts = [o.get("result_zh", ""), o.get("plain_zh", ""), str(eff.get("value", "")), str(eff.get("ci", "")), str(eff.get("p", ""))]
            yield f"$.headline_outcomes[{i}]", texts, o.get("evidence")
    for sec in ("equity_research_takeaways", "regulatory_ra_takeaways"):
        for i, t in enumerate(guide.get(sec) or []):
            if isinstance(t, dict):
                yield f"$.{sec}[{i}]", [t.get("point_zh", "")], t.get("evidence")


# R-04: PROJECT_PLAN allows only an explicitly stated complement (1-HR). Ratio and difference derivations are
# a wider rule that the project lead has not approved, so they are OFF; set True only after a recorded ruling.
ALLOW_RATIO_DIFF_DERIVATION = False
_RATIO_WORD = re.compile(r"倍")
_DIFF_WORD = re.compile(r"延长|缩短|相差|差值|差距|多出|多了|少了|高出|低出|增加了|减少了")


def _derivable(n: str, base: set[str], claim_text: str = "", quote_text: str = "",
               allow_ratio_diff: bool | None = None) -> bool:
    """True if claim number `n` follows from this claim's own quote by ONE explicit step (R-04).

    Always allowed: complement and percent/fraction conversion of a quoted fraction (0 < x < 1:
    1-x, x*100, (1-x)*100) or of a quoted percentage ('73%': 100-x, x/100). A ratio a/b only when the
    claim says 倍; a difference |a-b| only when it says 延长/缩短/相差/差值/... . Earlier versions tried
    every pairwise ratio and difference, which let almost any small number pass ('风险降低 99%')."""
    try:
        target = float(n)
    except ValueError:
        return False
    dec = len(n.partition(".")[2])
    vals = [float(b) for b in base][:40]
    pcts = {float(m.replace(",", "")) for m in re.findall(r"(\d+(?:[.·]\d+)?)\s?%", quote_text.replace("·", "."))}

    def hit(d: float) -> bool:
        return d == d and abs(d) != float("inf") and round(d, dec) == target

    cands: list[float] = []
    for x in vals:
        if 0 < x < 1:
            cands += [1 - x, x * 100, (1 - x) * 100]
    for p in pcts:
        if 0 < p < 100:
            cands += [100 - p, p / 100]
    if allow_ratio_diff is None:
        allow_ratio_diff = ALLOW_RATIO_DIFF_DERIVATION
    if allow_ratio_diff and (_RATIO_WORD.search(claim_text) or _DIFF_WORD.search(claim_text)):
        for i, a in enumerate(vals):
            for j, b in enumerate(vals):
                if i == j:
                    continue
                if _DIFF_WORD.search(claim_text):
                    cands.append(abs(a - b))
                if _RATIO_WORD.search(claim_text) and b:
                    cands.append(a / b)
    return any(hit(c) for c in cands)


_UNIT_NUM_RE = re.compile(
    r"(\d+(?:[.,]\d+)*)\s*(%|months?\b|mo\b|weeks?\b|days?\b|years?\b|patients\b|participants\b|subjects\b"
    r"|events\b|deaths\b|mg/kg\b|mg/m2|mg/m²|mg\b|μg\b|µg\b)", re.I)
_UNIT_KIND = {"month": "time", "months": "time", "mo": "time", "week": "time", "weeks": "time", "day": "time",
              "days": "time", "year": "time", "years": "time", "patients": "count", "participants": "count",
              "subjects": "count", "events": "count", "deaths": "count"}


def _quote_values_by_kind(quote: str) -> dict[str, set[str]]:
    """Numbers of a quote grouped by the unit right after them ('%', time, count, dose). The confidence
    level of a CI ('95% CI') is not a value."""
    t = (quote or "").replace("·", ".")
    out: dict[str, set[str]] = {}
    for m in _UNIT_NUM_RE.finditer(t):
        unit = m.group(2).lower()
        if unit == "%" and re.match(r"\s*(?:CI|confidence)", t[m.end():], re.I):
            continue
        kind = _UNIT_KIND.get(unit, unit)
        out.setdefault(kind, set()).add(_norm_num(m.group(1)))
    return out


def _ambiguous_attribution(claim_nums: set[str], quotes: list[str]) -> list[str]:
    """Claim numbers that occur in the claim's own quote next to another value of the same kind which the
    claim does not use (e.g. two arms' medians, ORR in two cohorts). Matching the digits cannot tell which
    endpoint, arm, population or time point the claim's number belongs to, so a reviewer must decide."""
    amb: set[str] = set()
    for q in quotes:
        for vals in _quote_values_by_kind(q).values():
            used = vals & claim_nums
            if used and vals - claim_nums:
                amb |= used
    return sorted(amb, key=lambda x: (len(x), x))


# R-36: semantic binding of a matched number. Matching digits cannot tell whether the claim gives the number the
# same arm, endpoint, time point, population or unit as the quote. Each concept is (zh pattern on the claim side,
# en pattern on the quote side). A category is a mismatch only when the claim names concept(s) of the category,
# the quote names concept(s) of it too, and the two sets are disjoint (claim says 'placebo arm', quote says
# 'experimental arm'). A side that names nothing in a category is never flagged: absence is not contradiction.
def _ac(tok: str) -> str:
    return rf"(?<![A-Za-z]){tok}(?![A-Za-z])"


_SEMANTIC_CONCEPTS: dict[str, dict[str, tuple[str, str]]] = {
    "endpoint": {
        "OS": (rf"总生存|{_ac('OS')}", rf"overall survival|{_ac('OS')}"),
        "PFS": (rf"无进展生存|{_ac('PFS')}", rf"progression[- ]free survival|{_ac('PFS')}"),
        "EFS": (rf"无事件生存|{_ac('EFS')}", rf"event[- ]free survival|{_ac('EFS')}"),
        "DFS": (rf"无病生存|{_ac('DFS')}", rf"disease[- ]free survival|{_ac('DFS')}"),
        "ORR": (rf"客观缓解|总缓解率|{_ac('ORR')}", rf"objective response|overall response rate|{_ac('ORR')}"),
        "DCR": (rf"疾病控制率|{_ac('DCR')}", rf"disease control|{_ac('DCR')}"),
        "DOR": (rf"缓解持续时间|持续缓解时间|{_ac('DoR')}|{_ac('DOR')}", rf"duration of response|{_ac('DoR')}|{_ac('DOR')}"),
        "pCR": (rf"病理(?:学)?完全缓解|{_ac('pCR')}", rf"pathologic(?:al)? complete response|{_ac('pCR')}"),
        "CR": (r"(?<!病理)(?<!病理学)完全缓解", r"(?<!pathologic )(?<!pathological )complete (?:response|remission)"),
    },
    "arm": {
        "placebo": (r"安慰剂", r"placebo"),
        "control": (r"对照组|对照臂", r"control (?:group|arm)|comparator"),
        "experimental": (r"试验组|实验组|研究组|试验臂", r"experimental (?:group|arm)|investigational (?:group|arm)|intervention (?:group|arm)"),
    },
    "timepoint": {
        "baseline": (r"基线|入组时", r"baseline|at enrol?lment"),
        "on_treatment": (r"第\s*\d+\s*周时?|治疗后|治疗结束|随访时", r"at week \d+|after \d+ weeks|post[- ]treatment|end of treatment|at follow[- ]up"),
        "interim": (r"中期分析", r"interim analys[ie]s"),
        "final": (r"最终分析|终期分析", r"final analys[ie]s"),
    },
    "population": {
        "ITT": (rf"意向治疗|全分析集|{_ac('ITT')}|{_ac('FAS')}", rf"intention[- ]to[- ]treat|intent[- ]to[- ]treat|full analysis set|{_ac('ITT')}|{_ac('FAS')}"),
        "PP": (rf"符合方案|{_ac('PPS')}", r"per[- ]protocol"),
        "safety": (r"安全性(?:分析)?(?:集|人群)", r"safety (?:analysis )?(?:set|population)"),
        "pediatric": (r"儿童|儿科|青少年", r"p(?:a)?ediatric|children|adolescent"),
        "adult": (r"成人|成年", r"\badults?\b"),
    },
}
_SEM_RE = {cat: {k: (re.compile(zh, re.I), re.compile(en, re.I)) for k, (zh, en) in cs.items()}
           for cat, cs in _SEMANTIC_CONCEPTS.items()}
_ZH_UNIT_RE = re.compile(r"(\d+(?:\.\d+)?)\s*(%|％|个月|月|周|天|日|年|例|名|位|人|mg/kg|mg/m2|mg/m²|mg|μg|µg)")
_ZH_UNIT_KIND = {"%": "pct", "％": "pct", "个月": "month", "月": "month", "周": "week", "天": "day", "日": "day",
                 "年": "year", "例": "count", "名": "count", "位": "count", "人": "count"}
_EN_UNIT_RE = re.compile(r"(\d+(?:[.,]\d+)*)[\s-]*(%|months?\b|mo\b|weeks?\b|days?\b|years?\b|patients\b|participants\b"
                         r"|subjects\b|events\b|deaths\b|mg/kg\b|mg/m2|mg/m²|mg\b|μg\b|µg\b)", re.I)


def _en_unit_kind(u: str) -> str:
    u = u.lower()
    if u == "%":
        return "pct"
    for k in ("month", "week", "day", "year"):
        if u.startswith(k):
            return k
    if u == "mo":
        return "month"
    if u in ("patients", "participants", "subjects", "events", "deaths"):
        return "count"
    return u.replace("µ", "μ")


def _units_of(text: str, zh: bool) -> dict[str, set[str]]:
    out: dict[str, set[str]] = {}
    t = (text or "").replace("·", ".")
    if zh:
        for m in _ZH_UNIT_RE.finditer(t):
            u = m.group(2)
            out.setdefault(_norm_num(m.group(1)), set()).add(_ZH_UNIT_KIND.get(u, u.replace("µ", "μ")))
    else:
        for m in _EN_UNIT_RE.finditer(t):
            if m.group(2) == "%" and re.match(r"\s*(?:CI|confidence)", t[m.end():], re.I):
                continue
            out.setdefault(_norm_num(m.group(1)), set()).add(_en_unit_kind(m.group(2)))
    return out


def _semantic_mismatches(claim_text: str, quotes: list[str], bound_nums: set[str]) -> list[str]:
    """R-36: categories (endpoint / arm / timepoint / population / unit) in which the claim contradicts the
    quote that supplies its number(s). Only checked when at least one claim number is bound to the quote."""
    if not bound_nums or not quotes:
        return []
    qtext = " ".join(quotes)
    found: list[str] = []
    for cat, concepts in _SEM_RE.items():
        in_claim = {k for k, (zh, _) in concepts.items() if zh.search(claim_text)}
        in_quote = {k for k, (_, en) in concepts.items() if en.search(qtext)}
        if in_claim and in_quote and not (in_claim & in_quote):
            found.append(f"{cat}: claim {'/'.join(sorted(in_claim))} vs quote {'/'.join(sorted(in_quote))}")
    cu, qu = _units_of(claim_text, zh=True), _units_of(qtext, zh=False)
    bad = sorted(n for n in bound_nums if cu.get(n) and qu.get(n) and not (cu[n] & qu[n]))
    if bad:
        found.append("unit: " + ", ".join(f"{n} {'/'.join(sorted(cu[n]))} vs {'/'.join(sorted(qu[n]))}" for n in bad))
    return found


def _acronym_in_text(term: str, text: str) -> bool:
    """An all-caps term ('ORR', 'AEs') counts as present if the text spells it out: a run of words whose
    initials form the acronym ('objective response rate'; a trailing plural 's' is ignored)."""
    acr = re.sub(r"s$", "", term.strip()) if re.fullmatch(r"[A-Z]{2,6}s?", term.strip()) else ""
    if len(acr) < 2 or not acr.isupper():
        return False
    words = re.findall(r"[A-Za-z][A-Za-z\-]*", text)
    n = len(acr)
    for i in range(len(words) - n + 1):
        if "".join(w[0] for w in words[i:i + n]).upper() == acr:
            return True
    return False


def _term_in_source(term: str, full_text: str, glossary_terms: list[GlossaryTerm] | None) -> bool:
    """Explainer term present in the source, directly, as a glossary acronym/full-name variant of it,
    or as an acronym spelled out in the source."""
    def has(tok: str) -> bool:
        return bool(tok) and re.search(rf"(?<![A-Za-z0-9]){re.escape(tok)}(?![A-Za-z0-9])", full_text, re.I) is not None

    if has(term) or _acronym_in_text(term, full_text):
        return True
    g = _glossary_entry_for(term, glossary_terms) if glossary_terms else None
    if g is not None:
        low = term.strip().lower()
        forms = (g.en,) + tuple(g.en_aliases)
        # only trust a glossary entry that is really this term (exact en/alias), not a substring hit
        if low in {x.lower() for x in forms} and any(has(f) for f in forms):
            return True
    return False


def validate_study_guide_against_segments(guide: dict[str, Any], segments: list[Segment],
                                          glossary_terms: list[GlossaryTerm] | None = None) -> ValidationResult:
    """Deterministically verify every evidence-bound claim of a study guide against source paragraphs.

    Per item:
      * each evidence seg_id must exist                                  -> else UNKNOWN_SEG (error)
      * each verbatim_quote must occur in that paragraph (whitespace-insensitive);
        a match only after normalising middle dots / dashes / quotes is accepted as
        verified_normalized with a note                                    -> else QUOTE_NOT_FOUND (error)
      * every number in the claim text must occur among the numbers of the cited
        paragraphs (gate.extract_numbers, zh-aware on the claim side)      -> else NUMBER_NOT_IN_EVIDENCE (error)
    term_explainer entries are background knowledge: only the English term must occur in the source.
    """
    res = ValidationResult()
    if not _schema_check(guide, res.issues):
        return res
    seg_map = {s.seg_id: s.text for s in segments}
    full_text = "\n".join(seg_map.values())
    qn = 0
    for path, claims, evidence in _evidence_items(guide):
        status = VERIFIED
        if not isinstance(evidence, list) or not evidence:
            res.issues.append(Issue(path, "SCHEMA", "error", "Claim has no evidence; every claim must cite seg_id + verbatim_quote."))
            res.item_status[path] = UNVERIFIED
            continue
        cited_nums: set[str] = set()      # numbers of the cited paragraphs (fallback diagnosis only)
        quote_nums: set[str] = set()      # numbers inside this claim's OWN verified quotes
        cited_text = ""
        cited_text_q: list[str] = []
        for j, ev in enumerate(evidence):
            sid = str((ev or {}).get("seg_id", ""))
            quote = str((ev or {}).get("verbatim_quote", ""))
            qn += 1
            qid = f"q{qn}"
            if sid not in seg_map:
                res.issues.append(Issue(f"{path}.evidence[{j}]", "UNKNOWN_SEG", "error", f"seg_id '{sid}' does not exist in the source."))
                res.quotes.append({"qid": qid, "seg_id": sid, "quote": quote, "path": path, "status": UNVERIFIED})
                status = UNVERIFIED
                continue
            cited_nums |= _source_numbers(seg_map[sid])
            cited_text += " " + seg_map[sid]
            m = _match_quote(quote, seg_map[sid])
            if m == UNVERIFIED:
                res.issues.append(Issue(f"{path}.evidence[{j}]", "QUOTE_NOT_FOUND", "error", f"verbatim_quote not found in {sid}: “{quote[:90]}”"))
            elif m == VERIFIED_NORMALIZED:
                res.issues.append(Issue(f"{path}.evidence[{j}]", "NORMALIZED_QUOTE", "note", f"Quote matches {sid} only after normalising punctuation (e.g. · vs .)."))
            if m != UNVERIFIED:
                quote_nums |= _source_numbers(quote)
                cited_text_q.append(quote)
            res.quotes.append({"qid": qid, "seg_id": sid, "quote": quote, "path": path, "status": m})
            status = max(status, m, key=_RANK.get)
        claim_nums: set[str] = set()
        for c in claims:
            if not c:
                continue
            stripped, bad_dates = _check_zh_dates(c, " ".join(cited_text_q), quote_nums)
            if bad_dates:
                res.issues.append(Issue(path, "NUMBER_NOT_IN_EVIDENCE", "error",
                                        f"Date(s) {', '.join(bad_dates)} not found in the cited paragraph(s)."))
                status = UNVERIFIED
            claim_nums |= _numbers(stripped, is_zh=True)
        # Numbers must come from THIS claim's cited paragraphs (never pooled across claims). A number that is in the
        # cited paragraph but not in the claim's own quote is flagged as a note (the quote is too short), not rejected.
        # R-08: a number counts as verified only if it is in THIS claim's own verified quote. A number found
        # elsewhere in the cited paragraph may be a different quantity (e.g. a follow-up IQR read as median OS),
        # so it is never verified: the item is held for human review and the issue says to extend the quote.
        not_in_quote = sorted((claim_nums & cited_nums) - quote_nums, key=lambda x: (len(x), x))
        needs_review = False
        review_kinds: set[str] = set()
        ambiguous = _ambiguous_attribution(claim_nums & quote_nums, cited_text_q)
        if ambiguous:
            res.issues.append(Issue(path, "ATTRIBUTION_REVIEW", "note",
                                    f"Number(s) {', '.join(ambiguous)} are in this claim's quote, but the quote also gives other "
                                    "values of the same kind; a reviewer must confirm the arm / endpoint / population / time point."))
            needs_review = True
            review_kinds.add("attribution")
        if not_in_quote:
            res.issues.append(Issue(path, "NUMBER_NOT_IN_QUOTE", "note",
                                    f"Number(s) {', '.join(not_in_quote)} are in the cited paragraph but not in this claim's own "
                                    "verbatim_quote; the item is held for review until the quote is extended."))
            needs_review = True
            review_kinds.add("attribution")
        # R-04: derived numbers. Always allowed: complement and percent/fraction conversion of a number in the
        # claim's own quote (HR 0.52 -> 48%). A ratio only when the claim says 倍; a difference only when it says
        # 延长/缩短/相差/差值/多/少. Derived numbers are never 'verified': a reviewer must confirm the arithmetic.
        claim_text = " ".join(c for c in claims if c)
        semantic = _semantic_mismatches(claim_text, cited_text_q, claim_nums & quote_nums)
        if semantic:
            res.issues.append(Issue(path, "SEMANTIC_MISMATCH", "note",
                                    "The number matches the quote, but the claim names a different "
                                    + "; ".join(semantic) + ". A reviewer must confirm the binding (R-36)."))
            needs_review = True
            review_kinds.add("semantic")
        missing = sorted(claim_nums - cited_nums, key=lambda x: (len(x), x))
        derived = [n for n in missing if len(quote_nums) <= 12 and _derivable(n, quote_nums, claim_text, " ".join(cited_text_q))]
        if derived:
            res.issues.append(Issue(path, "DERIVED_NUMBER", "note",
                                    f"Number(s) {', '.join(derived)} are not stated; they follow from this claim's own quote by "
                                    "one explicit calculation and are held for review."))
            needs_review = True
            review_kinds.add("derived")
        missing = [n for n in missing if n not in derived]
        if missing:
            res.issues.append(Issue(path, "NUMBER_NOT_IN_EVIDENCE", "error",
                                    f"Number(s) {', '.join(missing)} in the claim do not occur in the cited paragraph(s)."))
            status = UNVERIFIED
        is_takeaway = path.startswith(("$.equity_research_takeaways[", "$.regulatory_ra_takeaways["))
        if status != UNVERIFIED and needs_review:
            status = PENDING_INTERPRETATION
        if status != UNVERIFIED and (is_takeaway or any(_QUALITATIVE_INFERENCE.search(claim) for claim in claims if claim)):
            status = PENDING_INTERPRETATION
            res.issues.append(Issue(path, "INTERPRETATION_REVIEW", "note",
                                    "The citation and numbers passed the mechanical checks. A reviewer must confirm that the interpretation follows from the source."))
        res.item_status[path] = status
    for i, t in enumerate(guide.get("term_explainer") or []):
        path = f"$.term_explainer[{i}]"
        term = str((t or {}).get("term", ""))
        if term and _term_in_source(term, full_text, glossary_terms):
            res.item_status[path] = VERIFIED
        else:
            res.issues.append(Issue(path, "TERM_NOT_IN_SOURCE", "error", f"Term '{term}' does not occur in the source text."))
            res.item_status[path] = UNVERIFIED
            continue
        g = _glossary_entry_for(term, glossary_terms) if glossary_terms else None
        if g and term_sense(g, full_text) == SENSE_OTHER:
            g = None
        if g is not None:
            core = _zh_core(g.zh_preferred)
            if core and core not in str((t or {}).get("zh", "")):
                res.issues.append(Issue(path, "TERM_ZH_DIVERGES", "note",
                                        f"Glossary {g.id} prefers '{g.zh_preferred}' for '{g.en}'; the explainer uses '{t.get('zh', '')}'."))
    return res


def _zh_core(zh: str) -> str:
    """'酪氨酸激酶抑制剂（TKI）' -> '酪氨酸激酶抑制剂': drop parenthetical glosses before comparing."""
    return re.sub(r"[（(][^）)]*[）)]", "", zh or "").strip()


def _glossary_entry_for(term: str, glossary_terms: list[GlossaryTerm]) -> GlossaryTerm | None:
    """Glossary entry whose English form (or alias) equals the explainer term; otherwise the entry
    with the longest English form that the term text itself matches."""
    low = term.strip().lower()
    exact = [g for g in glossary_terms if low in {x.lower() for x in (g.en,) + tuple(g.en_aliases)}]
    if exact:
        return exact[0]
    hits = [g for g in glossary_terms if g.matches_source(term)]
    return max(hits, key=lambda g: len(g.en)) if hits else None


# ---------------------------------------------------------------------------------- generation (local model)
def load_fewshot_pack(path: str | Path = DEFAULT_FEWSHOT) -> dict[str, Any]:
    """Load the prompt pack. Exemplar source text is read from the corpus file named by
    `local_path` (single source of truth) and rendered as '[P001] ...' lines."""
    pack = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    for ex in pack.get("examples") or []:
        if not ex.get("source_segments") and ex.get("local_path"):
            ex["source_segments"] = _segments_block(segment_file(REPO_ROOT / ex["local_path"]))
    return pack


def _segments_block(segments: list[Segment]) -> str:
    return "\n".join(f"[{s.seg_id}] {s.text}" for s in segments)


def glossary_block_for(segments: list[Segment], glossary_terms: list[GlossaryTerm] | None, limit: int = 40) -> str:
    """Controlled terms that occur anywhere in the document, as 'en → zh_preferred' lines.
    Uses the same matcher as the translator (match_terms_in_text), so the study guide and the
    bilingual translation share one set of preferred renderings."""
    if not glossary_terms:
        return ""
    full = "\n".join(s.text for s in segments)
    # an abbreviation that has another meaning in this document, or an unclear one, gives no binding rendering
    hits = [t for t in match_terms_in_text(full, glossary_terms) if term_sense(t, full) == SENSE_OWN]
    # Longest English form first, so a nested short term does not shadow the full one.
    hits.sort(key=lambda t: (-len(t.en), t.en.lower()))
    seen, lines = set(), []
    for t in hits:
        if t.zh_preferred in seen:
            continue
        seen.add(t.zh_preferred)
        lines.append(f"- {t.en} → {t.zh_preferred}")
        if len(lines) >= limit:
            break
    return ("本篇命中的受控术语（导读中的中文术语必须与这些规范译名一致）：\n" + "\n".join(lines)) if lines else ""


def build_study_guide_messages(segments: list[Segment], doc_id: str, pack: dict[str, Any],
                               max_examples: int | None = None,
                               glossary_terms: list[GlossaryTerm] | None = None) -> list[dict[str, str]]:
    """System prompt + few-shot (user/assistant pairs) + target user turn.
    With glossary_terms, the target turn also lists the document's controlled terms."""
    msgs = [{"role": "system", "content": pack["system_prompt"].strip()}]
    examples = pack.get("examples") or []
    if max_examples is not None:
        examples = examples[:max_examples]
    for ex in examples:
        msgs.append({"role": "user", "content": pack["user_template"].format(doc_id=ex["doc_id"], segments=ex["source_segments"].strip())})
        msgs.append({"role": "assistant", "content": json.dumps(ex["gold"], ensure_ascii=False, indent=1)})
    target = pack["user_template"].format(doc_id=doc_id, segments=_segments_block(segments))
    gblock = glossary_block_for(segments, glossary_terms)
    if gblock:
        target = f"{target.rstrip()}\n\n{gblock}"
    msgs.append({"role": "user", "content": target})
    return msgs


# ---------------------------------------------------------------------------------- model profile & transport
def resolve_study_guide_config(profiles_path: str | Path = DEFAULT_PROFILES, profile_name: str | None = None) -> LocalModelConfig:
    """The study guide needs an instruction-following general model, not the translation model.
    Order: explicit profile_name > `default_study_guide_profile` in profiles.yaml > 'qwen3.6-35b-a3b'."""
    raw = yaml.safe_load(Path(profiles_path).read_text(encoding="utf-8")) or {}
    name = profile_name or raw.get("default_study_guide_profile") or FALLBACK_STUDY_GUIDE_PROFILE
    return load_model_profile(profiles_path, name)


class _HTTPStatusError(RuntimeError):
    def __init__(self, code: int, body: str):
        super().__init__(f"HTTP {code}: {body[:300]}")
        self.code = code


def _http_chat(payload: dict[str, Any], config: LocalModelConfig) -> dict[str, Any]:
    endpoint = config.base_url.rstrip("/") + "/chat/completions"
    req = urllib.request.Request(endpoint, data=json.dumps(payload).encode("utf-8"), method="POST",
                                 headers={"Content-Type": "application/json", "Authorization": f"Bearer {config.api_key}"})
    try:
        with urllib.request.urlopen(req, timeout=config.timeout_sec) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", "replace") if exc.fp else ""
        raise _HTTPStatusError(exc.code, body) from exc
    except urllib.error.URLError as exc:
        raise RuntimeError(f"Failed to reach local OpenAI-compatible server at {endpoint}: {exc}") from exc


def _bonsai_chat(messages: list[dict[str, str]], config: LocalModelConfig) -> str:
    """bonsai_cli backend: flatten the chat into one prompt and pass it as an argv element (no shell)."""
    if not config.cli_command:
        raise RuntimeError("backend='bonsai_cli' requires cli_command in the model profile.")
    parts = []
    for m in messages:
        tag = {"system": "【系统】", "user": "【用户】", "assistant": "【助手】"}.get(m["role"], f"【{m['role']}】")
        parts.append(f"{tag}\n{m['content']}")
    prompt = "\n\n".join(parts) + "\n\n【助手】\n"
    cmd = [arg.replace("{prompt}", prompt) for arg in config.cli_command]
    proc = subprocess.run(cmd, capture_output=True, env=child_utf8_env(), timeout=config.timeout_sec, check=False)
    if proc.returncode != 0:
        stderr = decode_child_message(proc.stderr).strip()
        raise RuntimeError(f"bonsai_cli exited with code {proc.returncode}: {stderr[:300]}")
    # strict decode (UTF-8, then ANSI/OEM code page); undecodable or U+FFFD output raises
    # TranslationError("cli_failed"), a RuntimeError subclass, so existing handlers still apply
    return decode_child_output(proc.stdout, "bonsai_cli")[0]


def _post_chat(messages: list[dict[str, str]], config: LocalModelConfig, json_schema: bool,
               meta: dict[str, Any] | None = None) -> str:
    """Send the chat to the configured backend and return the reply text (thinking stripped).

    * disable_thinking_kwarg -> chat_template_kwargs={"enable_thinking": false}
    * backend bonsai_cli     -> subprocess, no response_format
    * json_schema=True       -> response_format=json_schema; on HTTP 400 (server does not support
                                it) retry ONCE without it, relying on the JSON instructions in the prompt.
    `meta` (optional) receives what actually happened, for provenance.
    """
    meta = meta if meta is not None else {}
    meta.update({"backend": config.backend, "json_schema_requested": json_schema, "json_schema_used": False,
                 "fallback": None, "thinking_disabled": bool(getattr(config, "disable_thinking_kwarg", False))})
    if config.backend == "bonsai_cli":
        content = _bonsai_chat(messages, config)
        return strip_thinking_trace(content)[0] if config.strip_think_tags else content.strip()

    payload: dict[str, Any] = {"model": config.model, "temperature": config.temperature, "seed": config.seed, "messages": messages}
    if config.reasoning_effort:
        payload["reasoning_effort"] = config.reasoning_effort
    if getattr(config, "disable_thinking_kwarg", False):
        payload["chat_template_kwargs"] = {"enable_thinking": False}
    if json_schema:
        payload["response_format"] = {"type": "json_schema", "json_schema": {"name": "study_guide", "schema": STUDY_GUIDE_JSON_SCHEMA}}
    try:
        body = _http_chat(payload, config)
        meta["json_schema_used"] = json_schema
    except _HTTPStatusError as exc:
        if not (json_schema and exc.code == 400):
            raise RuntimeError(str(exc)) from exc
        payload.pop("response_format", None)
        meta["fallback"] = f"response_format rejected (HTTP 400); retried once with prompt-only JSON"
        try:
            body = _http_chat(payload, config)
        except _HTTPStatusError as exc2:
            raise RuntimeError(f"Retry without response_format also failed: {exc2}") from exc2
    content = str(((body.get("choices") or [{}])[0].get("message") or {}).get("content") or "")
    return strip_thinking_trace(content)[0] if config.strip_think_tags else content


def parse_model_json(raw: str) -> dict[str, Any]:
    """Extract the first JSON object from a model reply (tolerates ```json fences and leading prose)."""
    s = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw.strip(), flags=re.I)
    start = s.find("{")
    if start < 0:
        raise ValueError("No JSON object found in model output.")
    depth, in_str, esc = 0, False, False
    for i, ch in enumerate(s[start:], start):
        if in_str:
            esc = (ch == "\\") and not esc
            if ch == '"' and not esc:
                in_str = False
            continue
        if ch == '"':
            in_str = True
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return json.loads(s[start : i + 1])
    raise ValueError("Unbalanced JSON object in model output.")


def generate_study_guide(segments: list[Segment], doc_id: str, config: LocalModelConfig,
                         fewshot_path: str | Path = DEFAULT_FEWSHOT, max_examples: int | None = None,
                         json_schema: bool = False,
                         call_fn: Callable[[list[dict[str, str]], LocalModelConfig], str] | None = None,
                         glossary_terms: list[GlossaryTerm] | None = None,
                         meta_out: dict[str, Any] | None = None,
                         json_retries: int = 1,
                         ) -> tuple[dict[str, Any], ValidationResult, str]:
    """Ask a local model for a study guide, then validate it. Never raises on hallucinated claims:
    they come back flagged in the ValidationResult. `call_fn` lets tests inject a fake model.
    glossary_terms: share preferred renderings with the translator (prompt + term_explainer check).
    meta_out: receives transport details (json_schema used / fallback / thinking disabled)."""
    pack = load_fewshot_pack(fewshot_path)
    messages = build_study_guide_messages(segments, doc_id, pack, max_examples, glossary_terms)
    meta = meta_out if meta_out is not None else {}

    def ask(msgs: list[dict[str, str]]) -> str:
        return call_fn(msgs, config) if call_fn else _post_chat(msgs, config, json_schema, meta)

    raw = ask(messages)
    guide, how = _parse_or_repair(raw)
    meta["json_parse"] = how
    if guide is None and json_retries > 0:
        # R-10: one re-ask with the parser error, then give up loudly (raw output kept for diagnosis).
        err = _json_error(raw)
        retry_msgs = messages + [
            {"role": "assistant", "content": raw},
            {"role": "user", "content": f"上一个输出不是合法 JSON（解析错误：{err}）。请只输出修正后的完整 JSON 对象；"
                                        "字符串内部如需引号请用中文引号“”或转义 \\\"，不要输出任何其他文字。"},
        ]
        raw2 = ask(retry_msgs)
        guide, how2 = _parse_or_repair(raw2)
        meta["json_parse"] = f"model_retry+{how2}" if guide is not None else "failed"
        meta["first_attempt_raw"] = raw
        raw = raw2
    if guide is None:
        meta["last_raw"] = raw
        raise StudyGuideJSONError(f"Model output is not valid JSON after repair and {json_retries} retry: {_json_error(raw)}", raw)
    return guide, validate_study_guide_against_segments(guide, segments, glossary_terms), raw


class StudyGuideJSONError(ValueError):
    """Raised when the model's reply cannot be turned into JSON; `.raw` keeps the reply for diagnosis."""

    def __init__(self, message: str, raw: str):
        super().__init__(message)
        self.raw = raw


def _json_error(raw: str) -> str:
    try:
        parse_model_json(raw)
        return "none"
    except (ValueError, json.JSONDecodeError) as exc:
        return str(exc)[:200]


_KV_STR_LINE = re.compile(r'^(\s*"[^"\\]+"\s*:\s*")(.*)("\s*,?\s*)$')
_ARR_STR_LINE = re.compile(r'^(\s*")(.*)("\s*,?\s*)$')


def repair_json_text(raw: str) -> str:
    """Deterministic repairs for the JSON errors small local models make most often:
    * ASCII double quotes inside a one-line string value (称为"盲态"评估) -> escaped;
    * a missing comma between two lines that end / start a value;
    * trailing commas before } or ].
    Only line-local, conservative edits; anything else is left for the model retry."""
    s = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw.strip(), flags=re.I)
    start = s.find("{")
    s = s[start:] if start >= 0 else s
    lines = s.split("\n")
    out = []
    for ln in lines:
        m = _KV_STR_LINE.match(ln) or _ARR_STR_LINE.match(ln)
        if m and '"' in m.group(2).replace('\\"', ""):
            inner = re.sub(r'(?<!\\)"', r'\\"', m.group(2))
            ln = m.group(1) + inner + m.group(3)
        out.append(ln)
    fixed = []
    for i, ln in enumerate(out):
        nxt = next((x for x in out[i + 1:] if x.strip()), "")
        if (re.search(r'["\]}0-9el]\s*$', ln) and not ln.rstrip().endswith(",")
                and re.match(r'\s*["{\[]', nxt) and not re.match(r"\s*[\]}]", nxt)
                and not re.search(r'[\[{]\s*$', ln)):
            ln = ln.rstrip() + ","
        fixed.append(ln)
    s = "\n".join(fixed)
    return re.sub(r",(\s*[}\]])", r"\1", s)


def _parse_or_repair(raw: str) -> tuple[dict[str, Any] | None, str]:
    try:
        return parse_model_json(raw), "direct"
    except (ValueError, json.JSONDecodeError):
        pass
    try:
        return json.loads(repair_json_text(raw)), "local_repair"
    except (ValueError, json.JSONDecodeError):
        return None, "failed"


# ---------------------------------------------------------------------------------- rendering
_NUM_HL = re.compile(r"(?<![A-Za-z0-9])[<>≤≥]?\.?\d+(?:[.,·]\d+)*%?")


def _esc(s: Any) -> str:
    return html.escape(str(s if s is not None else ""))


def _mark_quotes(text: str, quotes: list[dict[str, str]]) -> str:
    """Escape text, wrap verified quote spans in <mark class="q" data-q="q1 q3">, shade numbers elsewhere."""
    ws_text = text
    spans: list[tuple[int, int, str]] = []
    for q in quotes:
        if q["status"] == UNVERIFIED:
            continue
        needle = _ws(q["quote"])
        i = ws_text.find(needle) if q["status"] == VERIFIED else _loose(ws_text).find(_loose(needle))
        if i >= 0:
            spans.append((i, i + len(needle), q["qid"]))
    spans.sort()
    merged: list[list[Any]] = []
    for s, e, qid in spans:
        if merged and s <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], e)
            merged[-1][2].append(qid)
        else:
            merged.append([s, e, [qid]])

    def shade(chunk: str) -> str:
        out, pos = [], 0
        for m in _NUM_HL.finditer(chunk):
            out.append(html.escape(chunk[pos : m.start()]))
            out.append(f'<span class="n">{html.escape(m.group(0))}</span>')
            pos = m.end()
        out.append(html.escape(chunk[pos:]))
        return "".join(out)

    out, pos = [], 0
    for s, e, qids in merged:
        out.append(shade(ws_text[pos:s]))
        out.append(f'<mark class="q" data-q="{" ".join(qids)}">{shade(ws_text[s:e])}</mark>')
        pos = e
    out.append(shade(ws_text[pos:]))
    return "".join(out)


def _sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def render_study_guide_html(guide: dict[str, Any], segments: list[Segment], validation: ValidationResult,
                            report: AuditReport | None = None, doc_meta: dict[str, Any] | None = None,
                            title: str | None = None) -> str:
    meta = doc_meta or {}
    guide_sha = _sha(json.dumps(guide, ensure_ascii=False, sort_keys=True).encode("utf-8"))
    status_of = validation.item_status
    issues_by_path: dict[str, list[Issue]] = {}
    for iss in validation.issues:
        root = re.sub(r"\.evidence\[\d+\]$", "", iss.path)
        issues_by_path.setdefault(root, []).append(iss)
    quotes_by_path: dict[str, list[dict[str, str]]] = {}
    for q in validation.quotes:
        quotes_by_path.setdefault(q["path"], []).append(q)

    def badge(path: str) -> str:
        st = status_of.get(path, VERIFIED)
        iss = [i for i in issues_by_path.get(path, []) if i.severity == "error"]
        notes = [i for i in issues_by_path.get(path, []) if i.severity == "note"]
        if st == UNVERIFIED:
            return ('<span class="unv">[UNVERIFIED CLAIM]</span>'
                    + "".join(f'<div class="unv-why">{_esc(i.code)}: {_esc(i.message)}</div>' for i in iss))
        if st == PENDING_INTERPRETATION:
            codes = {i.code for i in notes}
            if "DERIVED_NUMBER" in codes:
                return '<span class="vn" title="原文未直接给出，由引文数字推算">推算数值（待人工复核，非原文直接证实）</span>'
            if codes & {"ATTRIBUTION_REVIEW", "NUMBER_NOT_IN_QUOTE"}:
                return '<span class="vn" title="数字见于原文，但无法机械确认其所属组别/终点/时点">数字归属待人工确认</span>'
            return '<span class="vn">定性解读（待人工确认）</span>'
        if st == VERIFIED_NORMALIZED:
            return '<span class="vn" title="' + _esc(" ".join(i.message for i in notes)) + '">引文与数字已核对（含归一化）</span>'
        return '<span class="vok">引文与数字已核对</span>'

    def chips(path: str) -> str:
        out = []
        for q in quotes_by_path.get(path, []):
            cls = "ev bad" if q["status"] == UNVERIFIED else "ev"
            out.append(f'<a class="{cls}" href="#{_esc(q["seg_id"])}" data-seg="{_esc(q["seg_id"])}" data-q="{_esc(q["qid"])}">'
                       f'<b>{_esc(q["seg_id"])}</b> “{_esc(q["quote"][:110])}{"…" if len(q["quote"]) > 110 else ""}”</a>')
        return '<div class="evs">' + "".join(out) + "</div>"

    def card_cls(path: str) -> str:
        return "item unverified" if status_of.get(path) == UNVERIFIED else "item"

    # TL;DR
    tldr = "".join(
        f'<li class="{card_cls(f"$.tldr_plain_zh[{i}]")}"><div>{_esc(t.get("text_zh"))} {badge(f"$.tldr_plain_zh[{i}]")}</div>{chips(f"$.tldr_plain_zh[{i}]")}</li>'
        for i, t in enumerate(guide.get("tldr_plain_zh") or []) if isinstance(t, dict)
    )
    labels = {"phase": "分期", "design": "设计 / 盲法", "population": "入组人群", "biomarker": "生物标志物门槛",
              "dosing": "给药方案", "analysis_sets": "分析集", "assessment": "疗效评估方"}
    anatomy = ""
    for k in ANATOMY_KEYS:
        v = (guide.get("trial_anatomy") or {}).get(k)
        p = f"$.trial_anatomy.{k}"
        if isinstance(v, dict):
            anatomy += f'<div class="{card_cls(p)}"><div class="k">{labels[k]}</div><div>{_esc(v.get("value_zh"))} {badge(p)}</div>{chips(p)}</div>'
        else:
            anatomy += f'<div class="item na"><div class="k">{labels[k]}</div><div class="muted">原文未报告</div></div>'
    kind_zh = {"primary": "主要终点", "key_secondary": "关键次要终点", "safety": "安全性"}
    outcomes = ""
    for i, o in enumerate(guide.get("headline_outcomes") or []):
        if not isinstance(o, dict):
            continue
        p = f"$.headline_outcomes[{i}]"
        eff = o.get("effect") or {}
        eff_html = ""
        if any(eff.get(x) for x in ("measure", "value", "ci", "p")):
            eff_html = ('<div class="eff">' + "".join(
                f'<span><i>{lbl}</i>{_esc(eff.get(x))}</span>' for x, lbl in (("measure", "指标"), ("value", "值"), ("ci", "CI"), ("p", "P"), ("sidedness", "检验"))
                if eff.get(x)) + "</div>")
        outcomes += (f'<div class="{card_cls(p)} oc k-{_esc(o.get("kind"))}"><div class="oc-h"><span class="kind">{kind_zh.get(o.get("kind"), "")}</span>'
                     f'<b>{_esc(o.get("endpoint_zh"))}</b> {badge(p)}</div><div class="res">{_esc(o.get("result_zh"))}</div>{eff_html}'
                     f'<div class="plain">💡 {_esc(o.get("plain_zh"))}</div>{chips(p)}</div>')

    def takeaways(sec: str) -> str:
        return "".join(
            f'<div class="{card_cls(f"$.{sec}[{i}]")}"><span class="tag">{_esc(t.get("tag"))}</span> {_esc(t.get("point_zh"))} {badge(f"$.{sec}[{i}]")}{chips(f"$.{sec}[{i}]")}</div>'
            for i, t in enumerate(guide.get(sec) or []) if isinstance(t, dict)
        ) or '<div class="muted">无</div>'

    terms = "".join(
        f'<tr class="{"unverified" if status_of.get(f"$.term_explainer[{i}]") == UNVERIFIED else ""}"><td><b>{_esc(t.get("term"))}</b></td><td>{_esc(t.get("zh"))}</td>'
        f'<td>{_esc(t.get("plain_zh"))}{"" if status_of.get(f"$.term_explainer[{i}]") != UNVERIFIED else " " + badge(f"$.term_explainer[{i}]")}'
        + "".join(f'<div class="gdiv">词表规范译名不同：{_esc(x.message)}</div>' for x in issues_by_path.get(f"$.term_explainer[{i}]", []) if x.code == "TERM_ZH_DIVERGES")
        + '</td></tr>'
        for i, t in enumerate(guide.get("term_explainer") or []) if isinstance(t, dict)
    )

    # aligned paragraphs (+ gate badges)
    seg_audit = {s.seg_id: s for s in (report.segments if report else [])}
    quotes_by_seg: dict[str, list[dict[str, str]]] = {}
    for q in validation.quotes:
        quotes_by_seg.setdefault(q["seg_id"], []).append(q)
    rows = ""
    for s in segments:
        a = seg_audit.get(s.seg_id)
        gate_html, tgt_html, st_cls = '<span class="muted small">no audit</span>', '<span class="muted">（无译文）</span>', "na"
        if a:
            st_cls = "fail" if a.status == SEVERITY_HARD_FAIL else ("warn" if a.status == SEVERITY_WARN else "pass")
            gate_html = f'<span class="gb g-{st_cls}">{_esc(a.status)}</span><span class="small muted"> {a.claims_checked} claims</span>'
            if a.findings:
                gate_html += "<details><summary>" + f"{len(a.findings)} finding(s)</summary>" + "".join(
                    f'<div class="fd f-{"fail" if f.severity == SEVERITY_HARD_FAIL else "warn"}"><b>{_esc(f.rule)}</b> {_esc(f.message)}</div>' for f in a.findings) + "</details>"
            tgt_html = html.escape(a.tgt_text)
        rows += (f'<div class="row r-{st_cls}" id="{_esc(s.seg_id)}"><div class="pid"><a href="#{_esc(s.seg_id)}">{_esc(s.seg_id)}</a>{gate_html}</div>'
                 f'<div class="src">{_mark_quotes(s.text, quotes_by_seg.get(s.seg_id, []))}</div><div class="tgt">{tgt_html}</div></div>')

    counts = validation.counts()
    prov_rows = ""
    if report:
        pv = report.provenance
        prov_rows = "".join(
            f'<div class="hk">{k}</div><div><code>{_esc(v)}</code> <button class="copy" data-c="{_esc(v)}">copy</button> <span class="muted small">{_esc(n)}</span></div>'
            for k, v, n in (("source_doc_sha256", pv.source_doc_sha256, pv.source_doc_path), ("glossary_sha256", pv.glossary_sha256, pv.glossary_path),
                            ("model_runtime_sha256", pv.model_runtime_sha256, (pv.model_runtime_config or {}).get("model", ""))))
    prov_rows += (f'<div class="hk">study_guide_sha256</div><div><code>{guide_sha}</code> <button class="copy" data-c="{guide_sha}">copy</button>'
                  f' <span class="muted small">{_esc(meta.get("guide_origin", "study guide JSON"))}</span></div>')
    page_title = title or f"学习导读 · {guide.get('doc_id', '')}"
    link = f'<a href="{_esc(meta["source_url"])}" target="_blank" rel="noopener">原文来源</a>' if meta.get("source_url") else ""
    status_line = (f'<span class="vok">{counts[VERIFIED] + counts[VERIFIED_NORMALIZED]} 项引文与数字已核对</span> '
                   f'<span class="vn">{counts[PENDING_INTERPRETATION]} 项待人工确认（推算 / 归属 / 解读）</span> '
                   + (f'<span class="unv">{counts[UNVERIFIED]} UNVERIFIED</span>' if counts[UNVERIFIED] else '<span class="muted small">0 unverified</span>'))
    gate_line = f'门禁：<span class="gb g-{"fail" if report.status == SEVERITY_HARD_FAIL else ("warn" if report.status == SEVERITY_WARN else "pass")}">{_esc(report.status)}</span>' if report else "门禁：未运行"

    return f"""<!DOCTYPE html>
<html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>{_esc(page_title)}</title>
<style>
:root{{--bg:#f6f7f9;--card:#fff;--line:#dde2e8;--ink:#1c2430;--muted:#5b6675;--accent:#2457c5;--accent-soft:#e7eefc;--ok:#1e7a3c;--ok-bg:#e6f4ea;
--warn:#8a5a00;--warn-bg:#fff4dc;--bad:#b3261e;--bad-bg:#fbe9e7;--q:#fff2a8;--n:#e9f1ff;--flash:#ffe066}}
@media (prefers-color-scheme:dark){{:root:not([data-theme="light"]){{--bg:#11151b;--card:#1a2029;--line:#2c3542;--ink:#e6eaf0;--muted:#9aa5b4;--accent:#7aa2ff;--accent-soft:#1f2b45;
--ok:#7bd88f;--ok-bg:#16301f;--warn:#ffcc66;--warn-bg:#352a12;--bad:#ff8a80;--bad-bg:#3a1d1b;--q:#4d4415;--n:#1d2c47;--flash:#6b5a12}}}}
:root[data-theme="dark"]{{--bg:#11151b;--card:#1a2029;--line:#2c3542;--ink:#e6eaf0;--muted:#9aa5b4;--accent:#7aa2ff;--accent-soft:#1f2b45;--ok:#7bd88f;--ok-bg:#16301f;
--warn:#ffcc66;--warn-bg:#352a12;--bad:#ff8a80;--bad-bg:#3a1d1b;--q:#4d4415;--n:#1d2c47;--flash:#6b5a12}}
*{{box-sizing:border-box}}html{{scroll-behavior:smooth}}body{{margin:0;background:var(--bg);color:var(--ink);font:15px/1.65 -apple-system,"Segoe UI","PingFang SC","Microsoft YaHei",sans-serif}}
header{{background:var(--card);border-bottom:1px solid var(--line);padding:14px 20px}}h1{{font-size:19px;margin:0 0 4px}}.sub{{color:var(--muted);font-size:13px}}
main{{max-width:1180px;margin:0 auto;padding:16px 20px 60px}}h2{{font-size:16px;margin:26px 0 10px;padding-left:8px;border-left:4px solid var(--accent)}}
.card{{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:14px 16px}}
.tldr{{margin:0;padding-left:20px}}.tldr li{{margin:6px 0}}
.grid{{display:grid;gap:10px;grid-template-columns:repeat(auto-fit,minmax(260px,1fr))}}
.item{{background:var(--card);border:1px solid var(--line);border-radius:8px;padding:10px 12px}}.item.na{{opacity:.7}}
.item.unverified{{border:2px solid var(--bad);background:var(--bad-bg)}}.k{{font-size:12px;color:var(--muted);font-weight:600}}
.oc-h{{display:flex;gap:8px;align-items:baseline;flex-wrap:wrap}}.kind{{font-size:11px;padding:1px 7px;border-radius:10px;background:var(--accent-soft);color:var(--accent)}}
.k-safety .kind{{background:var(--warn-bg);color:var(--warn)}}.res{{margin:4px 0}}.plain{{font-size:14px;color:var(--muted)}}
.eff{{display:flex;gap:6px;flex-wrap:wrap;margin:4px 0}}.eff span{{font-size:12.5px;border:1px solid var(--line);border-radius:6px;padding:1px 7px}}.eff i{{color:var(--muted);font-style:normal;margin-right:4px}}
.two{{display:grid;grid-template-columns:1fr 1fr;gap:12px}}.two h3{{font-size:14px;margin:0 0 8px}}.two .item{{margin-bottom:8px}}
.tag{{font-size:11px;padding:1px 7px;border-radius:10px;background:var(--warn-bg);color:var(--warn);font-weight:600}}
.evs{{margin-top:6px;display:flex;flex-direction:column;gap:3px}}.ev{{font-size:12.5px;color:var(--accent);text-decoration:none;border-left:2px solid var(--accent);padding-left:6px}}
.ev:hover{{background:var(--accent-soft)}}.ev.bad{{color:var(--bad);border-left-color:var(--bad);text-decoration:line-through}}
.vok{{font-size:11px;color:var(--ok);background:var(--ok-bg);border-radius:8px;padding:0 6px}}.vn{{font-size:11px;color:var(--warn);background:var(--warn-bg);border-radius:8px;padding:0 6px}}
.unv{{font-size:11.5px;font-weight:800;color:#fff;background:var(--bad);border-radius:4px;padding:1px 6px;letter-spacing:.02em}}.unv-why{{font-size:12px;color:var(--bad);margin-top:3px}}
table{{border-collapse:collapse;width:100%}}td,th{{border-bottom:1px solid var(--line);padding:6px 8px;text-align:left;vertical-align:top;font-size:14px}}tr.unverified td{{background:var(--bad-bg)}}
.rows .row{{display:grid;grid-template-columns:120px 1fr 1fr;gap:12px;padding:10px;border-bottom:1px solid var(--line);background:var(--card)}}
.rows .row:first-child{{border-radius:10px 10px 0 0}}.row.r-fail .pid{{border-left:4px solid var(--bad);padding-left:6px}}.row.r-warn .pid{{border-left:4px solid var(--warn);padding-left:6px}}
.row.flash{{animation:fl 1.8s ease}}@keyframes fl{{0%,40%{{background:var(--flash)}}100%{{background:var(--card)}}}}
.pid a{{font-family:ui-monospace,Consolas,monospace;font-weight:700;color:var(--ink);text-decoration:none;display:block}}
.gb{{font-size:11px;font-weight:700;border-radius:8px;padding:0 6px}}.g-pass{{background:var(--ok-bg);color:var(--ok)}}.g-warn{{background:var(--warn-bg);color:var(--warn)}}.g-fail{{background:var(--bad-bg);color:var(--bad)}}
.fd{{font-size:12px;margin-top:3px}}.f-fail{{color:var(--bad)}}.f-warn{{color:var(--warn)}}details summary{{cursor:pointer;font-size:12px;color:var(--muted)}}
mark.q{{background:var(--q);color:inherit;border-radius:3px}}mark.q.on{{outline:2px solid var(--accent)}}.n{{background:var(--n);border-radius:3px}}
.prov{{display:grid;grid-template-columns:170px 1fr;gap:4px 10px;font-size:12px}}.prov code{{word-break:break-all;font-family:ui-monospace,Consolas,monospace}}.hk{{color:var(--muted);font-family:ui-monospace,Consolas,monospace}}
.copy{{border:1px solid var(--line);background:transparent;color:var(--muted);border-radius:4px;font-size:11px;cursor:pointer}}.muted{{color:var(--muted)}}.small{{font-size:12px}}
.legend{{font-size:12.5px;color:var(--muted)}}.gdiv{{font-size:12px;color:var(--warn);margin-top:3px}}
@media (max-width:760px){{main{{padding:12px 16px 50px}}header{{padding:12px 16px}}.two{{grid-template-columns:1fr}}.rows .row{{grid-template-columns:1fr}}.prov{{grid-template-columns:1fr}}}}
</style></head><body>
<header><h1>{_esc(guide.get("title_zh") or page_title)}</h1>
<div class="sub">{_esc(guide.get("doc_id"))} · {_esc(meta.get("drug_name", ""))} · {_esc(meta.get("phase", ""))} {link} · 证据校验：{status_line} · {gate_line}
<button class="copy" id="theme">theme</button></div></header>
<main>
<h2>三句话看懂</h2><div class="card"><ol class="tldr">{tldr}</ol></div>
<h2>试验解剖</h2><div class="grid">{anatomy}</div>
<h2>核心结果（主要 / 关键次要终点 / 安全性）</h2><div class="grid">{outcomes}</div>
<h2>两种读法</h2><div class="two"><div><h3>二级投研视角</h3>{takeaways("equity_research_takeaways")}</div><div><h3>注册 RA 视角</h3>{takeaways("regulatory_ra_takeaways")}</div></div>
<h2>难点术语白话拆解</h2><div class="card"><table><tr><th>术语</th><th>规范译名</th><th>白话解释（背景知识，非本文数据）</th></tr>{terms}</table></div>
<p class="legend">点击蓝色引文可查看对应原文。程序核对引文和数字；定性解读需人工判断证据是否支持结论。<span class="unv">[UNVERIFIED CLAIM]</span> 表示引文或数字未通过程序核对。</p>
<h2>双语逐段对照与门禁质检</h2><div class="rows">{rows}</div>
<h2>溯源指纹</h2><div class="card prov">{prov_rows}</div>
<p class="legend">Schema {SCHEMA_VERSION}. 学习导读内容由结构化 JSON 渲染，HTML 与脚本均为确定性模板生成。</p>
</main>
<script>
(function(){{
  function go(seg,qid){{var r=document.getElementById(seg);if(!r)return;r.scrollIntoView({{behavior:'smooth',block:'center'}});
    r.classList.remove('flash');void r.offsetWidth;r.classList.add('flash');
    document.querySelectorAll('mark.q.on').forEach(function(m){{m.classList.remove('on')}});
    if(qid)document.querySelectorAll('mark.q').forEach(function(m){{if((' '+m.dataset.q+' ').indexOf(' '+qid+' ')>=0)m.classList.add('on')}});
    history.replaceState(null,'','#'+seg);}}
  document.querySelectorAll('a.ev, .pid a').forEach(function(a){{a.addEventListener('click',function(e){{e.preventDefault();go(a.getAttribute('href').slice(1),a.dataset.q)}})}});
  document.querySelectorAll('.copy[data-c]').forEach(function(b){{b.addEventListener('click',function(){{if(navigator.clipboard)navigator.clipboard.writeText(b.dataset.c);b.textContent='copied'}})}});
  document.getElementById('theme').addEventListener('click',function(){{var r=document.documentElement,d=r.dataset.theme?r.dataset.theme==='dark':matchMedia('(prefers-color-scheme: dark)').matches;r.dataset.theme=d?'light':'dark'}});
  if(location.hash)setTimeout(function(){{go(location.hash.slice(1))}},50);
}})();
</script></body></html>
"""


def write_study_guide_html(path: str | Path, **kwargs: Any) -> Path:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(render_study_guide_html(**kwargs), encoding="utf-8")
    return out


# ---------------------------------------------------------------------------------- pipeline helpers & CLI
def audit_translation(source_path: str | Path, translations: dict[str, str], glossary_path: str | Path,
                      model_meta: dict[str, Any]) -> tuple[list[Segment], AuditReport]:
    from .aligner import verify_alignment
    from .gate import run_audit_gate
    from .glossary import load_glossary
    from .provenance import ProvenanceBundle

    segs = segment_file(source_path)
    prov = ProvenanceBundle.build(source_doc_path=source_path, glossary_path=glossary_path, model_runtime_config=model_meta)
    report = run_audit_gate(verify_alignment(segs, translations), load_glossary(glossary_path), prov)
    return segs, report


def _manifest_meta(doc_id: str) -> dict[str, Any]:
    for rel in ("corpus/manifest.yaml", "corpus/manifest_claude.yaml"):
        p = REPO_ROOT / rel
        if p.exists():
            for d in (yaml.safe_load(p.read_text(encoding="utf-8")) or {}).get("documents", []):
                if d.get("doc_id") == doc_id:
                    return d
    return {}


def run_demo(out_dir: str | Path = REPO_ROOT / "outputs" / "study_guides",
             fewshot_path: str | Path = DEFAULT_FEWSHOT,
             translations_path: str | Path = REPO_ROOT / "prompts" / "study_guide_demo_translations.yaml",
             glossary_path: str | Path | None = None) -> list[Path]:
    """Render the gold exemplars that have reference translations into outputs/study_guides/."""
    glossary_path = Path(glossary_path) if glossary_path else default_glossary_path()
    gterms = load_glossary(glossary_path)
    pack = load_fewshot_pack(fewshot_path)
    trans = yaml.safe_load(Path(translations_path).read_text(encoding="utf-8"))
    written = []
    for ex in pack["examples"]:
        did = ex["doc_id"]
        if did not in trans.get("documents", {}):
            continue
        meta = _manifest_meta(did)
        src = REPO_ROOT / meta["local_path"]
        tmap = trans["documents"][did]["segments"]
        segs, report = audit_translation(src, tmap, glossary_path, {
            "model": "human-reference-translation", "quant": "NONE", "prompt_version": SCHEMA_VERSION,
            "translator": trans.get("translator", "")})
        val = validate_study_guide_against_segments(ex["gold"], segs, gterms)
        meta = dict(meta, guide_origin="hand-written gold exemplar (prompts/study_guide_fewshot.yaml)")
        written.append(write_study_guide_html(Path(out_dir) / f"{did}.study.html", guide=ex["gold"], segments=segs,
                                              validation=val, report=report, doc_meta=meta))
    return written


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="BioTrans-Audit study-guide engine")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("demo", help="render gold exemplars to outputs/study_guides/")
    r = sub.add_parser("render", help="render a guide JSON against a source text")
    r.add_argument("--source", required=True)
    r.add_argument("--guide", required=True)
    r.add_argument("--translation", help="JSON {seg_id: zh_text}; enables the audit gate")
    r.add_argument("--glossary", default=None, help="default: glossary/core_v0.5.yaml, else core_v0.4.yaml / core_v0.3.yaml / core_v0.2.yaml")
    r.add_argument("--out", required=True)
    r.add_argument("--allow-protected", action="append", default=[], metavar="SET_NAME")
    r.add_argument("--access-reason", default="")
    g = sub.add_parser("generate", help="ask a local model for a guide, validate, optionally render")
    g.add_argument("--source", required=True)
    g.add_argument("--doc-id", default=None)
    g.add_argument("--profile", default=None,
                   help="profile in models/profiles.yaml; default: default_study_guide_profile, else qwen3.6-35b-a3b")
    g.add_argument("--glossary", default=None, help="default: glossary/core_v0.5.yaml, else core_v0.4.yaml / core_v0.3.yaml / core_v0.2.yaml")
    g.add_argument("--no-glossary", action="store_true", help="do not share controlled terms with the model")
    g.add_argument("--profiles", default=str(REPO_ROOT / "models" / "profiles.yaml"))
    g.add_argument("--max-examples", type=int, default=None)
    g.add_argument("--json-schema", action="store_true", help="send response_format=json_schema (LM Studio / vLLM)")
    g.add_argument("--out", required=True)
    g.add_argument("--html", default=None)
    g.add_argument("--allow-protected", action="append", default=[], metavar="SET_NAME")
    g.add_argument("--access-reason", default="")
    a = ap.parse_args(argv)
    if a.cmd in ("render", "generate"):
        # formal hold-out documents are refused before reading; diagnostic sets are logged (stage 3, item 2)
        from .split_guard import AccessGrant, guard_source_files
        grant = AccessGrant(tuple(a.allow_protected), a.access_reason) if a.allow_protected else None
        guard_source_files([a.source], REPO_ROOT, grant, entry=f"study_guide.{a.cmd}")

    if a.cmd == "demo":
        for p in run_demo():
            print(f"[OK] {p}")
        return 0
    if a.cmd == "render":
        guide = json.loads(Path(a.guide).read_text(encoding="utf-8"))
        gpath = Path(a.glossary) if a.glossary else default_glossary_path()
        if a.translation:
            segs, report = audit_translation(a.source, json.loads(Path(a.translation).read_text(encoding="utf-8")), gpath, {"model": "external", "quant": "unknown"})
        else:
            segs, report = segment_file(a.source), None
        val = validate_study_guide_against_segments(guide, segs, load_glossary(gpath))
        write_study_guide_html(a.out, guide=guide, segments=segs, validation=val, report=report, doc_meta=_manifest_meta(guide.get("doc_id", "")))
        print(json.dumps(val.counts()), f"-> {a.out}")
        return 0 if val.ok else 3
    if a.cmd == "generate":
        cfg = resolve_study_guide_config(a.profiles, a.profile)
        segs = segment_file(a.source)
        did = a.doc_id or Path(a.source).stem
        gpath = None if a.no_glossary else Path(a.glossary) if a.glossary else default_glossary_path()
        gterms = load_glossary(gpath) if gpath else None
        meta: dict[str, Any] = {}
        try:
            guide, val, _raw = generate_study_guide(segs, did, cfg, max_examples=a.max_examples, json_schema=a.json_schema,
                                                    glossary_terms=gterms, meta_out=meta)
        except StudyGuideJSONError as exc:
            # Keep every raw reply so the failure can be diagnosed (R-10).
            fail = Path(a.out).with_suffix(".raw_fail.txt")
            parts = [f"# error: {exc}"]
            if meta.get("first_attempt_raw"):
                parts += ["# attempt 1", meta["first_attempt_raw"]]
            parts += ["# last attempt", exc.raw]
            fail.write_text("\n\n".join(parts), encoding="utf-8")
            print(f"JSON failure; raw replies saved to {fail}", file=sys.stderr)
            return 4
        meta.update({"profile": cfg.profile_name, "model": cfg.model, "glossary": str(gpath) if gpath else None})
        Path(a.out).write_text(json.dumps({"guide": guide, "validation": val.to_dict(), "generation": meta},
                                          ensure_ascii=False, indent=1), encoding="utf-8")
        if a.html:
            write_study_guide_html(a.html, guide=guide, segments=segs, validation=val, doc_meta=dict(_manifest_meta(did), guide_origin=f"model {cfg.model}"))
        print(json.dumps(val.counts()), f"-> {a.out}")
        return 0 if val.ok else 3
    return 1


if __name__ == "__main__":
    sys.exit(main())
