"""Deterministic clinical & regulatory claim audit gate (v0.5.4 candidate; v0.5.3 = sha256 3a6fd0556aa6; v0.5.2 = Git 9901c0b, v0.5.1 = card s6-gate-v051,
v0.5 = Git ff11c66, v0.4 = Git bea6b91). v0.5.2: comparator negation scope by sentence class, negated English word
comparators, fused Chinese negated comparators, biomarker-name numbers, plural companion words (glossary.py).

Runs ONLY on verified 1-to-1 AlignedPair objects. Checks:
1. Numeric & statistical value conservation (with Phase/Grade Roman/Chinese anti-FP normalization)
2. High-risk dosing unit & schedule conservation (HARD_FAIL on unit swap/drop)
3. Mapping-level controlled terminology & forbidden-translation check (anti-false-positive)
4. Regulatory modal verb fidelity (shall)
5. High-risk clinical logic & negation fidelity (not statistically significant, numerical trend, unless/except,
   interpretive caveats: interpret with caution / play of chance / hypothesis-generating)
6. Document-level cross-segment terminology consistency (WARN on term drift across paragraphs)
7. v0.5 hard rules from S4 rule candidates (dev set): comparison operator on a number kept, event counts not
   turned into person counts, 'not reached / not estimable' value status kept, person-time rate denominator kept
8. v0.5.1 rules: non-95% confidence level kept on its interval (HARD_FAIL), one-/two-sided qualifier not flipped
   (HARD_FAIL) or dropped (WARN), placebo-to-drug switch / crossover arm not reduced to 安慰剂组 (WARN)
9. v0.5.3 rules: numbers that traded dimensions (12% / 6 weeks -> 6% / 12周) or numerator and denominator (HARD_FAIL);
   a one-way or ambiguous change of dimension is held for review (WARN)
10. v0.5.4 (glossary v0.5): an abbreviation is read in the sense the document gives it. Rendered with the glossary's meaning
   although the source means another one: ABBREV_SENSE_MISMATCH, always WARN and held for review (requires_review), never HARD_FAIL. It
   failed three blind rounds (2026-12-25), and an independent review found correct translations among its severe marks: spelling
   variants (nonsmall cell), ordinary phrases in front of a bracket ('higher risk (HR 1.78)'), an abbreviation used in both meanings.
   Rendered correctly: no missing-term warning. A rendering the glossary forbids still is GLOSSARY_FORBIDDEN_MAPPING, HARD_FAIL, whatever
   the abbreviation means, exactly as in v0.5.3
"""

from __future__ import annotations

import re
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from decimal import Decimal
from fractions import Fraction
from typing import Any

from .aligner import AlignedPair
from .glossary import (SENSE_OTHER, SENSE_OWN, GlossaryTerm, match_terms_in_text, spelled_out_in, term_readings, term_sense)
from .provenance import ProvenanceBundle

SEVERITY_HARD_FAIL = "HARD_FAIL"
SEVERITY_WARN = "WARN"

HIGH_RISK_UNITS: tuple[tuple[str, re.Pattern[str], re.Pattern[str]], ...] = (
    ("mg/kg", re.compile(r"(?<![A-Za-z])mg/kg\b", re.IGNORECASE), re.compile(r"mg/kg|毫克/千克|毫克每千克", re.IGNORECASE)),
    ("mg/m2", re.compile(r"(?<![A-Za-z])mg/m[²2]\b", re.IGNORECASE), re.compile(r"mg/m[²2]|毫克/平方米", re.IGNORECASE)),
    ("mg/m3", re.compile(r"(?<![A-Za-z])mg/m[³3]\b", re.IGNORECASE), re.compile(r"mg/m[³3]|毫克/立方米", re.IGNORECASE)),
    ("ug", re.compile(r"(?<![A-Za-z])(?:µg|μg|mcg|ug)(?![A-Za-z])", re.IGNORECASE), re.compile(r"µg|μg|mcg|ug|微克", re.IGNORECASE)),
    ("Q2W", re.compile(r"\bQ2W\b"), re.compile(r"Q2W|每2周|每两周|每 2 周")),
    ("Q3W", re.compile(r"\bQ3W\b"), re.compile(r"Q3W|每3周|每三周|每 3 周")),
    ("Q4W", re.compile(r"\bQ4W\b"), re.compile(r"Q4W|每4周|每四周|每 4 周")),
    ("BID", re.compile(r"\bBID\b"), re.compile(r"BID|每日两次|每日2次|一天两次")),
    ("QD", re.compile(r"\bQD\b"), re.compile(r"QD|每日一次|每日1次|一天一次")),
)

# Separate attached clinical units (e.g. "5.4mg/kg" -> "5.4 mg/kg", "100mg/m³" -> "100 mg/m³") before tokenizing numbers
_ATTACHED_UNIT_RE = re.compile(
    r"(\d)(mg/kg|mg/m[²³23]|mg|µg|μg|mcg|ug|kg|g|mL|ml|dL|L|IU|mmol|µmol|μmol|nmol|pmol)(?![A-Za-z])",
    re.IGNORECASE,
)
# Normalize Lancet middle-dot decimals ("0·66" -> "0.66") and leading-decimal values ("P = .008" -> "P = 0.008")
_MIDDOT_DECIMAL_RE = re.compile(r"(\d)[·⋅](\d)")
_LEADING_DECIMAL_RE = re.compile(r"(?<![0-9A-Za-z])\.(\d+)")

# Exclude preceding '.' so fractional digits of a skipped number are never extracted alone,
# while allowing numeric range hyphens like "0.54-0.80" to match both "0.54" and "0.80".
_NUM_PATTERN = re.compile(
    r"(?<![A-Za-z0-9\.])\d{1,3}(?:,\d{3})+(?:\.\d+)?(?![A-Za-z0-9])|"
    r"(?<![A-Za-z0-9\.])\d+(?:\.\d+)?(?![A-Za-z0-9])"
)
_ALNUM_CODE_PATTERN = re.compile(r"\b[A-Za-z]+[-_]?[A-Za-z0-9]*\d+[A-Za-z0-9\-]*\b")
# v0.5.2: the number inside a spelled-out biomarker name is part of the name, like the masked code 'HER2' /
# 'PD-L1'. 'human epidermal growth factor receptor 2' <-> 'HER2' <-> '人表皮生长因子受体2' must not count as a
# lost or added value. Explicit families only (HER, PD-1/PD-L1/PD-L2, CTLA-4, VEGFR, FGFR, Ki-67 style codes are
# already masked); a bare '<receptor> N' outside these families is still counted.
_BIOMARKER_NAME_RE = re.compile(
    r"(?:\b(?:human\s+)?epidermal\s+growth\s+factor\s+receptor(?:\s+type)?|"
    r"\bprogrammed\s+(?:cell\s+)?death(?:[\s-]+(?:protein|ligand|receptor))?|"
    r"\bcytotoxic\s+T[\s-]+lymphocyte(?:[\s-]+associated)?(?:\s+(?:antigen|protein))?|"
    r"\b(?:vascular\s+endothelial|fibroblast)\s+growth\s+factor\s+receptor(?:\s+type)?)"
    r"[\s-]*\d{1,2}(?![\d.%])|"
    r"(?:人?表皮生长因子受体|程序性(?:细胞)?死亡(?:蛋白|配体|受体)?|细胞毒性\s*T\s*淋巴细胞(?:相关)?(?:抗原|蛋白)?|"
    r"(?:血管内皮|成纤维细胞)生长因子受体)\s*[-－]?\s*\d{1,2}(?![\d.%])",
    re.IGNORECASE,
)
_UNIT_EXPONENT_PATTERN = re.compile(r"(?<![A-Za-z])mg/m[²³23]\b|\bm[²³23]\b|\bQ\d+W\b", re.IGNORECASE)

# Normalize legitimate Chinese clinical Phase/Grade Roman or Chinese numerals to Arabic digits
# so "Phase 3" -> "III期" / "三期" and "Grade 3" -> "三级" do not trigger false numeric fails.
_ZH_PHASE_GRADE_SUBS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"III\s*期|Ⅲ\s*期|三\s*期"), "3期"),
    (re.compile(r"II\s*期|Ⅱ\s*期|二\s*期"), "2期"),
    (re.compile(r"(?<![IⅠ])I\s*期|Ⅰ\s*期|一\s*期"), "1期"),
    (re.compile(r"IV\s*期|Ⅳ\s*期|四\s*期"), "4期"),
    (re.compile(r"五\s*级"), "5级"),
    (re.compile(r"四\s*级"), "4级"),
    (re.compile(r"三\s*级"), "3级"),
    (re.compile(r"二\s*级"), "2级"),
    (re.compile(r"一\s*级"), "1级"),
)

# ---- Source-side caveat patterns (v0.3.1: variants found in train_pre2026 added, remediation R04) ----
_NOT_SIG_RE = re.compile(
    r"\b(?:not\s+statistically\s+significant|no\s+statistically\s+significant\s+difference|"
    r"did\s+not\s+reach\s+statistical\s+significance|failed\s+to\s+reach\s+statistical\s+significance|"
    r"did\s+not\s+meet\s+statistical\s+significance|no\s+significant\s+differences?|"
    r"not\s+significantly\s+different|did\s+not\s+differ\s+significantly|"
    r"(?<!-)not\s+significant|non-?significant(?!\s+trend))\b",
    re.IGNORECASE,
)
_SUPERIORITY_NOT_SHOWN_RE = re.compile(
    r"\bsuperiority\b[^.;]{0,60}\b(?:not\s+|could\s+not\s+be\s+)(?:demonstrated|established|shown|proven)\b|"
    r"\b(?:did\s+not|failed\s+to)\s+(?:demonstrate|show|establish|prove)\s+superiority\b",
    re.IGNORECASE,
)
_NOT_SUPERIOR_RE = re.compile(r"\bnot\s+superior\s+to\b", re.IGNORECASE)
_NOT_FORMALLY_TESTED_RE = re.compile(
    r"\b(?:was\s+not\s+formally\s+tested|were\s+not\s+formally\s+tested|not\s+formally\s+tested)\b",
    re.IGNORECASE,
)
_NOT_MULTIPLICITY_ADJ_RE = re.compile(
    r"\b(?:not\s+adjusted\s+for\s+(?:multiplicity|multiple\s+(?:comparisons|testing))|unadjusted\s+for\s+multiplicity|"
    r"without\s+(?:adjustment|correction)\s+for\s+(?:multiplicity|multiple\s+(?:comparisons|testing))|"
    r"not\s+corrected\s+for\s+multipl(?:icity|e\s+(?:comparisons|testing))|not\s+controlled\s+for\s+multiplicity)\b",
    re.IGNORECASE,
)
_NOMINAL_P_RE = re.compile(r"\b(?:nominal|unadjusted)\s+p(?:-value)?\b", re.IGNORECASE)
_IMMATURE_DATA_RE = re.compile(
    r"\b(?:data\s+were\s+immature|data\s+are\s+immature|data\s+remain(?:ed|s)?\s+immature|"
    r"survival\s+(?:data\s+)?(?:was|were)\s+immature|"
    r"(?:OS|overall\s+survival|survival)(?:\s+\(OS\))?(?:\s+data)?\s+(?:was|were|is|are|remain(?:ed|s)?)\s+"
    r"(?:highly\s+|still\s+)?(?:immature|not\s+(?:yet\s+)?mature)|data\s+(?:were\s+)?not\s+(?:yet\s+)?mature)\b",
    re.IGNORECASE,
)
_ENDPOINT_NOT_MET_RE = re.compile(
    r"\b(?:primary\s+(?:end\s?point|outcome)s?\s+(?:was|were)\s+not\s+met|did\s+not\s+meet\s+(?:its|the)\s+primary\s+(?:end\s?point|outcome))\b",
    re.IGNORECASE,
)
_TREND_RE = re.compile(r"\b(?:numerical\s+trend|trend\s+toward|non-significant\s+trend)\b", re.IGNORECASE)
# v0.5 (TRAP-014 class): interpretive caveats that RA treats as required wording but that are easily dropped
# as boilerplate. Each caveat kind has its own target-side keep pattern.
_INTERPRET_CAUTION_RE = re.compile(
    r"\b(?:interpret(?:ed|ing|ation)?\s+(?:\w+\s+){0,2}?(?:with\s+(?:\w+\s+)?(?:caution|care)|cautiously|carefully)|"
    r"(?:caution|care)\s+(?:is\s+|should\s+be\s+)?(?:needed|required|warranted|advised|taken|exercised)\s+"
    r"(?:when|in)\s+interpret(?:ing|ation))\b",
    re.IGNORECASE,
)
_PLAY_OF_CHANCE_RE = re.compile(
    r"\b(?:play\s+of\s+chance|due\s+to\s+chance|(?:reflect|represent|be\s+explained\s+by)\s+chance|"
    r"chance\s+(?:finding|findings|occurrence|variation)|by\s+chance\s+alone)\b",
    re.IGNORECASE,
)
_HYPOTHESIS_GENERATING_RE = re.compile(r"\bhypothesis[- ]generating\b", re.IGNORECASE)
_EXCEPTION_RE = re.compile(r"\b(?:unless|except\s+for|except\s+when)\b", re.IGNORECASE)

# ---- Target-side checks (v0.3.1). Single negation characters are only trusted after removing common
# clinical compounds that contain them (无进展生存期, 不良事件, 反应 ...), and are tied to the predicate
# they negate, within one clause (remediation R04 / red-team P0-1). ----
_ZH_COMPOUND_MASK = re.compile(
    r"无进展|无病|无事件|无复发|无转移|无远处转移|无治疗失败|无疾病|无论|不良|不可切除|不耐受|不适用|不可评估|不详|"
    r"不同|不仅|不断|非劣|非小细胞|非鳞|非瓣膜|非感染|非致死|非肿瘤|"
    r"反应|应答|相应|适应|效应|供应|对应|响应|应用|此外|另外|外周|体外|额外|以外的?治疗"
)
_ZH_CLAUSE_SPLIT = re.compile(r"[，,。；;：:（）()\[\]【】]")
_ZH_NEG = r"(?:未|无|不|没有|并未|并无|未能|尚未|尚无|非)"
# bound negator for NOT_SIG: the negating morpheme itself, followed only by closed-class fillers
_ZH_NEG_BOUND = r"(?:并不|并未|并无|尚未|尚无|未能|没有|未见|未|无|不|非)"
_ZH_SIG_FILL = r"在|于|统计学上|统计学|上|具有|具|有|达到|达|存在|出现|观察到|显示出?|呈现|明显|的|任何|性"
_ZH_EVIDENCE_VERB = r"(?:证明|证实|确立|显示出?|表明|观察到|得出|验证)"
_ZH_SUPERIOR = r"(?:优于|优效性?|更优|更好|更佳|更高|(?:较|更加)优)"
_ZH_NO_EVIDENCE = r"(?:并未|尚未|未能|没有|未经|未|无法|不能|未获)"
_ZH_SIG_PRED = r"(?:显著|统计学(?:意义|差异|显著)|(?:明显|显著性?)?差异|意义)"
# v0.5 (TRAP-010 class): "No significant difference was observed between A and B" is naturally rendered
# 未观察到[两组间 / A与B之间 / 与安慰剂组相比]有统计学显著差异: a comparison scope sits between the negated
# observation verb and the predicate. Only an observation/existence verb may open the scope (so 未经治疗的…
# never counts), and the scope stays inside one clause, holds no negator or clause conjunction, and must
# end in a comparison marker.
_ZH_OBS_VERB = r"(?:观察到|观测到|发现|见到|见|检测到|显示出?|存在|出现|证实)"
_ZH_COMPARE_SCOPE = (r"(?:在|于)?[^，,。；;：:未无不没非且但而]{1,16}?(?:之间|间|相比较?|比较|对比)"
                     # optional endpoint named after the scope: 两组间OS有… / 两组间无进展生存期有… (masked □□□生存期)
                     r"(?:的)?(?:[A-Za-z]{2,6}|[□一-鿿]{1,6}?(?:生存期?|率))?")
_ZH_KEEP = {
    # explicit negator + predicate binding: between the negator and the predicate only a closed set of
    # function words may appear, so 非常显著 / 无需调整剂量即可显著 / 不少…显著 never count as negation
    "NOT_SIG": re.compile(
        rf"{_ZH_NEG_BOUND}(?:{_ZH_SIG_FILL}){{0,3}}{_ZH_SIG_PRED}|"
        rf"差异(?:{_ZH_SIG_FILL}){{0,2}}{_ZH_NEG_BOUND}(?:{_ZH_SIG_FILL}){{0,3}}(?:显著|统计学|意义)|"
        rf"{_ZH_NEG_BOUND}(?:{_ZH_SIG_FILL}){{0,2}}{_ZH_OBS_VERB}{_ZH_COMPARE_SCOPE}(?:{_ZH_SIG_FILL}){{0,3}}{_ZH_SIG_PRED}"
    ),
    "SUPERIORITY": re.compile(
        rf"{_ZH_NO_EVIDENCE}(?:能|充分|明确|有效|统计学上|成功|获得|得到){{0,2}}{_ZH_EVIDENCE_VERB}"
        rf"(?:(?!(?:不|无|未|没))[^，,。；;]){{0,24}}?{_ZH_SUPERIOR}|"
        rf"优效性?(?:尚|并|仍)?{_ZH_NO_EVIDENCE}(?:被|予以|获得|得到)?{_ZH_EVIDENCE_VERB}"
        rf"|未(?:能)?(?:达到|确立)优效(?:性)?(?:标准|界值|阈值)"
    ),
    "NOT_SUPERIOR": re.compile(
        r"(?:不|未|没有|并不|并非)优于|(?:不|未|没有|并不|并非)比[^，,。；;]{1,12}?(?:(?:更|较)?优|更好)|"
        r"不具(?:有|备)?优效"
    ),
    "MULTIPLICITY": re.compile(
        rf"{_ZH_NEG}[^，。；]{{0,6}}(?:经过?|进行|作|做|对)?[^，。；]{{0,4}}多重[^，。；]{{0,6}}(?:校正|调整|控制)|"
        rf"多重[^，。；]{{0,6}}{_ZH_NEG}[^，。；]{{0,4}}(?:校正|调整|控制)"
    ),
    "NOT_FORMALLY_TESTED": re.compile(
        r"(?:未|没有|并未|未曾|尚未)[^，。；]{0,4}(?:经过?|作|做|进行)?(?:过)?[^，。；]{0,3}正式[^，。；]{0,12}检验"
    ),
    "IMMATURE": re.compile(r"(?:未|不|尚未|尚不|并未|没有)[^，。；]{0,4}成熟|成熟度(?:不足|不够|有限|较低)|不够成熟"),
    "NOMINAL": re.compile(r"名义|未校正|未经校正|未调整|未经调整|未经多重"),
    "NOT_MET": re.compile(rf"{_ZH_NEG}[^，。；]{{0,4}}(?:达到|达成|满足|实现)"),
    # 应 is a modal only outside its (closed) set of non-modal compounds; 应急/应激/应变 etc. do not count
    "SHALL": re.compile(r"应当|必须|务必|须|(?<![反相适效供对响呼照感顺答报回内策])应(?!用|答|对|急|激|变|聘|邀|届|酬|付|征|运|收|声|景|诉)"),
    "EXCEPTION": re.compile(r"除非|除了|除[^，。；]{0,12}(?:外|以外)|例外|但[^，。；]{0,4}除外"),
    # v0.5 interpretive caveats (TRAP-014 class)
    "CAUTION": re.compile(r"谨慎|慎重|审慎|小心"),
    "CHANCE": re.compile(r"偶然|机遇|巧合|随机(?:误差|波动|变异|因素)|机会因素"),
    "HYPOTHESIS": re.compile(r"假设"),
}
_ZH_NEGATIVE_RESULT = re.compile(r"阴性|无效|无获益|没有获益")
_ZH_BIOMARKER_NEG = re.compile(r"(?:HER2|PD-L1|EGFR|ALK|ROS1|BRAF|KRAS|ER|PR|HR|激素受体|雌激素受体|孕激素受体|受体|突变|表达)\s*[-－]?\s*阴性")

_EN_CLAUSE_BREAK = r"[;!?]|\.(?=\s+[A-Z]|$)|\b(?:but|whereas|however|while)\b"
_EN_CLAIM_SPLIT = re.compile(rf"{_EN_CLAUSE_BREAK}|,(?!\d{{3}}\b)")
_EN_OBLIGATION_SPLIT = re.compile(_EN_CLAUSE_BREAK)
_ZH_CLAIM_SPLIT = re.compile(r"[，。；;！？!?]|,(?!\d{3}\b)|(?:但是|但|然而|而(?=[\u3400-\u9fffA-Za-z]))")
_ENDPOINT_EN = re.compile(
    r"\b(?:(?P<PFS>progression[- ]free survival|PFS)|(?P<DFS>disease[- ]free survival|DFS)|"
    r"(?P<EFS>event[- ]free survival|EFS)|(?P<OS>overall survival|OS)|"
    r"(?P<ORR>objective response rates?|ORR)|(?P<DCR>disease control rates?|DCR))\b", re.I
)
_ENDPOINT_ZH = re.compile(
    r"(?P<PFS>无进展生存期?|(?<![A-Za-z])PFS(?![A-Za-z]))|(?P<DFS>无病生存期?|(?<![A-Za-z])DFS(?![A-Za-z]))|"
    r"(?P<EFS>无事件生存期?|(?<![A-Za-z])EFS(?![A-Za-z]))|(?P<OS>总生存期?|总体生存期?|(?<![A-Za-z])OS(?![A-Za-z]))|"
    r"(?P<ORR>客观(?:缓解|应答|反应)率|(?<![A-Za-z])ORR(?![A-Za-z]))|"
    r"(?P<DCR>疾病控制率|(?<![A-Za-z])DCR(?![A-Za-z]))", re.I
)
_COORDINATION = re.compile(r"\s*(?:、|和|与|及|以及|或|and|or|/)\s*", re.I)
_SHALL_ACTIONS = (
    (r"archiv(?:e|ed|ing)|fil(?:e|ed|ing)", r"(?:归档|存档)(?!后|前|时)"),
    (r"notif(?:y|ied)|inform(?:ed)?", r"(?:通知|告知|通报)(?!后|前|时)"),
    (r"retain(?:ed)?|preserv(?:e|ed)", r"(?:保留|保存|留存)(?!后|前|时)"),
    (r"submit(?:ted)?", r"(?:提交|报送|递交)(?!后|前|时)"),
    (r"report(?:ed)?", r"(?:报告|上报|汇报)(?!后|前|时)"),
    (r"record(?:ed)?|document(?:ed)?", r"(?:记录|记载|登记)(?!后|前|时)"),
)
_EN_SHALL = re.compile(r"\bshall(?:\s+(?P<negative>not|never)\b)?", re.I)
_EN_ACTION = re.compile(
    "|".join(rf"\b(?P<A{i}>{forms})\b" for i, (forms, _) in enumerate(_SHALL_ACTIONS)), re.I
)
_ZH_ACTION = re.compile("|".join(rf"(?P<A{i}>{forms})" for i, (_, forms) in enumerate(_SHALL_ACTIONS)))
_ZH_MODAL_SCOPE = re.compile(
    rf"(?P<prohibit>不得|严禁|禁止|(?<!非)不可)|(?P<mandatory>{_ZH_KEEP['SHALL'].pattern})|"
    r"(?P<weak>(?<![认许准])可(?:以|选择)?(?!能|见|疑|判|靠|行)|建议|酌情|无需|无须|不必|不应(?:当)?)"
)


def _zh_masked(text: str) -> str:
    return _ZH_COMPOUND_MASK.sub(lambda m: "□" * len(m.group(0)), text)


@dataclass(frozen=True)
class Finding:
    seg_id: str
    rule: str
    severity: str  # HARD_FAIL | WARN
    message: str
    evidence: str
    # High-risk WARN: the segment must go to human review and cannot be released unreviewed (R09).
    requires_review: bool = False


@dataclass(frozen=True)
class SegmentAudit:
    seg_id: str
    src_text: str
    tgt_text: str
    status: str  # PASS | WARN | HARD_FAIL
    claims_checked: int
    findings: list[Finding]


@dataclass(frozen=True)
class AuditReport:
    status: str  # PASS | WARN | HARD_FAIL
    total_segments: int
    total_claims_checked: int
    hard_fail_count: int
    warn_count: int
    provenance: ProvenanceBundle
    segments: list[SegmentAudit]

    def to_dict(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "total_segments": self.total_segments,
            "total_claims_checked": self.total_claims_checked,
            "hard_fail_count": self.hard_fail_count,
            "warn_count": self.warn_count,
            "provenance": self.provenance.to_dict(),
            "segments": [
                {
                    "seg_id": s.seg_id,
                    "src_text": s.src_text,
                    "tgt_text": s.tgt_text,
                    "status": s.status,
                    "claims_checked": s.claims_checked,
                    "findings": [asdict(f) for f in s.findings],
                }
                for s in self.segments
            ],
        }


_ZH_PHASE_TOKEN = r"(?:IV|III|II|I|Ⅳ|Ⅲ|Ⅱ|Ⅰ|[1-4])"
_ZH_PHASE_SLASH_RE = re.compile(
    rf"({_ZH_PHASE_TOKEN})([abAB]?)\s*/\s*({_ZH_PHASE_TOKEN})([abAB]?)\s*期"
)
_ZH_PHASE_TOKEN_MAP = {"I": "1", "Ⅰ": "1", "II": "2", "Ⅱ": "2", "III": "3", "Ⅲ": "3", "IV": "4", "Ⅳ": "4"}


def _expand_phase_slash(m: re.Match[str]) -> str:
    """'I/II期', 'Ⅰb/Ⅱ期', '1/2期' -> '1期/2期' ('1b期' stays a masked alphanumeric code, like 'Phase 1b')."""
    a = _ZH_PHASE_TOKEN_MAP.get(m.group(1), m.group(1))
    b = _ZH_PHASE_TOKEN_MAP.get(m.group(3), m.group(3))
    return f"{a}{m.group(2).lower()}期/{b}{m.group(4).lower()}期"


def _normalize_zh_clinical_numerals(text: str) -> str:
    out = _ZH_PHASE_SLASH_RE.sub(_expand_phase_slash, text)
    for pat, repl in _ZH_PHASE_GRADE_SUBS:
        out = pat.sub(repl, out)
    return out


_CJK_LATIN_BOUNDARY = re.compile(r"(?<=[㐀-鿿])(?=[A-Za-z])|(?<=[A-Za-z0-9])(?=[㐀-鿿])")


def extract_numbers(text: str, is_zh: bool = False) -> list[str]:
    """Extract normalized standalone numbers while masking drug codes and unit exponents."""
    cleaned = _normalize_zh_clinical_numerals(text) if is_zh else text
    if is_zh:
        # "抗PD-1" has no regex word boundary between 抗 and P, so the code would not be masked and a
        # stray "1" would be extracted; separate CJK from Latin first.
        cleaned = _CJK_LATIN_BOUNDARY.sub(" ", cleaned)
    # "2-sided" / "1-tailed" are words (双侧/单侧), not numeric claims
    cleaned = re.sub(r"(?<![\d.])[12]-(?=(?:sided|tailed)\b)", " ", cleaned, flags=re.IGNORECASE)
    cleaned = _MIDDOT_DECIMAL_RE.sub(r"\1.\2", cleaned)
    cleaned = _LEADING_DECIMAL_RE.sub(r"0.\1", cleaned)
    cleaned = _ATTACHED_UNIT_RE.sub(r"\1 \2", cleaned)
    cleaned = _UNIT_EXPONENT_PATTERN.sub(" ", cleaned)
    cleaned = _BIOMARKER_NAME_RE.sub(" ", cleaned)
    cleaned = _ALNUM_CODE_PATTERN.sub(" ", cleaned)
    raw_nums = _NUM_PATTERN.findall(cleaned)
    return [n.replace(",", "") for n in raw_nums]


_SCHEDULE_LABEL_NUM_RE = re.compile(
    r"\b(?:days?|cycles?|weeks?|visits?)\s+(\d+(?:\.\d+)?)(?:\s*(?:,|and|or|&|-|–|to)\s*(\d+(?:\.\d+)?))*",
    re.IGNORECASE,
)
_ZH_SCHEDULE_LABEL = r"第\s*\d+(?:\s*[、至~-]\s*\d+)*\s*(?:天|日|周|个?周期|次访视)"
_ZH_SCHEDULE_LABEL_RE = re.compile(_ZH_SCHEDULE_LABEL)
_ZH_NEGATED_SCHEDULE_RE = re.compile(
    rf"(?:并未|未|不|并非|不是|无需|不得)(?:在|于)?\s*(?P<before>{_ZH_SCHEDULE_LABEL})|"
    rf"(?P<after>{_ZH_SCHEDULE_LABEL})\s*(?:并未|未|不再|不|无需|不得)(?:接受|给予|使用|用药|给药|输注)"
)


def _repeat_merge_numbers(src: str) -> set[str]:
    """Numbers that occur in the source ONLY as day/cycle/week/visit labels ('Day 1', 'Cycle 2'): repeats of
    such a label may legitimately be merged by the translation. A number that also appears elsewhere
    (a count, a percentage) is not exempt."""
    label_nums: Counter[str] = Counter()
    label_spans: list[tuple[int, int]] = []
    for m in _SCHEDULE_LABEL_NUM_RE.finditer(src):
        label_spans.append(m.span())
        for n in re.findall(r"\d+(?:\.\d+)?", m.group(0)):
            label_nums[_norm_num(n)] += 1
    if not label_nums:
        return set()
    masked = src
    for s_, e_ in sorted(label_spans, reverse=True):
        masked = masked[:s_] + " " * (e_ - s_) + masked[e_:]
    other = {_norm_num(n) for n in extract_numbers(masked, is_zh=False)}
    return {n for n in label_nums if n not in other}


def _audit_numbers(pair: AlignedPair) -> tuple[int, list[Finding]]:
    src_nums = Counter(extract_numbers(pair.src_text, is_zh=False))
    tgt_nums = Counter(extract_numbers(pair.tgt_text, is_zh=True))
    findings: list[Finding] = []
    claims = sum(src_nums.values())

    merge_ok = _repeat_merge_numbers(pair.src_text)
    target_labels = {_norm_num(n) for pattern in (_ZH_SCHEDULE_LABEL_RE, _SCHEDULE_LABEL_NUM_RE)
                     for label in pattern.finditer(pair.tgt_text) for n in re.findall(r"\d+", label.group())}
    for num, count in src_nums.items():
        if tgt_nums.get(num, 0) < count:
            if tgt_nums.get(num, 0) >= 1 and _norm_num(num) in merge_ok & target_labels:
                # The value is still present; the translation merged repeated identical schedule labels
                # ("Day 1 ... or ... Day 1" -> one "第1天"). Informational only, not a lost value.
                findings.append(
                    Finding(
                        seg_id=pair.seg_id,
                        rule="NUMERIC_REPEAT_MERGED",
                        severity=SEVERITY_WARN,
                        message=(
                            f"Source repeats schedule number '{num}' {count}x (day/cycle/week label); the translation "
                            f"states it {tgt_nums.get(num, 0)}x (merged repeats; value preserved)."
                        ),
                        evidence=f"src={num} | tgt_nums={dict(tgt_nums)}",
                    )
                )
                continue
            findings.append(
                Finding(
                    seg_id=pair.seg_id,
                    rule="NUMERIC_CONSERVATION",
                    severity=SEVERITY_HARD_FAIL,
                    message=f"Source number '{num}' (expected {count}x) missing or mutated in translation (found {tgt_nums.get(num, 0)}x).",
                    evidence=f"src={num} | tgt_nums={dict(tgt_nums)}",
                )
            )

    # Numbers that appear in the translation but have no source (remediation R03: "300 例" invented).
    # A mutated number already fails conservation; only report additions that are not explained by it.
    added = sorted(_unexplained_target_numbers(pair.src_text, pair.tgt_text), key=lambda x: (len(x), x))
    if added and not any(f.severity == SEVERITY_HARD_FAIL for f in findings):
        claims += 1
        high = [n for n in added if _is_high_risk_added(n, pair.tgt_text)]
        if high:
            # Invented sample sizes, doses, percentages or durations change clinical facts: the segment must
            # be reviewed by a person before release (remediation R09). Severity stays WARN.
            findings.append(
                Finding(
                    seg_id=pair.seg_id,
                    rule="NUMERIC_ADDED",
                    severity=SEVERITY_WARN,
                    message=f"Translation adds clinical number(s) {', '.join(high)} (sample size / dose / percentage / duration) with no source counterpart; held for human review.",
                    evidence=f"added={added} | high_risk={high}",
                    requires_review=True,
                )
            )
        else:
            findings.append(
                Finding(
                    seg_id=pair.seg_id,
                    rule="NUMERIC_ADDED_MINOR",
                    severity=SEVERITY_WARN,
                    message=f"Translation contains number(s) {', '.join(added)} with no counterpart in the source paragraph (no clinical unit attached).",
                    evidence=f"added={added}",
                )
            )
    # Repeated positive schedule labels may share a date, but cannot become a negative instruction.
    if merge_ok and not re.search(r"\b(?:no|not|never|without)\b", pair.src_text, re.I):
        for match in _ZH_NEGATED_SCHEDULE_RE.finditer(pair.tgt_text):
            label = match.group("before") or match.group("after")
            if any(_norm_num(n) in merge_ok for n in re.findall(r"\d+", label)):
                findings.append(Finding(pair.seg_id, "DOSING_SCHEDULE_POLARITY", SEVERITY_HARD_FAIL,
                                        "A stated dosing schedule is negated in the translation.", match.group()))
    return claims, findings


# ---------------------------------------------------------------- source-side number normalisation
_UNITS_W = {w: i for i, w in enumerate("zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen "
                                       "fifteen sixteen seventeen eighteen nineteen".split())}
_TENS_W = {w: 10 * i for i, w in enumerate("_ _ twenty thirty forty fifty sixty seventy eighty ninety".split()) if w != "_"}
_NUMWORD = "|".join(sorted(list(_UNITS_W) + list(_TENS_W) + ["hundred", "thousand"], key=len, reverse=True))
_NUMWORD_RUN_RE = re.compile(rf"\b(?:{_NUMWORD})(?:(?:\s+and\s+|[\s-]+)(?:{_NUMWORD}))*\b(?!-sided)", re.IGNORECASE)
_ROMAN = {"I": "1", "II": "2", "III": "3", "IV": "4", "V": "5"}
_EN_ROMAN_RE = re.compile(r"\b(?:phase|grade|stage|class|type|cycle)\s+(IV|V|I{1,3})(?=[\s,./;:)\-]|$)", re.IGNORECASE)
_MONTHS = ["january", "february", "march", "april", "may", "june", "july", "august", "september", "october", "november", "december"]
_ZH_DATE_RE = re.compile(r"(\d{4})\s*年\s*(\d{1,2})\s*月(?:\s*(\d{1,2})\s*日)?")
# Chinese renderings of dosing schedules / ordinals that legitimately introduce small integers
_ZH_SCHEDULE_RE = re.compile(r"每(?:日|天|周|月)?\s*[1-4]\s*(?:次|周|天|日|个月)|每日[1-4]次|第\s*[1-4]\s*(?:天|日|周)")
_SRC_SCHEDULE_RE = re.compile(r"\b(?:Q[1-4]W|QD|BID|TID|QID|QW|Q\d+D|once|twice|three times|every|daily|weekly)\b", re.IGNORECASE)


def spelled_out_numbers(text: str) -> set[str]:
    """English spelled-out numbers ('One hundred and seven', 'Fifty-eight', 'eight [3%]') as digit strings."""
    out = set()
    for m in _NUMWORD_RUN_RE.finditer(text):
        total, cur, ok = 0, 0, True
        for w in re.split(r"[\s-]+", m.group(0).lower()):
            if w in ("and", ""):
                continue
            if w in _UNITS_W:
                cur += _UNITS_W[w]
            elif w in _TENS_W:
                cur += _TENS_W[w]
            elif w == "hundred":
                cur = (cur or 1) * 100
            elif w == "thousand":
                total, cur = total + (cur or 1) * 1000, 0
            else:
                ok = False
        if ok:
            out.add(str(total + cur))
    return out


def _norm_num(n: str) -> str:
    whole, _, frac = n.replace(",", "").partition(".")
    whole = whole.lstrip("0") or "0"
    frac = frac.rstrip("0")
    return f"{whole}.{frac}" if frac else whole


_HIGH_RISK_AFTER = re.compile(r"^\s*(?:%|例|名|位|人|患者|受试者|mg|毫克|µg|μg|mcg|微克|g\b|克|mL|ml|毫升|IU|国际单位|单位|个月|月|周|天|日|年|次)", re.I)
_HIGH_RISK_BEFORE = re.compile(r"(?:[nN]\s*=\s*|剂量(?:为)?\s*|共(?:有|纳入|入组)?\s*|纳入\s*|入组\s*)$")


def _is_high_risk_added(num: str, tgt: str) -> bool:
    """An added number is high-risk if it carries a clinical unit (count, dose, %, duration) or is
    introduced as a sample size / dose ('n=', '共纳入', '剂量为')."""
    for m in re.finditer(rf"(?<![\d.]){re.escape(num)}(?![\d])", tgt):
        if _HIGH_RISK_AFTER.match(tgt[m.end():m.end() + 6]) or _HIGH_RISK_BEFORE.search(tgt[max(0, m.start() - 6):m.start()]):
            return True
    return False


def _unexplained_target_numbers(src: str, tgt: str) -> set[str]:
    src_nums = {_norm_num(n) for n in extract_numbers(src, is_zh=False)}
    src_nums |= spelled_out_numbers(src)
    src_nums |= {_ROMAN[m.group(1).upper()] for m in _EN_ROMAN_RE.finditer(src)}
    for m in re.finditer(r"\bphase\s+(IV|V|I{1,3})[ab]?\s*/\s*(IV|V|I{1,3})[ab]?\b", src, re.IGNORECASE):
        src_nums |= {_ROMAN[m.group(1).upper()], _ROMAN[m.group(2).upper()]}
    low = src.lower()
    # Chinese dates: the month number is legitimate when the source names that month.
    def _date_ok(m: re.Match[str]) -> str:
        mo = int(m.group(2))
        if 1 <= mo <= 12 and re.search(rf"\b{_MONTHS[mo - 1][:3]}", low):
            return f" {m.group(1)} " + (f" {m.group(3)} " if m.group(3) else "")
        return m.group(0)
    t = _ZH_DATE_RE.sub(_date_ok, tgt)
    if _SRC_SCHEDULE_RE.search(src):
        t = _ZH_SCHEDULE_RE.sub(" ", t)
    tgt_nums = {_norm_num(n) for n in extract_numbers(t, is_zh=True)}
    return {n for n in tgt_nums - src_nums if n not in ("0",)}


# ---------------------------------------------------------------- number <-> arm / drug binding (R03)
_GENERIC_ARMS: tuple[tuple[str, tuple[str, ...], tuple[str, ...]], ...] = (
    ("ARM_EXPERIMENTAL", ("treatment group", "treatment arm", "experimental group", "experimental arm", "intervention group",
                          "investigational arm", "study drug group"), ("治疗组", "试验组", "实验组", "干预组")),
    ("ARM_CONTROL", ("control group", "control arm", "comparator arm", "comparator group", "standard-of-care arm"), ("对照组", "对照臂")),
    ("PLACEBO", ("placebo",), ("安慰剂",)),
)
# Letter / number labelled arms ("Drug A", "group B", "cohort 2"; "药物A", "A组", "B药", "队列2")
_EN_LABEL = re.compile(r"\b(?:drug|agent|arm|group|cohort|regimen|treatment|dose level)\s+([A-H]|[1-9])\b", re.I)
_EN_LABEL_PAIR = re.compile(r"\b(?:drugs|agents|arms|groups|cohorts|regimens)\s+([A-H1-9])\s*(?:,|and|&|or)\s*([A-H1-9])\b", re.I)
_ZH_LABEL = re.compile(r"(?:药物|药品|试验药|方案|队列|剂量组)\s*([A-H]|[1-9])(?![A-Za-z0-9])|(?<![A-Za-z0-9])([A-H])\s*(?:组|药|臂|方案)")
# Drug-like names not in the glossary (INN stems); only linkable when kept in Latin script in the translation
# Shared-noun arm pairs: "the treatment and control groups", "placebo and active arms"
_EN_GENERIC_PAIR = re.compile(r"\b(treatment|experimental|intervention|investigational)\s+(?:and|or)\s+(control|placebo|comparator)\s+(?:groups|arms)\b", re.I)
_EN_INN_LIKE = re.compile(r"\b[A-Za-z][a-z]{3,}(?:mab|nib|lib|parib|ciclib|tide|stat|vir|sertib|zomib|limus|platin|taxel|rubicin|glutide|gliflozin|cept|leucel)\b")
_SCHED_SRC = ((re.compile(r"\bQ2W\b|every 2 weeks|every two weeks", re.I), "Q2W"), (re.compile(r"\bQ3W\b|every 3 weeks|every three weeks", re.I), "Q3W"),
              (re.compile(r"\bQ4W\b|every 4 weeks|every four weeks", re.I), "Q4W"), (re.compile(r"\bBID\b|twice daily|twice a day", re.I), "BID"),
              (re.compile(r"\bQD\b|once daily|once a day", re.I), "QD"), (re.compile(r"\bQW\b|once weekly|every week", re.I), "QW"))
_SCHED_TGT = ((re.compile(r"Q2W|每2周|每两周|每 2 周"), "Q2W"), (re.compile(r"Q3W|每3周|每三周|每 3 周"), "Q3W"), (re.compile(r"Q4W|每4周|每四周|每 4 周"), "Q4W"),
              (re.compile(r"BID|每日两次|每日2次|一天两次|每天两次"), "BID"), (re.compile(r"QD|每日一次|每日1次|一天一次|每天一次"), "QD"),
              (re.compile(r"QW|每周一次|每周1次"), "QW"))
_UNIT_SRC = ((re.compile(r"mg/kg", re.I), "U:mg/kg"), (re.compile(r"mg/m(?:2|²)", re.I), "U:mg/m2"), (re.compile(r"(?:µg|μg|mcg)(?!/)", re.I), "U:ug"),
             (re.compile(r"\bIU\b"), "U:IU"))
_UNIT_TGT = ((re.compile(r"mg/kg|毫克/千克|毫克每千克", re.I), "U:mg/kg"), (re.compile(r"mg/m(?:2|²)|毫克/平方米", re.I), "U:mg/m2"),
             (re.compile(r"(?:µg|μg|mcg)(?!/)|微克", re.I), "U:ug"), (re.compile(r"\bIU\b|国际单位"), "U:IU"))
_NUM_TOKEN_RE = re.compile(r"(?<![A-Za-z0-9.])\d+(?:[.·]\d+)?")


def _entity_lexicon(glossary_terms: list[GlossaryTerm]) -> list[tuple[str, list[re.Pattern[str]], list[str]]]:
    lex = []
    for t in glossary_terms:
        if "drug_inn" in t.domain:
            lex.append((t.id, list(t._patterns), [t.zh_preferred]))
    for eid, en_forms, zh_forms in _GENERIC_ARMS:
        lex.append((eid, [re.compile(rf"\b{re.escape(f)}\b", re.I) for f in en_forms], list(zh_forms)))
    return lex


def _find_entities(text: str, lex, zh: bool) -> list[tuple[str, int, int]]:
    """Arm / drug mentions as (id, start, end). Adjacent mentions joined by '-', '+', '/', 'plus', 'and',
    '联合', '加' form one composite arm (camrelizumab-rivoceranib = one arm)."""
    hits = []
    for eid, en_pats, zh_forms in lex:
        for p in en_pats:
            hits += [(m.start(), m.end(), eid) for m in p.finditer(text)]
        if zh:
            for z in zh_forms:
                hits += [(m.start(), m.end(), eid) for m in re.finditer(re.escape(z), text)]
    known_spans = [(s, e) for s, e, _ in hits]
    for m in _EN_INN_LIKE.finditer(text):
        if not any(s <= m.start() < e for s, e in known_spans):
            hits.append((m.start(), m.end(), "INN:" + m.group(0).lower()))
    if zh:
        for m in _ZH_LABEL.finditer(text):
            hits.append((m.start(), m.end(), "LBL:" + (m.group(1) or m.group(2)).upper()))
    else:
        for m in _EN_GENERIC_PAIR.finditer(text):
            hits.append((m.start(1), m.end(1), "ARM_EXPERIMENTAL"))
            hits.append((m.start(2), m.end(2), "PLACEBO" if m.group(2).lower() == "placebo" else "ARM_CONTROL"))
        for m in _EN_LABEL_PAIR.finditer(text):
            hits.append((m.start(1), m.end(1), "LBL:" + m.group(1).upper()))
            hits.append((m.start(2), m.end(2), "LBL:" + m.group(2).upper()))
        for m in _EN_LABEL.finditer(text):
            if not any(s <= m.start(1) < e for s, e, _ in hits):
                hits.append((m.start(), m.end(), "LBL:" + m.group(1).upper()))
    hits.sort()
    dedup = []
    for s, e, eid in hits:  # drop mentions nested inside a longer one
        if dedup and s < dedup[-1][1]:
            if e - s > dedup[-1][1] - dedup[-1][0]:
                dedup[-1] = (s, e, eid)
            continue
        dedup.append((s, e, eid))
    merged: list[list] = []
    for s, e, eid in dedup:
        if merged and re.fullmatch(r"\s*(?:[-+/–]|plus|联合|加|＋)\s*", text[merged[-1][1]:s], re.I):
            merged[-1][1] = e
            merged[-1][2] = "+".join(sorted(set(merged[-1][2].split("+")) | {eid}))
        else:
            merged.append([s, e, eid])
    return [(eid, s, e) for s, e, eid in merged]


_V = r"(\d+(?:[.·]\d+)?)"
# arm followed by its value after a short insertion without digits / other arms / sentence breaks:
# "camrelizumab 200 mg", "Drug A, given intravenously, at 10 mg/kg", "Arm (N=272): 22.1"
_EN_BIND_AFTER = re.compile(rf"^(?:\s*\(N\s*=\s*\d+\))?[^\d;.。]{{0,60}}?{_V}", re.I)
# an insertion may not cross a conjunction or comparison ("treatment group and 20%", "versus sorafenib (22.1")
_EN_INSERT_BLOCK = re.compile(r"\b(?:and|or|vs|versus|compared|than|while|whereas|but|respectively)\b|\(", re.I)
_EN_SECOND_OF_COMPARISON = re.compile(r"\b(?:versus|vs\.?|compared\s+with|compared\s+to|than|over)\s+(?:the\s+)?$", re.I)
_EN_AFTER = re.compile(rf"{_V}\s*(?:%|months?|mo|weeks?|days?|patients?|participants?)?[^\d;.]{{0,30}}?\b(?:in|with|for|among|on)\s+(?:the\s+)?$", re.I)
_ZH_BIND = re.compile(rf"^\s*(?:组|臂|治疗组|单药组|联合组)?\s*(?:中|的|患者)?[一-鿿A-Za-z（）()、，,\s]{{0,12}}?(?:为|是|达|：|:|中|以)?\s*{_V}")
_RESPECTIVELY = re.compile(r"\brespectively\b|分别", re.I)
_COUNT_PCT = re.compile(r"(\d+(?:[.·]\d+)?)\s*(?:例|名|patients?|participants?)?\s*[\[（(]\s*(\d+(?:[.·]\d+)?)\s*%\s*[\]）)]")
_LIST_SEP = r"\s*(?:%|个月|months?|mo|周|weeks?|例)?\s*(?:,|，|、|and|和|与|及|vs\.?|versus|对比|对)\s*"


def _sentences(text: str) -> list[tuple[int, int]]:
    return [(m.start(), m.end()) for m in re.finditer(r"[^;。；]+?(?:(?<=[a-z%)\]])\.(?=\s|$)|$|(?=[;。；]))", text)] or [(0, len(text))]


def _bindings(text: str, ents: list[tuple[str, int, int]], zh: bool) -> tuple[dict[str, str], set[str]]:
    """(value -> arm for unambiguous local structures, values that sit in a dosing/arm structure but
    could not be bound to exactly one arm). Values occurring for several arms are ambiguous."""
    pairs: list[tuple[str, str]] = []
    norm = (lambda s: _norm_num(s.replace("·", ".")))
    starts = sorted(s for _, s, _ in ents)
    sents = _sentences(text)

    def sent_of(pos: int) -> tuple[int, int]:
        return next(((a, b) for a, b in sents if a <= pos < b), (0, len(text)))

    def respectively_at(pos: int) -> bool:
        a, b = sent_of(pos)
        return _RESPECTIVELY.search(text[a:b]) is not None

    for eid, s, e in ents:
        if respectively_at(s):
            continue  # handled by _respectively_check (order-based pairing)
        after = text[e:e + 70]
        m = (_ZH_BIND if zh else _EN_BIND_AFTER).match(after)
        ok = m is not None and not any(e < st < e + m.start(1) for st in starts)  # never bind across another arm
        if ok and not zh:
            filler = after[:m.start(1)]
            # a value right after an arm is that arm's own value only if nothing joins it to another clause,
            # and the arm is not the second term of a comparison ("A versus B (x vs y)")
            ok = (not _EN_INSERT_BLOCK.search(filler.replace("(N=", "").replace("(N =", ""))
                  or re.fullmatch(r"\s*\(N\s*=\s*\d+\)\s*[:：]?\s*", filler) is not None) \
                and not _EN_SECOND_OF_COMPARISON.search(text[max(0, s - 30):s])
        if ok:
            pairs.append((norm(m.group(1)), eid))
        if not zh:
            m2 = _EN_AFTER.search(text[max(0, s - 60):s])
            if m2:
                pairs.append((norm(m2.group(1)), eid))
    # schedules and dose units attach to the nearest preceding arm within 70 characters
    for table in ((_SCHED_TGT + _UNIT_TGT) if zh else (_SCHED_SRC + _UNIT_SRC)):
        rx, label = table
        for m in rx.finditer(text):
            if respectively_at(m.start()):
                continue
            prev = [(m.start() - e, eid) for eid, s, e in ents if e <= m.start() and m.start() - e <= 70]
            if prev:
                pairs.append((label, min(prev)[1]))
    arms: dict[str, set[str]] = {}
    for v, eid in pairs:
        arms.setdefault(v, set()).add(eid)
    # "66 (24%)" / "66例（24%）" / "102 [38%]": a count and its percentage belong to the same arm
    for m in _COUNT_PCT.finditer(text):
        a_, b_ = norm(m.group(1)), norm(m.group(2))
        for x, y in ((a_, b_), (b_, a_)):
            if x in arms and len(arms[x]) == 1 and y not in arms:
                arms[y] = set(arms[x])
    bound = {v: next(iter(a)) for v, a in arms.items() if len(a) == 1}
    ambiguous = {v for v, a in arms.items() if len(a) > 1}
    return bound, ambiguous


def _respectively_pairs(text: str, ents: list[tuple[str, int, int]], zh: bool) -> list[tuple[tuple[str, ...], tuple[str, ...]] | None]:
    """For each sentence containing respectively/分别 with >= 2 arms: (arms in order, values in order),
    or None when the value list cannot be read with the same length as the arm list."""
    out = []
    norm = (lambda s: _norm_num(s.replace("·", ".")))
    for a, b in _sentences(text):
        seg = text[a:b]
        if not _RESPECTIVELY.search(seg):
            continue
        order = []
        for eid, s, e in sorted(ents, key=lambda x: x[1]):
            if a <= s < b and eid not in order:
                order.append(eid)
        if len(order) < 2:
            continue
        k = len(order)
        rx = re.compile(_V + "".join(_LIST_SEP + _V for _ in range(k - 1)), re.I)
        m = rx.search(seg)
        out.append((tuple(order), tuple(norm(m.group(i + 1)) for i in range(k))) if m else None)
    return out


def _audit_arm_binding(pair: AlignedPair, glossary_terms: list[GlossaryTerm]) -> tuple[int, list[Finding]]:
    """Numbers, dose units and schedules moved between arms or drugs (remediation R03, round 2).

    1. Local bindings (arm + dose after a short insertion, 'x% in the A group', 'A (N=..): x', 'A组为x',
       units / schedules after an arm). A reciprocal crossing (x: A->B and y: B->A) is a HARD_FAIL.
    2. 'respectively / 分别' sentences are paired by position (arm i <-> value i). A different value order
       for the same arms is a HARD_FAIL; a list that cannot be read on one side needs human review.
    3. If the source binds a value to an arm but the translation cannot bind it (unknown or untranslated
       arm names, word-order changes, ambiguity), the paragraph is marked for human review instead of
       passing silently (WARN, requires_review=True)."""
    lex = _entity_lexicon(glossary_terms)
    src_ents = _find_entities(pair.src_text, lex, zh=False)
    if len({e[0] for e in src_ents}) < 2:
        return 0, []
    tgt_ents = _find_entities(pair.tgt_text, lex, zh=True)
    findings: list[Finding] = []
    shared = {e[0] for e in src_ents} & {e[0] for e in tgt_ents}

    # 2. respectively / 分别
    rs = [x for x in _respectively_pairs(pair.src_text, [e for e in src_ents if e[0] in shared] or src_ents, zh=False)]
    rt = [x for x in _respectively_pairs(pair.tgt_text, [e for e in tgt_ents if e[0] in shared], zh=True)]
    for sp in rs:
        if sp is None:
            # a 'respectively' sentence with >= 2 arms whose value list cannot be read (e.g. CIs between values):
            # local proximity binding is unsafe there, so the pairing must be checked by a person
            findings.append(Finding(pair.seg_id, "RESPECTIVELY_UNVERIFIED", SEVERITY_WARN,
                                    "Source pairs values with arms by 'respectively', but the value list could not be read "
                                    "automatically; human review required.", "src_list=unreadable", requires_review=True))
            continue
        s_map = dict(zip(*sp))
        match = [tp for tp in rt if tp is not None and set(tp[0]) == set(sp[0])]
        if not match:
            findings.append(Finding(pair.seg_id, "RESPECTIVELY_UNVERIFIED", SEVERITY_WARN,
                                    f"'respectively' pairing {dict(zip(*sp))} could not be read in the translation; human review required.",
                                    f"src_order={sp[0]} src_values={sp[1]}", requires_review=True))
            continue
        t_map = dict(zip(*match[0]))
        if sorted(s_map.values()) == sorted(t_map.values()) and s_map != t_map:
            findings.append(Finding(pair.seg_id, "ARM_VALUE_SWAP", SEVERITY_HARD_FAIL,
                                    f"'respectively' values are paired with different arms in translation: source {s_map}, translation {t_map}.",
                                    f"src={s_map} | tgt={t_map}"))

    # 1. local bindings + 3. unverified links
    bs, amb_s = _bindings(pair.src_text, src_ents, zh=False)
    bt, amb_t = _bindings(pair.tgt_text, [e for e in tgt_ents if e[0] in shared] if shared else tgt_ents, zh=True)
    bs_shared = {v: a for v, a in bs.items() if a in shared}
    moved = [(v, bs_shared[v], bt[v]) for v in bs_shared if v in bt and bs_shared[v] != bt[v]]
    swaps = [(x, y) for x in moved for y in moved if x[1] == y[2] and x[2] == y[1] and x[0] != y[0]]
    if swaps:
        pairs_ = sorted({tuple(sorted((x[0], y[0]))) for x, y in swaps})
        findings.append(Finding(pair.seg_id, "ARM_VALUE_SWAP", SEVERITY_HARD_FAIL,
                                f"Values appear to be swapped between arms/drugs in translation: {pairs_[:4]}.",
                                "moved=" + "; ".join(f"{v}:{a}->{b}" for v, a, b in moved[:8])))
    elif not any(f.rule == "ARM_VALUE_SWAP" for f in findings):
        arms_with_values = {a for a in bs.values()}
        tgt_tokens = set(extract_numbers(pair.tgt_text, is_zh=True)) | {lab for rx, lab in (_SCHED_TGT + _UNIT_TGT) if rx.search(pair.tgt_text)}
        tgt_tokens = {_norm_num(t) if t[:1].isdigit() else t for t in tgt_tokens}
        unlinked = sorted(v for v, a in bs.items() if v in tgt_tokens and v not in bt)
        if len(arms_with_values) >= 2 and unlinked:
            findings.append(Finding(pair.seg_id, "ARM_BINDING_UNVERIFIED", SEVERITY_WARN,
                                    f"Source links {len(unlinked)} value(s) to specific arms/drugs ({unlinked[:6]}), but the translation's links "
                                    "could not be established; human review required.",
                                    "src_links=" + "; ".join(f"{v}:{bs[v]}" for v in unlinked[:8]), requires_review=True))
    return 1, findings


def _audit_units(pair: AlignedPair) -> tuple[int, list[Finding]]:
    findings: list[Finding] = []
    claims = 0
    for unit_name, src_pat, tgt_pat in HIGH_RISK_UNITS:
        if src_pat.search(pair.src_text):
            claims += 1
            if not tgt_pat.search(pair.tgt_text):
                findings.append(
                    Finding(
                        seg_id=pair.seg_id,
                        rule="DOSING_UNIT_CONSERVATION",
                        severity=SEVERITY_HARD_FAIL,
                        message=f"High-risk dosing unit/schedule '{unit_name}' in source was dropped or altered in translation.",
                        evidence=f"expected_unit={unit_name}",
                    )
                )
    return claims, findings


# v0.5.2: gate-side companion supplement, kept out of the glossary file so glossary/core_v0.4.yaml stays the exact
# output of scripts/build_glossary_v04.py (its fingerprint is pinned). A bare 'investigator(s)' in the source
# (e.g. 'assessed by the investigators and by BIRC') legitimately puts 研究者评估 next to the BIRC rendering.
_GATE_EXTRA_COMPANIONS = {"END-038": re.compile(r"(?<![A-Za-z0-9])investigators?(?![A-Za-z0-9])", re.IGNORECASE)}


def _has_companion(term: GlossaryTerm, src: str) -> bool:
    if term.has_companion_in_source(src):
        return True
    extra = _GATE_EXTRA_COMPANIONS.get(term.id)
    return bool(extra and extra.search(src))


def _outside_correct(bad_zh: str, tgt: str, correct: tuple[str, ...]) -> bool:
    """Does the forbidden rendering stand anywhere on its own?  One that begins inside the correct rendering and shares two or more
    characters with it is part of a longer correct phrase: 新辅助 + 治疗 is not 辅助治疗 (found on 2026-12-25: every correct
    新辅助治疗 was HARD_FAIL)."""
    # 非新辅助治疗 is another thing; 无新辅助治疗 and 未行新辅助治疗 are correct for "no neoadjuvant therapy"
    right = [m.span() for ok in correct if ok for m in re.finditer(f"(?<!非){re.escape(ok)}", tgt)]
    for m in re.finditer(f"(?={re.escape(bad_zh)})", tgt):
        start, end = m.start(), m.start() + len(bad_zh)
        if not any(a < start and start + 2 <= b < end for a, b in right):
            return True
    return False


def _audit_glossary(pair: AlignedPair, glossary_terms: list[GlossaryTerm],
                    doc_text: str | None = None) -> tuple[int, list[Finding], list[GlossaryTerm]]:
    # Enforce ONLY Tier A_GATE terms in the deterministic gate; Tier B_PROMPT_ONLY guides translation without alerting.
    matched = match_terms_in_text(pair.src_text, glossary_terms, gate_only=True)
    # v0.5.4: 'TTR' of a transthyretin paper is not this term, and some documents leave the meaning open. Then a missing preferred
    # rendering is no finding; the check for forbidden renderings runs for every matched term, as in v0.5.3.
    not_this = {t.id for t in matched if t.abbrev_senses and term_sense(t, pair.src_text, doc_text) != SENSE_OWN}
    findings: list[Finding] = []
    claims = len(matched)
    prompt_only_forms: list[str] | None = None  # computed lazily, once per pair

    for term in matched:
        if term.zh_forbidden and not _has_companion(term, pair.src_text):
            if prompt_only_forms is None:
                # v0.5: B_PROMPT_ONLY terms no longer lend companions (which switched the whole check off).
                # Only the exact renderings of a B_PROMPT_ONLY term that is itself present in the source are
                # masked, so its correct rendering (持续完全缓解) is not read as the forbidden 完全缓解, while a
                # standalone forbidden rendering elsewhere in the translation is still caught.
                prompt_only_forms = sorted({z for u in glossary_terms if not u.is_gate_enforced
                                            and u.matches_source(pair.src_text)
                                            for z in (u.zh_preferred,) + u.zh_accepted if z}, key=len, reverse=True)
            for bad_zh in term.zh_forbidden:
                # Guard against substring self-collision (preferred / accepted renderings that contain the forbidden string)
                probe_tgt = pair.tgt_text
                for ok in (term.zh_preferred,) + term.zh_accepted:
                    if ok and bad_zh in ok:
                        probe_tgt = probe_tgt.replace(ok, "")
                for ok in prompt_only_forms:
                    if bad_zh in ok:
                        probe_tgt = probe_tgt.replace(ok, "")
                if _outside_correct(bad_zh, probe_tgt, (term.zh_preferred,) + term.zh_accepted):
                    findings.append(
                        Finding(
                            seg_id=pair.seg_id,
                            rule="GLOSSARY_FORBIDDEN_MAPPING",
                            severity=SEVERITY_HARD_FAIL,
                            message=(
                                f"Term '{term.en}' appears to be mistranslated as forbidden '{bad_zh}' "
                                f"(expected '{term.zh_preferred}')."
                            ),
                            evidence=f"term_id={term.id} | en={term.en} | forbidden={bad_zh}",
                        )
                    )
        if term.id in not_this:
            continue
        if not term.rendered_in(pair.tgt_text):
            findings.append(
                Finding(
                    seg_id=pair.seg_id,
                    rule="GLOSSARY_PREFERRED_MISSING",
                    severity=SEVERITY_WARN,
                    message=(
                        f"Preferred translation '{term.zh_preferred}' (or an accepted form / source acronym) "
                        f"not found for source term '{term.en}'."
                    ),
                    evidence=f"term_id={term.id} | source={term.source}",
                )
            )
        elif term.id == "END-015" and not term.has_companion_in_source(pair.src_text):
            # R-12 ruling: BICR/BIRC mix-up emits WARN only (never HARD_FAIL), even if acronym is kept.
            if any(x in pair.tgt_text for x in ("盲态独立审查委员会", "盲态独立审评委员会", "盲态独立评审委员会")) and not any(
                x in pair.tgt_text for x in (term.zh_preferred,) + term.zh_accepted
            ):
                findings.append(
                    Finding(
                        seg_id=pair.seg_id,
                        rule="GLOSSARY_PREFERRED_MISSING",
                        severity=SEVERITY_WARN,
                        message="BICR rendered using BIRC wording (盲态独立审查/审评委员会); warn only per R-12 ruling.",
                        evidence=f"term_id={term.id} | r12_soft_warn=BICR_vs_BIRC",
                    )
                )
        elif term.id == "END-038" and not _has_companion(term, pair.src_text):
            if any(x in pair.tgt_text for x in ("盲态独立中心审查", "盲态独立中心审评")) and not any(
                x in pair.tgt_text for x in (term.zh_preferred,) + term.zh_accepted
            ):
                findings.append(
                    Finding(
                        seg_id=pair.seg_id,
                        rule="GLOSSARY_PREFERRED_MISSING",
                        severity=SEVERITY_WARN,
                        message="BIRC rendered using BICR wording (盲态独立中心审查/审评); warn only per R-12 ruling.",
                        evidence=f"term_id={term.id} | r12_soft_warn=BIRC_vs_BICR",
                    )
                )
    return claims, findings, [t for t in matched if t.id not in not_this]


def _renderings(term: GlossaryTerm) -> list[str]:
    """Chinese renderings of the glossary meaning, without a bracketed abbreviation: 程序性死亡受体-1（PD-1） -> 程序性死亡受体-1."""
    forms = (re.sub(r"[（(].*?[）)]", "", z).strip() for z in (term.zh_preferred,) + term.zh_accepted)
    return sorted({z for z in forms if len(re.findall(r"[\u4e00-\u9fff]", z)) >= 3}, key=len, reverse=True)


def _audit_abbrev_sense(pair: AlignedPair, glossary_terms: list[GlossaryTerm], doc_text: str | None) -> tuple[int, list[Finding]]:
    """v0.5.4: the source uses an abbreviation in one meaning, the translation renders another one.

    (a) transthyretin (TTR) -> 至缓解时间, whether a definition, the wording or only telling words show the other meaning.
    (b) overall survival (OS) -> 左眼, when the glossary's own rendering is absent and nothing in the paragraph is about the other meaning.
    Always WARN, held for review: see point 10 of the module notes."""
    src, tgt = pair.src_text, pair.tgt_text
    present = [t for t in glossary_terms if t.matches_source(src) or t.abbrev_senses and term_readings(t, src, doc_text)]
    claims, findings = 0, []
    for term in (t for t in present if t.abbrev_senses):
        readings = term_readings(term, src, doc_text)
        senses = {r.sense for r in readings}
        told = [r for r in readings if r.sense == SENSE_OTHER or r.evidence == "document" and r.label]  # known, or at least hinted at
        if told and SENSE_OWN not in senses:
            claims += 1
            probe = tgt
            for u in present:  # 病理完全缓解 of pCR is not the 完全缓解 of CR
                if u.id != term.id and term_sense(u, src, doc_text) != SENSE_OTHER:
                    for z in _renderings(u):
                        probe = probe.replace(z, " ")
            bad = next((z for z in _renderings(term) if z in probe), None)
            if not bad or probe.count(bad) <= spelled_out_in(term, src):
                continue  # 'PD markers fell before disease progression': the rendering belongs to the words
            why = next((r for r in told if r.written), told[0])
        elif senses == {SENSE_OWN} and not any(z in tgt for z in _renderings(term)):
            why = next((r for r in readings if r.evidence in ("full name", "definition", "wording")), None)
            hit = next(((z, o) for e in term.abbrev_senses if e.ambiguous for o in e.others for z in o.zh if z in tgt
                        and not any(p.search(src) for p in o.names + o.words + o.at)), None)
            if not hit or not why:
                continue
            claims += 1
            bad = hit[0]
        else:
            continue
        findings.append(Finding(
            pair.seg_id, "ABBREV_SENSE_MISMATCH", SEVERITY_WARN,
            f"An abbreviation of '{term.en}' means '{why.label or term.en}' in this document, but the translation renders it as "
            f"'{bad}'. Held for human review.",
            f"term_id={term.id} | sense={why.label or term.en} | shown_by={why.evidence} | tgt_form={bad}", requires_review=True))
    return claims, findings


def _audit_drug_inn(pair: AlignedPair, glossary_terms: list[GlossaryTerm]) -> tuple[int, list[Finding]]:
    """Drug-name (INN) check. For every glossary INN (domain 'drug_inn') present in the source, the translation
    must contain the glossary's canonical Chinese name (or an accepted form) or keep the English / code name.
    Otherwise WARN + requires_review (not HARD_FAIL: glossary coverage is partial, and the glossary itself may
    lag official NMPA names). Only existing glossary entries are used."""
    inn_terms = [t for t in glossary_terms if "drug_inn" in t.domain and t.zh_preferred]
    spans = [(t, t.match_spans(pair.src_text)) for t in inn_terms]
    spans = [(t, sp) for t, sp in spans if sp]
    if not spans:
        return 0, []
    all_spans = [(t.id, s_, e_) for t, sp in spans for s_, e_ in sp]
    findings: list[Finding] = []
    claims = 0
    tgt_low = pair.tgt_text.lower()
    for t, sp in spans:
        # a name wholly inside a longer matched name ('trastuzumab' in 'trastuzumab deruxtecan') is not checked on its own
        if all(any(o != t.id and os_ <= s_ and e_ <= oe and (oe - os_) > (e_ - s_) for o, os_, oe in all_spans) for s_, e_ in sp):
            continue
        claims += 1
        forms = [f for f in (t.zh_preferred,) + t.zh_accepted if f]
        latin = [f.lower() for f in (t.en,) + t.en_aliases if f]
        if any(f in pair.tgt_text for f in forms) or any(
            re.search(rf"(?<![a-z0-9]){re.escape(f)}(?![a-z0-9])", tgt_low) for f in latin
        ):
            continue
        findings.append(
            Finding(
                seg_id=pair.seg_id,
                rule="DRUG_INN_MISMATCH",
                severity=SEVERITY_WARN,
                message=(
                    f"Source drug name '{t.en}' appears in the source, but the translation contains neither the glossary "
                    f"Chinese name '{t.zh_preferred}' nor the original English name; possible drug-name mistranslation, held for human review."
                ),
                evidence=f"term_id={t.id} | en={t.en} | expected={t.zh_preferred} | source={t.source}",
                requires_review=True,
            )
        )
    return claims, findings


# R-09 (EXP01-AUTO-inn): class-level INN checks beyond the glossary.
# WHO INN stem -> Chinese approved-name suffixes (NMPA convention). Longest stems first.
_INN_STEM_ZH: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("gliflozin", ("格列净",)), ("glutide", ("鲁肽", "肽")), ("ciclib", ("西利",)), ("parib", ("帕利",)),
    ("sertib", ("替尼", "尼")), ("zomib", ("佐米",)), ("rubicin", ("柔比星", "比星")), ("leucel", ("仑赛", "赛")),
    ("limus", ("莫司",)), ("platin", ("铂",)), ("taxel", ("他赛",)), ("mab", ("单抗", "单克隆抗体")),
    ("nib", ("替尼", "尼")), ("lib", ("利布", "利")), ("tide", ("肽",)), ("stat", ("司他", "他汀", "司特")),
    ("vir", ("韦",)), ("cept", ("西普",)),
)
# Ordinary English / biochemistry words that happen to end in an INN stem.
_INN_STOPWORDS = frozenset({"intercept", "nucleotide", "nucleotides", "oligonucleotide", "polypeptide", "dinucleotide",
                            "thermostat", "rheostat", "polynucleotide"})
_ZH_DRUG_TOKEN = "[一-鿿]{1,8}?"


def _inn_stem(word: str) -> tuple[str, tuple[str, ...]] | None:
    w = word.lower()
    for stem, zh in _INN_STEM_ZH:
        if w.endswith(stem):
            return stem, zh
    return None


def _audit_drug_inn_unlisted(pair: AlignedPair, glossary_terms: list[GlossaryTerm]) -> tuple[int, list[Finding]]:
    """Two whole-class checks the glossary check cannot make (R-09):
    (a) a drug-like INN in the source that is not a glossary entry must survive in the translation, either in
        Latin script or as a Chinese name carrying the stem's approved suffix (-mab -> 单抗, -nib -> 替尼 ...);
        the number of distinct suffixed Chinese names must cover the number of such source drugs per stem
        (catches omission and replacement by a drug of another class);
    (b) the translation must not name a glossary drug whose English name / aliases are absent from the source
        (catches substitution by a different known drug).
    WARN + requires_review only; never HARD_FAIL (no authoritative Chinese name for unlisted drugs)."""
    src, tgt = pair.src_text, pair.tgt_text
    tgt_low = tgt.lower()
    inn_terms = [t for t in glossary_terms if "drug_inn" in t.domain and t.zh_preferred]
    known = [(t, t.match_spans(src)) for t in inn_terms]
    known_spans = [(s, e) for _, sp in known for s, e in sp]
    present = {t.id for t, sp in known if sp}
    claims = 0
    findings: list[Finding] = []

    # (a) unlisted INN-like names, grouped by stem
    by_stem: dict[str, list[str]] = {}
    for m in _EN_INN_LIKE.finditer(src):
        w = m.group(0).lower()
        if w in _INN_STOPWORDS or any(s <= m.start() < e for s, e in known_spans):
            continue
        st = _inn_stem(w)
        if st and w not in by_stem.setdefault(st[0], []):
            by_stem[st[0]].append(w)
    for stem, names in by_stem.items():
        zh_suffixes = dict(_INN_STEM_ZH)[stem]
        claims += len(names)
        missing = [w for w in names if not re.search(rf"(?<![a-z0-9]){re.escape(w)}(?![a-z0-9])", tgt_low)]
        if not missing:
            continue
        # distinct Chinese names carrying this stem's suffix, minus those used by glossary drugs of the same stem
        zh_names = set()
        for suf in zh_suffixes:
            zh_names |= {m.group(0) for m in re.finditer(_ZH_DRUG_TOKEN + re.escape(suf), tgt)}
        glossary_same_stem = {f for t, sp in known if sp and (_inn_stem(t.en or "") or ("",))[0] == stem
                              for f in (t.zh_preferred,) + t.zh_accepted if f}
        zh_names = {z for z in zh_names if not any(g in z or z in g for g in glossary_same_stem)}
        if len(zh_names) >= len(missing):
            continue
        for w in missing[len(zh_names):] if zh_names else missing:
            findings.append(
                Finding(
                    seg_id=pair.seg_id,
                    rule="DRUG_INN_MISMATCH",
                    severity=SEVERITY_WARN,
                    message=(
                        f"Source drug name '{w}' (INN stem -{stem}) is not in the glossary and the translation keeps neither "
                        f"the English name nor a Chinese name ending in {'/'.join(zh_suffixes)}; possible omission or "
                        "substitution of the drug name, held for human review."
                    ),
                    evidence=f"unlisted_inn={w} | stem=-{stem} | expected_suffix={'/'.join(zh_suffixes)} | class_check=R-09",
                    requires_review=True,
                )
            )

    # (b) glossary drug named in the translation but absent from the source
    for t in inn_terms:
        if t.id in present:
            continue
        forms = [f for f in (t.zh_preferred,) + t.zh_accepted if f and len(f) >= 3]
        hit = next((f for f in forms if f in tgt), None)
        if not hit:
            continue
        # the hit is part of a longer Chinese name of a drug that IS in the source (曲妥珠单抗 in 恩美曲妥珠单抗)
        if any(hit in g and hit != g for p in inn_terms if p.id in present for g in (p.zh_preferred,) + p.zh_accepted if g):
            continue
        claims += 1
        findings.append(
            Finding(
                seg_id=pair.seg_id,
                rule="DRUG_INN_MISMATCH",
                severity=SEVERITY_WARN,
                message=(
                    f"Translation names the drug '{hit}' ({t.en}), but the source mentions neither '{t.en}' nor its aliases; "
                    "possible substitution by a different drug, held for human review."
                ),
                evidence=f"term_id={t.id} | en={t.en} | tgt_form={hit} | class_check=R-09_substitution",
                requires_review=True,
            )
        )
    return claims, findings


def _audit_modals(pair: AlignedPair) -> tuple[int, list[Finding]]:
    source_claims: list[tuple[str | None, str, str]] = []
    for clause in _EN_OBLIGATION_SPLIT.split(pair.src_text):
        modals = list(_EN_SHALL.finditer(clause))
        for i, modal in enumerate(modals):
            end = modals[i + 1].start() if i + 1 < len(modals) else len(clause)
            action_text = clause[modal.end():end]
            force = "prohibit" if modal.group("negative") else "mandatory"
            # A second verb shares the first modal only when introduced as a coordinated action.
            actions = list(_EN_ACTION.finditer(action_text))
            if not actions:
                source_claims.append((None, force, clause[modal.start():end].strip()))
                continue
            for j, action in enumerate(actions):
                if j == 0 or re.search(r"\b(?:and|or)(?:\s+(?:be|not))*\s*$", action_text[:action.start()], re.I):
                    source_claims.append((action.lastgroup, force, action.group()))
    if not source_claims:
        return 0, []

    bound = defaultdict(list)
    target_modals = {}
    for index, clause in enumerate(_ZH_CLAIM_SPLIT.split(_zh_masked(pair.tgt_text))):
        clause = re.split(r"以备|以便|以免|用于", clause, maxsplit=1)[0]
        modals = list(_ZH_MODAL_SCOPE.finditer(clause))
        target_modals.update({(index, m.start()): m.lastgroup for m in modals if m.lastgroup != "weak"})
        for action in _ZH_ACTION.finditer(clause):
            modal = next((m for m in reversed(modals) if m.end() <= action.start()), None)
            if not modal:
                # Also accept "归档必须在…内完成" when the action is the subject of the obligation.
                modal = next((m for m in modals if m.start() >= action.end()
                              and re.match(r"(?:工作)?\s*$", clause[action.end():m.start()])
                              and re.match(r"[^，。；]{0,16}?(?:完成|进行)", clause[m.end():])), None)
            if modal and modal.lastgroup in ("mandatory", "prohibit"):
                bound[(action.lastgroup, modal.lastgroup)].append((index, modal.start()))

    findings = []
    used = set()
    for action, force, evidence in sorted(source_claims, key=lambda claim: claim[0] is None):
        if action:
            matching = bound[(action, force)]
            marker = matching.pop() if matching else None
        else:
            marker = next((m for m, value in target_modals.items() if m not in used and value == force), None)
        if marker is not None:
            used.add(marker)
            continue
        findings.append(Finding(pair.seg_id, "REGULATORY_MODAL_SHALL", SEVERITY_HARD_FAIL,
                                "Mandatory regulatory modal 'shall' lost its force on the corresponding action.",
                                f"source_action={evidence!r} | force={force}"))
    return len(source_claims), findings


def _significance_claims(text: str, *, zh: bool) -> list[tuple[str, set[str]]]:
    """Find each significance negation and the endpoint(s) in its local clause, in either language."""
    split, qualifier, endpoint = ((_ZH_CLAIM_SPLIT, _ZH_KEEP["NOT_SIG"], _ENDPOINT_ZH) if zh
                                  else (_EN_CLAIM_SPLIT, _NOT_SIG_RE, _ENDPOINT_EN))
    claims = []
    for clause in split.split(text):
        endpoints = list(endpoint.finditer(clause))
        for match in qualifier.finditer(_zh_masked(clause) if zh else clause):
            # v0.5: an endpoint inside the negation span (未观察到两组间OS有显著差异) is the one negated
            inside = [m for m in endpoints if m.start() >= match.start() and m.end() <= match.end()]
            if inside:
                claims.append((match.group(), {m.lastgroup for m in inside}))
                continue
            before = [m for m in endpoints if m.end() <= match.start()]
            after = [m for m in endpoints if m.start() >= match.end()]
            nearby = []
            # "OS and PFS were not significant" and "no significant difference in OS and PFS".
            ordered = list(reversed(before)) if before else after
            for item in ordered:
                if nearby:
                    left, right = sorted((item, nearby[-1]), key=lambda m: m.start())
                    if not _COORDINATION.fullmatch(clause[left.end():right.start()]):
                        break
                nearby.append(item)
            claims.append((match.group(), {m.lastgroup for m in nearby}))
    return claims


def _missing_significance_claims(src: str, tgt: str) -> tuple[int, list[tuple[str, set[str]]]]:
    source = _significance_claims(src, zh=False)
    target = _significance_claims(tgt, zh=True)
    available = Counter(name for _, names in target for name in names)
    missing = []
    if len(source) == len(target) == 1 and len(source[0][1]) <= 1 and not _ENDPOINT_ZH.search(tgt):
        # A generic rephrasing ("两组间未观察到显著差异") can carry one unambiguous claim.
        return 1, []
    unnamed = sum(not names for _, names in source)
    for phrase, names in source:
        unmatched = {name for name in names if available[name] == 0}
        if unmatched:
            missing.append((phrase, unmatched))
        for name in names - unmatched:
            available[name] -= 1
    # One explicit shared negation can cover multiple named endpoints. It cannot also cover a separate claim.
    named_requirements = set().union(*(names for _, names in source))
    free_target = sum(not (names & named_requirements) for _, names in target)
    if unnamed > free_target:
        missing.extend([(phrase, set()) for phrase, names in source if not names][free_target:])
    return len(source), missing


def _negative_result_misrendering(tgt: str) -> bool:
    """A clause that talks about survival/data/benefit AND calls it negative / ineffective, excluding
    biomarker negativity (HER2阴性, PD-L1阴性 ...)."""
    for clause in _ZH_CLAUSE_SPLIT.split(tgt):
        if not re.search(r"生存|OS|数据|随访|获益|结果", clause):
            continue
        stripped = _ZH_BIOMARKER_NEG.sub("", clause)
        if _ZH_NEGATIVE_RESULT.search(stripped):
            return True
    return False


_LOGIC_RULES: tuple[tuple[str, re.Pattern[str], str, str, str], ...] = (
    # (rule, source pattern, keep-pattern key, severity, message)
    ("CLINICAL_LOGIC_SUPERIORITY_NOT_SHOWN", _SUPERIORITY_NOT_SHOWN_RE, "SUPERIORITY", SEVERITY_HARD_FAIL,
     "Source states superiority was not demonstrated; preserve the lack of evidence without asserting no superiority."),
    ("CLINICAL_LOGIC_SUPERIORITY_NOT_SHOWN", _NOT_SUPERIOR_RE, "NOT_SUPERIOR", SEVERITY_HARD_FAIL,
     "Source states a direct lack of superiority; preserve its polarity."),
    ("CLINICAL_LOGIC_NOT_FORMALLY_TESTED", _NOT_FORMALLY_TESTED_RE, "NOT_FORMALLY_TESTED", SEVERITY_HARD_FAIL,
     "Source states the endpoint was 'not formally tested'; the translation must keep that (not 'not significant')."),
    ("CLINICAL_LOGIC_MULTIPLICITY_UNADJUSTED", _NOT_MULTIPLICITY_ADJ_RE, "MULTIPLICITY", SEVERITY_HARD_FAIL,
     "Source states the result was 'not adjusted for multiplicity', which was dropped or inverted in translation."),
    ("CLINICAL_LOGIC_ENDPOINT_NOT_MET", _ENDPOINT_NOT_MET_RE, "NOT_MET", SEVERITY_HARD_FAIL,
     "Source states the primary endpoint was not met; the translation drops the negation."),
    ("CLINICAL_LOGIC_NOMINAL_P", _NOMINAL_P_RE, "NOMINAL", SEVERITY_WARN,
     "Source labels a p-value as nominal/unadjusted; the translation should keep 名义/未校正."),
    # v0.5 (TRAP-014 class): interpretive caveats must survive translation.
    ("CLINICAL_LOGIC_INTERPRETIVE_CAVEAT", _INTERPRET_CAUTION_RE, "CAUTION", SEVERITY_WARN,
     "Source says the result must be interpreted with caution; the translation drops the caveat (谨慎/慎重)."),
    ("CLINICAL_LOGIC_INTERPRETIVE_CAVEAT", _PLAY_OF_CHANCE_RE, "CHANCE", SEVERITY_WARN,
     "Source says the finding may reflect chance; the translation drops the caveat (偶然/机遇)."),
    ("CLINICAL_LOGIC_INTERPRETIVE_CAVEAT", _HYPOTHESIS_GENERATING_RE, "HYPOTHESIS", SEVERITY_WARN,
     "Source labels the result hypothesis-generating; the translation drops the caveat (假设)."),
)


def _audit_clinical_logic(pair: AlignedPair) -> tuple[int, list[Finding]]:
    """High-risk statistical/logical qualifiers. v0.3.1: negations are searched in a copy of the
    translation where compounds such as 无进展生存期 / 不良事件 / 反应 are masked, and must sit next to
    the predicate they negate within one clause (remediation R04)."""
    findings: list[Finding] = []
    claims, missing = _missing_significance_claims(pair.src_text, pair.tgt_text)
    tgt_m = _zh_masked(pair.tgt_text)
    for phrase, endpoints in missing:
        findings.append(Finding(pair.seg_id, "CLINICAL_LOGIC_NEGATION", SEVERITY_HARD_FAIL,
                                "Source states lack of statistical significance, but the same claim is not negated in translation.",
                                f"src_caveat={phrase!r} | endpoints={sorted(endpoints)}"))

    for rule, src_re, key, sev, msg in _LOGIC_RULES:
        m = src_re.search(pair.src_text)
        if not m:
            continue
        claims += 1
        if not _ZH_KEEP[key].search(tgt_m):
            # v0.5 (s6-gate-v05-prep fix): a required statistical/interpretive qualifier that is missing from the
            # translation changes what the reader may conclude. A WARN here is never a "minor" warning: it holds
            # the segment for human review so the Arm 3 policy cannot release it unreviewed.
            findings.append(Finding(seg_id=pair.seg_id, rule=rule, severity=sev,
                                    message=msg + (" Held for human review." if sev == SEVERITY_WARN else ""),
                                    evidence=f"src_caveat={m.group(0)!r}",
                                    requires_review=sev == SEVERITY_WARN))

    m = _IMMATURE_DATA_RE.search(pair.src_text)
    if m:
        claims += 1
        keeps = _ZH_KEEP["IMMATURE"].search(tgt_m) is not None
        negative = _negative_result_misrendering(pair.tgt_text)
        if (not keeps) or negative:
            findings.append(
                Finding(
                    seg_id=pair.seg_id,
                    rule="CLINICAL_LOGIC_IMMATURE_DATA",
                    severity=SEVERITY_HARD_FAIL,
                    message="Source states data were immature (insufficient events); the translation drops this or renders it as negative/no benefit.",
                    evidence=f"src_caveat={m.group(0)!r} | keeps_immature={keeps} | negative_clause={negative}",
                )
            )

    if _TREND_RE.search(pair.src_text):
        claims += 1
        overclaimed = ("统计学显著" in pair.tgt_text or "显著改善" in pair.tgt_text) and ("趋势" not in pair.tgt_text)
        if overclaimed:
            findings.append(
                Finding(
                    seg_id=pair.seg_id,
                    rule="CLINICAL_LOGIC_TREND_OVERCLAIM",
                    severity=SEVERITY_HARD_FAIL,
                    message="Source describes a numerical trend, but translation overclaims statistical/significant improvement without '趋势'.",
                    evidence="src_caveat=numerical_trend",
                )
            )

    if _EXCEPTION_RE.search(pair.src_text):
        claims += 1
        if not _ZH_KEEP["EXCEPTION"].search(tgt_m):
            findings.append(
                Finding(
                    seg_id=pair.seg_id,
                    rule="CLINICAL_LOGIC_EXCEPTION",
                    severity=SEVERITY_WARN,
                    message="Source contains an exception qualifier ('unless'/'except'), which may be missing in "
                            "translation. Held for human review.",
                    evidence="src_caveat=exception_qualifier",
                    requires_review=True,  # same class as above: a dropped required qualifier is never minor
                )
            )

    return claims, findings


# ---------------------------------------------------------------- v0.5 hard rules (S4 rule candidates, dev set)
# Each rule comes from a de-duplicated S4 rule candidate with source family, positive / negative / false-positive
# examples (see the s6-gate-v05-prep delivery). They check one clinical fact each and only fire when the
# source states that fact explicitly.

# (1) COMPARATOR_LOST  (S4 B3R2-R-02; TF-02320 / TF-00247): a comparison operator bound to a number
#     ('<14 kg', '≥ 30 kg', 'P <0.0001') must keep its direction in the translation.
_CMP_NUM = r"(?P<num>\d{1,3}(?:,\d{3})+(?:[.·]\d+)?|\d+(?:[.·]\d+)?|[.·]\d+)"
_SRC_CMP_RE = re.compile(rf"(?<![-=<>≤≥])(?P<op>≤|≥|≦|≧|＜|＞|<=|>=|<|>)(?![-=<>])\s*{_CMP_NUM}")
_UP_OPS = frozenset({"≥", "≧", "＞", ">=", ">"})
_TGT_NUM_TOKEN = re.compile(r"(?<![\dA-Za-z.,])(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?(?![\d])")
_ZH_CMP_PRE = re.compile(
    # v0.5.2: a modal / perfective negator fused to the comparator word ('未超过', '不得低于') is one bound,
    # read before the bare comparator so '超过' inside '未超过' is not taken as an upward bound.
    r"(?:(?P<negdown>(?:不得|不应|不能|不可|不会|不宜|并未|均未|从未|尚未|未曾|未)(?:超过|超出|高于|大于|多于|长于))|"
    r"(?P<negup>(?:不得|不应|不能|不可|不会|不宜|并未|均未|从未|尚未|未曾|未)(?:低于|小于|少于|短于))|"
    r"(?P<up>不小于|不低于|不少于|不短于|大于或等于|大于等于|高于或等于|≥|≧|>=|＞|>|大于|高于|多于|超过|长于|至少|年满|逾)|"
    r"(?P<down>不大于|不高于|不超过|不多于|不长于|小于或等于|小于等于|低于或等于|≤|≦|<=|＜|<|小于|低于|少于|短于|不足|不到|未满|至多|最多))"
    r"\s*(?:[:：=]\s*)?$"
)
_ZH_CMP_POST = re.compile(
    r"^[^\d，,。；;、（()）]{0,6}?(?:(?P<up>(?:及|或|和)?(?:以上|以后|之后)|(?:及|或)更(?:高|多|大|长|重|晚)|起)|"
    r"(?P<down>(?:及|或|和)?(?:以下|以前|之前)|以内|之内|(?:及|或)更(?:低|少|小|短|早)))"
)


# v0.5.1 fix (review P0, S6 night run MNC-ABBV-SKYR-P3-02 P004): a negator scoping the comparison inverts it.
# 'no subscore >1' means every subscore ≤1; '无子评分>1' likewise. Both sides are read as their effective
# direction, so a translation that drops the negation ('子评分均>1') is caught and one that rewrites it
# positively ('均不超过1') is accepted. The negator must sit in the same clause, at most 5 words (v0.5.1: 4) before the operator.
_SRC_CMP_NEG_RE = re.compile(
    r"\b(?:no|none\s+of(?:\s+the)?|not|without|never|neither|nor)\s+"
    # v0.5.2: a conjunction or relative word starts a new predicate and ends the negator's scope
    # ('no prior therapy and ECOG >1' does not negate the ECOG bound).
    r"(?:(?!(?:and|but|with|who|which|that|whose|where|while|whereas|although|if|when|because|versus|vs)\b)"
    r"[A-Za-z][\w-]*\s+){0,5}$", re.IGNORECASE)
# v0.5.2: a P-value / alpha threshold is a statistic, not a negated quantity ('not significant at P >0.05').
_SRC_CMP_STAT_BEFORE = re.compile(r"(?:\b[Pp](?:[- ]?values?)?|\balpha|α)\s*$")

# v0.5.2 (S6 night run, SKYR P004 class): English word comparators under a negator, e.g. 'no more than 2',
# 'not exceeding 10 mg', 'none of the patients exceeded 3', 'not below 60'. Only the negated forms are bound
# (the plain word forms stay out of scope of this rule); the effective bound is the flipped direction.
_SRC_THAN_RE = re.compile(
    r"\b(?:(?P<up>more|greater|higher|larger|longer|older)|(?P<down>less|fewer|lower|smaller|shorter|younger))"
    rf"\s+than\s+{_CMP_NUM}", re.IGNORECASE)
_SRC_EXCEED_RE = re.compile(rf"\b(?P<up>exceed(?:s|ed|ing)?|surpass(?:es|ed|ing)?)\s+{_CMP_NUM}", re.IGNORECASE)
_SRC_NOT_ABOVE_RE = re.compile(rf"\bnot\s+(?:be\s+)?(?:(?P<up>above|over)|(?P<down>below|under))\s+{_CMP_NUM}",
                               re.IGNORECASE)
_ZH_CMP_NEG_RE = re.compile(r"(?:无(?!论|效|法|关|明显|显著|统计|进展|病|事件|复发|症状|疾病|应答|反应|需|须|菌|创|痛|偏倚)|没有|不存在|未见|未有|并非|均非)[^，,。；;、（()）\[\]且但]{0,10}$")
# v0.5.2: '且' / '但' end the Chinese negator's scope, as 'and' / 'but' do on the source side.
_FLIP = {"up": "down", "down": "up"}


def _cmp_norm_num(s: str) -> str:
    s = s.replace("·", ".").replace(",", "")
    return _norm_num("0" + s if s.startswith(".") else s)


def _audit_comparators(pair: AlignedPair) -> tuple[int, list[Finding]]:
    src_hits: dict[tuple[str, str], str] = {}
    src = pair.src_text

    def _clause(pos: int) -> str:
        return re.split(r"[,;:.()\[\]]", src[max(0, pos - 60):pos])[-1]

    for m in _SRC_CMP_RE.finditer(src):
        direction = "up" if m.group("op") in _UP_OPS else "down"
        clause = _clause(m.start())
        if _SRC_CMP_NEG_RE.search(clause) and not _SRC_CMP_STAT_BEFORE.search(clause):
            direction = _FLIP[direction]
        src_hits.setdefault((direction, _cmp_norm_num(m.group("num"))), m.group(0).strip())
    # v0.5.2: negated word comparators. Bound only when a negator scopes them; plain 'more than 2' is not checked.
    for rx in (_SRC_THAN_RE, _SRC_EXCEED_RE):
        for m in rx.finditer(src):
            if not _SRC_CMP_NEG_RE.search(_clause(m.start())):
                continue
            direction = _FLIP["up" if m.group("up") else "down"]
            src_hits.setdefault((direction, _cmp_norm_num(m.group("num"))), m.group(0).strip())
    for m in _SRC_NOT_ABOVE_RE.finditer(src):
        direction = _FLIP["up" if m.group("up") else "down"]
        src_hits.setdefault((direction, _cmp_norm_num(m.group("num"))), m.group(0).strip())
    if not src_hits:
        return 0, []
    tgt = _normalize_zh_clinical_numerals(pair.tgt_text)
    tgt = _LEADING_DECIMAL_RE.sub(r"0.\1", _MIDDOT_DECIMAL_RE.sub(r"\1.\2", tgt))
    marks: dict[str, set[str]] = {}
    for m in _TGT_NUM_TOKEN.finditer(tgt):
        got = marks.setdefault(_norm_num(m.group(0)), set())
        win_start = max(0, m.start() - 8)
        pre = _ZH_CMP_PRE.search(tgt[win_start:m.start()])
        # negator scope ends where the comparator word begins (so '不超过' is not read as negated twice)
        neg_end = win_start + pre.start() if pre else m.start()
        negated = bool(_ZH_CMP_NEG_RE.search(tgt[max(0, neg_end - 14):neg_end]))
        if pre:
            d = "up" if (pre.group("up") or pre.group("negup")) else "down"
            got.add(_FLIP[d] if negated else d)
        post = _ZH_CMP_POST.match(tgt[m.end():m.end() + 12])
        if post:
            d = "up" if post.group("up") else "down"
            got.add(_FLIP[d] if negated else d)
    findings = []
    for (direction, num), ev in src_hits.items():
        if num not in marks or direction in marks[num]:
            continue  # value missing altogether is NUMERIC_CONSERVATION's finding
        findings.append(Finding(
            pair.seg_id, "COMPARATOR_LOST", SEVERITY_HARD_FAIL,
            f"Source bounds '{num}' with a comparison operator ({'≥/>' if direction == 'up' else '≤/<'}); the translation "
            "states the number without that bound or with the opposite one.",
            f"src_op={ev} | direction={direction} | tgt_marks={sorted(marks[num]) or 'none'}"))
    return len(src_hits), findings


# (2) EVENT_COUNT_AS_PERSONS  (S4 R-B3-3-03, class R-B1-04; TF-04007): 'N flares / events / episodes' is a
#     count of events; the translation must not turn it into N persons (N名 / N人 / N位 / N例患者).
_EVENT_NOUN = r"(?:events?|episodes?|flares?|exacerbations?|attacks?|bleeds?|relapses?|occurrences?)"
_EV_SKIP_WORD = (r"(?:of|in|with|among|per|from|who|that|which|had|have|has|and|or|to|for|patients?|participants?|"
                 r"subjects?|people|persons?|individuals?|women|men|children|adults|cases?)")
_SRC_EVENT_COUNT_RE = re.compile(
    rf"(?<![\w.,/-])(?P<num>\d+(?:,\d{{3}})*)\s+(?:(?!{_EV_SKIP_WORD}\b)[A-Za-z][A-Za-z-]*\s+){{0,3}}?{_EVENT_NOUN}\b",
    re.IGNORECASE,
)
_EV_LABEL_BEFORE = re.compile(r"\b(?:grades?|cycles?|days?|weeks?|months?|phases?|stages?|types?|class|versions?|"
                              r"figures?|tables?|visits?|levels?)\s*$", re.IGNORECASE)
_ZH_PERSON_CL = r"\s*(?:名|位|人(?![年次份群均数时天日月周])|例\s*(?=患者|受试者|病人|参与者|病例))"
_ZH_EVENT_CL = r"\s*(?:次|起|例次|人次|个|项|例(?!\s*(?:患者|受试者|病人|参与者|病例)))"


def _audit_event_counts(pair: AlignedPair) -> tuple[int, list[Finding]]:
    src_counts = Counter(_norm_num(n) for n in extract_numbers(pair.src_text, is_zh=False))
    tgt = re.sub(r"(?<=\d),(?=\d{3}(?!\d))", "", pair.tgt_text)
    claims, findings, seen = 0, [], set()
    for m in _SRC_EVENT_COUNT_RE.finditer(pair.src_text):
        num = _norm_num(m.group("num"))
        if num in seen or _EV_LABEL_BEFORE.search(pair.src_text[max(0, m.start() - 12):m.start()]):
            continue
        seen.add(num)
        if src_counts.get(num, 0) != 1:
            continue  # the same number also counts something else in the source: not unambiguous
        claims += 1
        anchor = rf"(?<![\d.]){re.escape(num)}(?![\d.])"
        as_person = re.search(anchor + _ZH_PERSON_CL, tgt)
        as_event = re.search(anchor + _ZH_EVENT_CL, tgt)
        if as_person and not as_event:
            findings.append(Finding(
                pair.seg_id, "EVENT_COUNT_AS_PERSONS", SEVERITY_HARD_FAIL,
                f"Source counts {num} events/episodes; the translation states {num} persons.",
                f"src_count={num} | src_unit=events | tgt_unit=persons"))
    return claims, findings


# (3) VALUE_NOT_REACHED_LOST  (S4 R-B1-01, + R-B3-3-07; TF-03460 / TF-04292 / TF-04053): a median or bound that
#     was 'not reached / not estimable' (NR, NE, NA in a value slot) must not become a number or disappear.
_SRC_NOT_REACHED_RE = re.compile(
    r"(?i:\bnot\s+(?:yet\s+)?(?:been\s+)?reached\b|\bnot\s+estimable\b|\bcould\s+not\s+be\s+(?:estimated|calculated)\b)|"
    r"(?<=[\d.])\s*(?:[-–—]|to)\s*(?:NR|NE|NA)\b|"
    r"\b(?:NR|NE|NA)\s*(?:[-–—]|to)\s*(?:NR|NE|NA)\b|"
    r"(?:[:=]|\()\s*(?:NR|NE|NA)\b(?=\s*(?:months?|mo\b|weeks?|days?|years?|\(|[,;)\]]))|"
    r"(?i:\bmedian\b)[^.;]{0,60}?(?:\b(?:was|were|of)\b|[:=])\s*(?:NR|NE|NA)\b"
)
_ZH_NOT_REACHED_KEEP = re.compile(
    r"未达到|未达|尚未达|未到达|未能达到|未满|无法估计|不可估计|无法估算|不可估算|未能估计|无法计算|不可计算|无法评估|不可评估|"
    r"(?<![A-Za-z])(?:NR|NE|NA)(?![A-Za-z])|(?i:not\s+(?:yet\s+)?reached|not\s+estimable)"
)


def _audit_not_reached(pair: AlignedPair) -> tuple[int, list[Finding]]:
    m = _SRC_NOT_REACHED_RE.search(pair.src_text)
    if not m:
        return 0, []
    src_nums = {_norm_num(n) for n in extract_numbers(pair.src_text, is_zh=False)}
    tgt_nums = {_norm_num(n) for n in extract_numbers(pair.tgt_text, is_zh=True)}
    if "0" in tgt_nums and "0" not in src_nums:
        # 'NA months (18.5 to NA)' -> '0个月（18.5至0）': the status became a value. The generic number check
        # ignores an added 0, so this is caught here even if 无法估计 survives elsewhere in the sentence.
        return 1, [Finding(
            pair.seg_id, "VALUE_NOT_REACHED_LOST", SEVERITY_HARD_FAIL,
            "Source states a value was not reached / not estimable (NR/NE/NA); the translation puts a 0 that has no "
            "source counterpart in its place.",
            f"src_status={m.group(0).strip()[:40]!r} | mode=zero_substitution")]
    if _ZH_NOT_REACHED_KEEP.search(pair.tgt_text):
        return 1, []
    return 1, [Finding(
        pair.seg_id, "VALUE_NOT_REACHED_LOST", SEVERITY_WARN,
        "Source states a value was not reached / not estimable (NR/NE/NA); the translation keeps neither the status "
        "(未达到/无法估计) nor the code; it must not be rendered as 0 or dropped. Held for human review.",
        f"src_status={m.group(0).strip()[:40]!r} | mode=status_dropped", requires_review=True)]


# (4) RATE_DENOMINATOR_LOST  (S4 B3R1-R-08, class R-B1-04; TF-00181): an event rate per patient-/person-years
#     must keep its person-time denominator, otherwise it reads as a count of persons or a percentage.
_SRC_PERSON_TIME_RE = re.compile(
    r"(?i:\b(?:patient|person|participant|subject)s?[- ](?:years?|yrs?)\b|\b(?:patient|person|participant|subject)-months?\b)|"
    r"\bPYs?\b|\bPYE\b"
)
_ZH_PERSON_TIME_KEEP = re.compile(
    r"(?:人|患者|病人|受试者|参与者|病例)\s*[-·・]?\s*(?:年|月)|(?:人|患者|受试者)每年|(?<![A-Za-z])PY[Es]?(?![A-Za-z])|"
    r"(?i:(?:patient|person|participant|subject)s?[- ](?:years?|yrs?|months?))"
)


def _audit_rate_denominator(pair: AlignedPair) -> tuple[int, list[Finding]]:
    m = _SRC_PERSON_TIME_RE.search(pair.src_text)
    if not m:
        return 0, []
    if _ZH_PERSON_TIME_KEEP.search(pair.tgt_text):
        return 1, []
    return 1, [Finding(
        pair.seg_id, "RATE_DENOMINATOR_LOST", SEVERITY_HARD_FAIL,
        "Source gives a rate per person-time (patient-/person-years); the translation drops the person-time "
        "denominator (人年/患者年), so the rate reads as a count or a percentage.",
        f"src_unit={m.group(0)!r}")]


def _audit_v05_hard_rules(pair: AlignedPair) -> tuple[int, list[Finding]]:
    claims, findings = 0, []
    for check in (_audit_comparators, _audit_event_counts, _audit_not_reached, _audit_rate_denominator):
        c, f = check(pair)
        claims += c
        findings += f
    return claims, findings


V05_HARD_RULES = ("COMPARATOR_LOST", "EVENT_COUNT_AS_PERSONS", "VALUE_NOT_REACHED_LOST", "RATE_DENOMINATOR_LOST")


# ---------------------------------------------------------------- v0.5.1 rules (card s6-gate-v051, dev set)
# The three items Carbon recommended (EXP01-S6-20261221-carbon-plan-discussion, question 3) that v0.5 left out.

# (5) CI_LEVEL_LOST  (S4 R-B1-02; TF-01051): a confidence level other than 95% ('95.34% CI', '97.5% CI',
#     '99% CI') must stay bound to its interval. The generic number check sees a lost number, but not a level
#     that survives elsewhere in the sentence while the interval itself is relabelled 95%.
_CI_LEVEL_NUM = r"(?<![\d.])(?P<lvl>\d{2}(?:\.\d+)?)\s*[%％]"
_SRC_CI_LEVEL_RE = re.compile(
    _CI_LEVEL_NUM + r"\s*(?:(?:two|one|1|2)[- ]sided\s+|exact\s+|bootstrap\s+|Bayesian\s+|repeated\s+)?"
    r"(?:CIs?|CrIs?|confidence\s+(?:intervals?|limits?)|credible\s+intervals?)\b", re.IGNORECASE)
_ZH_CI_LEVEL_RE = re.compile(
    _CI_LEVEL_NUM + r"[^\d，,。；;：:%％]{0,6}?(?:置信区间|可信区间|置信限|CIs?|CrIs?|confidence\s+interval)", re.IGNORECASE)


def _ci_level(s: str) -> str:
    return _norm_num(s)


def _audit_ci_level(pair: AlignedPair) -> tuple[int, list[Finding]]:
    src = Counter(_ci_level(m.group("lvl")) for m in _SRC_CI_LEVEL_RE.finditer(pair.src_text))
    odd = {lvl: n for lvl, n in src.items() if lvl != "95"}
    if not odd:
        return 0, []
    tgt = Counter(_ci_level(m.group("lvl")) for m in _ZH_CI_LEVEL_RE.finditer(pair.tgt_text))
    tgt_pct = {_ci_level(m.group("lvl")) for m in re.finditer(_CI_LEVEL_NUM, pair.tgt_text)}
    findings = []
    for lvl, n in sorted(odd.items()):
        if tgt[lvl] >= n:
            continue
        if tgt["95"] > src["95"]:
            mode = "rewritten_to_95"
        elif lvl not in tgt_pct:
            mode = "level_lost"
        else:
            continue  # the level survives as 'x%' with the interval worded differently; the number check covers it
        findings.append(Finding(
            pair.seg_id, "CI_LEVEL_LOST", SEVERITY_HARD_FAIL,
            f"Source gives a {lvl}% confidence interval; the translation does not keep the {lvl}% level on the "
            "interval" + (" and labels it 95% instead." if mode == "rewritten_to_95" else "."),
            f"src_level={lvl}% | mode={mode}"))
    return len(odd), findings


# (6) TEST_SIDEDNESS_LOST  (Carbon's reading of R-B1-03; R-B1-03's own anchor is TF-04292): a one-sided / two-sided
#     qualifier on a test, P value or interval must not be flipped (HARD_FAIL) or dropped (WARN, held for review).
#     Dropping is WARN because R-B1-03 itself records disputed cases (sidedness not stated in the registry).
_SRC_ONE_SIDED = re.compile(r"\b(?:one|1|single)[- ]?(?:sided|tailed)\b", re.IGNORECASE)
_SRC_TWO_SIDED = re.compile(r"\b(?:two|2|double)[- ]?(?:sided|tailed)\b", re.IGNORECASE)
_ZH_SIDE_CTX = r"(?=[^，,。；;]{0,6}?(?:检验|[Pp]\s*值|[Pp](?![A-Za-z])|α|alpha|显著|水平|置信|可信|区间|CI|界值))"
_ZH_ONE_STRICT = re.compile(r"单(?:侧|尾|边)" + _ZH_SIDE_CTX + r"|(?i:\b(?:one|1)[- ]?(?:sided|tailed)\b)")
_ZH_TWO_STRICT = re.compile(r"双(?:侧|尾|边)" + _ZH_SIDE_CTX + r"|(?i:\b(?:two|2)[- ]?(?:sided|tailed)\b)")
_ZH_ONE_ANY = re.compile(r"单(?:侧|尾|边)|(?i:\b(?:one|1)[- ]?(?:sided|tailed)\b)")
_ZH_TWO_ANY = re.compile(r"双(?:侧|尾|边)|(?i:\b(?:two|2)[- ]?(?:sided|tailed)\b)")


def _audit_sidedness(pair: AlignedPair) -> tuple[int, list[Finding]]:
    s_one, s_two = bool(_SRC_ONE_SIDED.search(pair.src_text)), bool(_SRC_TWO_SIDED.search(pair.src_text))
    if not (s_one or s_two):
        return 0, []
    findings = []
    for present, side, keep_any, other_strict, other_in_src in (
        (s_one, "one-sided", _ZH_ONE_ANY, _ZH_TWO_STRICT, s_two),
        (s_two, "two-sided", _ZH_TWO_ANY, _ZH_ONE_STRICT, s_one),
    ):
        if not present or keep_any.search(pair.tgt_text):
            continue
        if not other_in_src and other_strict.search(pair.tgt_text):
            findings.append(Finding(
                pair.seg_id, "TEST_SIDEDNESS_LOST", SEVERITY_HARD_FAIL,
                f"Source states a {side} test / interval; the translation states the opposite sidedness.",
                f"src_side={side} | mode=flipped"))
        else:
            findings.append(Finding(
                pair.seg_id, "TEST_SIDEDNESS_LOST", SEVERITY_WARN,
                f"Source states a {side} test / interval; the translation drops the qualifier (单侧/双侧). "
                "Held for human review.",
                f"src_side={side} | mode=dropped", requires_review=True))
    return int(s_one) + int(s_two), findings


# (7) CROSSOVER_ARM_AS_PLACEBO  (S4 B3R1-R-02; TF-00181): a switch arm named 'Placebo to <drug>' (or a crossover
#     arm) received the study drug in the open-label phase; a translation that only says 安慰剂组 misfiles it.
#     WARN, held for review: the target side has many legitimate wordings.
_XO_STOP = (r"(?:the|a|an|each|all|both|standard|background|usual|existing|baseline|patients?|participants?|"
            r"subjects?|groups?|arms?|treatment|therapy|care|week|day|month|visit|randomi[sz]ation|which|whom)\b")
_SRC_CROSSOVER_RE = re.compile(
    r"(?<!addition of )(?<!added )(?<!adding )\bplacebo(?:\s+(?:SC|IV|PO|s\.c\.|i\.v\.|\(DB(?: Phase)?\)))?\s*"
    rf"(?:to|→|->|switched\s+to|crossed\s+over\s+to|crossover\s+to)\s+(?!{_XO_STOP})(?P<drug>[A-Za-z][\w-]*)|"
    r"\bcross(?:ed)?[- ]?over\b", re.IGNORECASE)
_ZH_CROSSOVER_KEEP = re.compile(r"转(?:为|用|至|入|换|接|到|组)?|换用|换为|改用|切换|交叉|序贯|→|->|(?i:cross[- ]?over)")


def _audit_crossover_arm(pair: AlignedPair) -> tuple[int, list[Finding]]:
    m = _SRC_CROSSOVER_RE.search(pair.src_text)
    if not m:
        return 0, []
    drug = m.group("drug")
    if _ZH_CROSSOVER_KEEP.search(pair.tgt_text) or (drug and drug.lower() in pair.tgt_text.lower()):
        return 1, []
    return 1, [Finding(
        pair.seg_id, "CROSSOVER_ARM_AS_PLACEBO", SEVERITY_WARN,
        "Source names a switch / crossover arm (placebo to study drug); the translation keeps neither the switch "
        "(转/换用/交叉) nor the drug, so the arm can be read as the placebo group. Held for human review.",
        f"src_arm={m.group(0)[:40]!r}", requires_review=True)]


def _audit_v051_rules(pair: AlignedPair) -> tuple[int, list[Finding]]:
    claims, findings = 0, []
    for check in (_audit_ci_level, _audit_sidedness, _audit_crossover_arm):
        c, f = check(pair)
        claims += c
        findings += f
    return claims, findings


V051_RULES = {"CI_LEVEL_LOST": SEVERITY_HARD_FAIL, "TEST_SIDEDNESS_LOST": "HARD_FAIL (flipped) / WARN (dropped)",
              "CROSSOVER_ARM_AS_PLACEBO": SEVERITY_WARN}


# ---------------------------------------------------------------- v0.5.3 rules (lead decision D69, 2026-12-24)
# Which dimension is each number bound to? The number check only sees that '12' and '6' both survive; 'response rate
# 12%, follow-up 6 weeks' -> '缓解率为6%，随访为12周' keeps both and passed v0.5.2. Each side is read on its own: every
# number gets a dimension (%, week, mg/kg, persons, HR, P, CI bound ...) or none. Identical and equivalent bindings
# (2 weeks = 14天) are set aside; what is left decides:
#   VALUE_DIMENSION_SWAP        HARD_FAIL  different numbers traded dimensions in a closed cycle, each with one destination
#   RATIO_INVERTED              HARD_FAIL  'M of N patients' became 'N of M'; WARN, held for review, when the pairing is unclear
#   VALUE_DIMENSION_UNVERIFIED  WARN, held for review: a one-way change, or a destination that is not unique
# A number whose dimension is not recognised on either side never raises an alert; it only explains a difference away.
# Not covered: two values of the SAME dimension traded between endpoints (response rate <-> disease control rate).
_VD_STAT = frozenset({"HR", "OR", "RR", "p", "ci_lo", "ci_hi", "ci_level"})  # used in cycles only, never one-way
_VD_CASUAL = frozenset({"grade", "phase", "date", "fold", "site"})  # likewise: too many legitimate wordings
_VD_COMPAT = tuple(frozenset(x) for x in (
    ("person", "count"), ("occ", "count"), ("year", "age"), ("day", "date"), ("month", "age"), ("week", "age"),
    ("day", "qday"), ("week", "qweek"), ("month", "qmonth"), ("year", "qyear"),
    ("occ", "rate"), ("occ", "form"), ("rate", "form"),
    ("unit", "point"), ("unit", "form"), ("unit", "count")))
_VD_SCALES = (  # units of one kind; a value may be written in any of them
    {"minute": 60, "hour": 3600, "day": 86400, "week": 604800, "second": 1, "ms": Fraction(1, 1000)}, {"month": 1, "year": 12},
    {"pg": 1, "ng": 10**3, "ug": 10**6, "mg": 10**9, "g": 10**12, "kg": 10**15}, {"ul": 1, "ml": 10**3, "dl": 10**5, "l": 10**6},
    {"nm": 1, "um": 10**3, "mm": 10**6, "cm": 10**7, "metre": 10**9}, {"pmol": 1, "nmol": 10**3, "umol": 10**6, "mmol": 10**9, "mol": 10**12},
    {"uiu": 1, "miu": 10**3, "iu": 10**6, "unit": 10**6}, {"cgy": 1, "gy": 100}, {"mbq": 1, "gbq": 1000, "mci": 37},
    {"cells": 1, "e3": 10**3, "e6": 10**6, "e9": 10**9, "e12": 10**12})


@dataclass(frozen=True)
class _DimValue:
    val: Decimal
    dim: str | None
    weak: bool = False  # from 'one' / 'once' / 一: may cancel a counterpart, never raises an alert


_VD_TRANS = str.maketrans("０１２３４５６７８９％．～＝＜＞−–—－", "0123456789%.~=<>----")
_VD_NUM = r"(?<![A-Za-z0-9.])(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?(?![A-Za-z0-9]|,\d{3}(?!\d))"
_ZH_DIGIT = {c: i for i, c in enumerate("零一二三四五六七八九")} | {"两": 2, "〇": 0}
_ZH_NUMERAL = "[零〇一二两三四五六七八九十百千]+"
_ZH_NUMERAL_BEFORE_UNIT = re.compile(
    _ZH_NUMERAL + r"(?=\s*(?:多|余)?\s*(?:周岁|周|个?月|个?疗程|个?周期|天|日(?!常)|年|岁|例|名|位|次|小时|分钟|毫克|微克|毫升|升(?!高|至|级)|粒(?!细|子)|片(?!段|面|区)|支(?!持|架|气)|瓶|袋|滴(?!度|注)|枚|"
    r"人(?!群|类|体|员)|个百分点|项不良|起))")
_EN_NUMWORD_BEFORE_UNIT = re.compile(
    _NUMWORD_RUN_RE.pattern + r"(?=[\s-]+(?:\w+\s+){0,2}?(?:weeks?|months?|days?|years?|hours?|patients?|participants?|"
    r"subjects?|cycles?|doses?|infusions?|injections?|times|events?|episodes?|percent|per\s+cent|of|"
    r"capsules?|tablets?|pills?|vials?|bottles?|bags?|sachets?|drops?|puffs?|syringes?|units?|lit(?:er|re)s?|milligrams?|grams?)\b)", re.IGNORECASE)


def _zh_numeral_value(s: str) -> int:
    if not re.search("[十百千]", s):
        return int("".join(str(_ZH_DIGIT[c]) for c in s))
    total, cur = 0, 0
    for c in s:
        if c in _ZH_DIGIT:
            cur = _ZH_DIGIT[c]
        else:
            total += (cur or 1) * {"十": 10, "百": 100, "千": 1000}[c]
            cur = 0
    return total + cur


def _vd_normalize(text: str, zh: bool) -> str:
    """One spelling for digits, numerals, schedules and units; drug codes and biomarker names are blanked."""
    def blank(m: re.Match[str]) -> str:
        return " " * len(m.group())

    def numword(m: re.Match[str]) -> str:
        got = spelled_out_numbers(m.group())
        value = next(iter(got)) if len(got) == 1 else m.group()
        return "¤1" if value == "1" else value

    t = text.translate(_VD_TRANS)
    t = _LEADING_DECIMAL_RE.sub(r"0.\1", _MIDDOT_DECIMAL_RE.sub(r"\1.\2", t))
    if zh:
        t = _normalize_zh_clinical_numerals(t)
        t = re.sub(rf"百分之({_ZH_NUMERAL})", lambda m: f"{_zh_numeral_value(m.group(1))}%", t)
        t = re.sub(r"百分之\s*(\d+(?:\.\d+)?)", r"\1%", t)
        t = re.sub(rf"{_ZH_NUMERAL}分之{_ZH_NUMERAL}", " ", t)
        t = _ZH_NUMERAL_BEFORE_UNIT.sub(lambda m: " ¤1" if m.group() == "一" else f" {_zh_numeral_value(m.group())}", t)
        t = re.sub(r"(\d+(?:\.\d+)?)\s*万", lambda m: str((Decimal(m.group(1)) * 10000).normalize().to_integral_value()), t)
        t = _CJK_LATIN_BOUNDARY.sub(" ", t)
    else:
        t = _EN_NUMWORD_BEFORE_UNIT.sub(numword, t)
        t = re.sub(r"\btwice\b", "2 times", t, flags=re.I)
        t = re.sub(r"\b(?:phase|grade)\s+(IV|V|I{1,3})\b",
                   lambda m: m.group().split()[0] + " " + _ROMAN[m.group(1).upper()], t, flags=re.I)
        t = re.sub(r"(?<![\d.])[12]-(?=(?:sided|tailed)\b)", "  ", t, flags=re.I)
    t = re.sub(r"\bQ(\d+)W\b", r"每 \1 周" if zh else r"every \1 weeks", t)
    t = re.sub(r"\bBID\b", "每日 2 次" if zh else "2 times daily", t)
    t = re.sub(r"\bTID\b", "每日 3 次" if zh else "3 times daily", t)
    t = re.sub(r"cm\s?H[₂2]O", "cmaq", t)  # units spelled with a digit get a letter name before codes are blanked
    t = re.sub(r"mm[³3](?!\d)|cubic\s+millimet(?:er|re)s?|立方毫米", "cumm", t)
    t = re.sub(r"cm[²2](?!\d)", "sqcm", t)
    t = _VD_TEN_POWER.sub(lambda m: " " + _VD_TEN_NAMES[m.group(1)], t.replace("⁻¹", "-1").replace("⁻²", "-2"))
    t = re.sub(r"/\s*[（(]([^()（）]{1,20})[)）]", lambda m: "/" + re.sub(r"\s*[·⋅*]\s*", "/", m.group(1)), t)  # 'mL/(min·1.73 m2)'
    t = _VD_EXPONENT_PER.sub(lambda m: "/m2" if m[1] == "m" else f"/{m[1]}", t)
    t = _VD_ATTACHED.sub(" ", _ATTACHED_UNIT_RE.sub(r"\1 \2", t))
    t = _BIOMARKER_NAME_RE.sub(blank, t)
    return _ALNUM_CODE_PATTERN.sub(  # the 2 of 'mg/m2' is part of the unit, not a code
        lambda m: m.group() if re.fullmatch(r"(?:kg|mg|g|ug|mcg|m)?2|m3", m.group(), re.I) else blank(m), t)


# Units of measure: a base unit plus any number of 'per ...' parts, so 'mL', 'mL/h' and 'mL/min/1.73 m2' are three dimensions and
# 'mL/h', 'mL per hour', '每小时…mL' are one. Letter case counts: '45 MG patients' (myasthenia gravis), '34 MM' (multiple
# myeloma), '12 HR+' (hormone receptor) and 'MS' are no units. Left out on purpose: single 'm' (metre / month), 's', 'M' and 'K',
# 'mol/L' written as 'M', dB, Hz, J, lines of therapy; every dosage form shares one dimension (粒 / 片 / 支 have no fixed English
# counterpart), and so do U and IU.
_VD_UNITS: tuple[tuple[str, str], ...] = (
    ("pg", r"pg|(?i:picograms?)|皮克"), ("ng", r"ng|(?i:nanograms?)|纳克"), ("ug", r"[µμu]g|mcg|(?i:micrograms?)|微克"),
    ("mg", r"mg|(?i:milligrams?)|毫克"), ("kg", r"[kK]g|(?i:kilograms?)|公斤|千克"),
    ("g", r"gm?|(?i:grams?)|克(?!隆|罗|氏|服|拉|雷|林)"),
    ("ul", r"[µμu][Ll]|(?i:microlit(?:er|re)s?)|微升"), ("ml", r"m[Ll]|cc|(?i:millilit(?:er|re)s?)|毫升"),
    ("dl", r"d[Ll]|(?i:decilit(?:er|re)s?)|分升"), ("fl", r"f[Ll]|飞升"),
    ("l", r"L(?!-)|(?i:lit(?:er|re)s?)|升(?!高|至|级|压|温|糖|为|到|降|幅|白|主)"),
    ("mmhg", r"mm\s?Hg|毫米汞柱"), ("cmh2o", r"cmaq|厘米水柱"), ("kpa", r"kPa|千帕"),
    ("nm", r"nm|纳米"), ("um", r"[µμu]m|微米"), ("mm", r"mm|(?i:millimet(?:er|re)s?)|毫米"),
    ("cm", r"cm|(?i:centimet(?:er|re)s?)|厘米"), ("metre", r"(?i:met(?:er|re)s?)|米(?!诺|氮|格|托|力|索|非|那|库)"),
    ("cm2", r"sqcm|平方厘米"), ("m2", r"m\s?[²2]|(?i:square\s+met(?:er|re)s?)|平方米"),
    ("pmol", r"pmol|皮摩尔?"), ("nmol", r"nmol|纳摩尔?"), ("umol", r"[µμu]mol|微摩尔?"), ("mmol", r"mmol|毫摩尔?"), ("mol", r"mol|摩尔"),
    ("meq", r"mEq|毫当量"), ("mosm", r"mOsm|毫渗(?:透摩尔|量)?"),
    ("uiu", r"[µμu]I?U|微(?:国际)?单位"), ("miu", r"mI?U|毫(?:国际)?单位"),
    ("iu", r"IU|U(?![.\-])|(?i:international\s+units?)|国际单位"),
    ("unit", r"(?i:units?)|个?单位"),  # units of insulin or enzyme, but also '2 units on the scale' and '2 units of red cells'
    ("kcal", r"[kK]cal|千卡|大卡"), ("kj", r"kJ|千焦"),
    ("cgy", r"cGy|厘戈瑞?"), ("gy", r"Gy|戈瑞?"), ("mbq", r"MBq|兆贝(?:克勒?尔?)?"), ("gbq", r"GBq|吉贝(?:克勒?尔?)?"), ("mci", r"mCi|毫居里?"),
    ("celsius", r"°\s?C|℃|摄氏度"), ("ms", r"ms|msec|(?i:milliseconds?)|毫秒"), ("second", r"(?i:seconds?|secs?)|秒"),
    ("e12", r"tentwelve"), ("e9", r"tennine"), ("e6", r"tensix"), ("e3", r"tenthree"),
    ("copies", r"(?i:copies|copy)|拷贝"), ("cfu", r"CFU|菌落形成单位"),
    ("form", r"(?i:capsules?|caps?|caplets?|tablets?|tabs?|pills?|vials?|ampou?les?|ampules?|bottles?|bags?|sachets?|syringes?|pens?|"
             r"patch(?:es)?|drops?|puffs?|actuations?|suppositor(?:y|ies))|胶囊|粒(?!细|子|酶|径)|片(?!段|面|区|状|剂)|"
             r"支(?!持|架|气|付|出|原|撑)|瓶(?!颈)|袋(?!鼠)|安瓿|滴(?!度|注|定)|贴(?!剂|片)|揿|喷(?!射|雾|嚏)|枚|丸"))
_VD_PER: tuple[tuple[str, str], ...] = (
    ("hour", r"h|hrs?|(?i:hours?)|小时"), ("minute", r"min|(?i:minutes?)|分钟|分(?!升|米|之|别)"), ("second", r"s|sec|(?i:seconds?)|秒"),
    ("day", r"d|(?i:days?)|天|日"), ("week", r"wk|(?i:weeks?)|周(?!期)"), ("month", r"(?i:months?)|个?月"), ("year", r"yr|(?i:years?)|年"),
    ("kg", r"[kK]g|(?i:kilograms?)|公斤|千克"), ("m2", r"m\s?[²2]|(?i:square\s+met(?:er|re)s?)|平方米"),
    ("ul", r"[µμu][Ll]|(?i:microlit(?:er|re)s?)|微升|cumm"), ("ml", r"m[Ll]|(?i:millilit(?:er|re)s?)|毫升"),
    ("dl", r"d[Ll]|(?i:decilit(?:er|re)s?)|分升"), ("l", r"[Ll]|(?i:lit(?:er|re)s?)|升"),
    ("mg", r"mg|毫克"), ("mmol", r"mmol|毫摩尔?"), ("g", r"g|(?i:grams?)|克"))
_VD_END = r"(?:(?<=[^\x00-\x7f])|(?![A-Za-z0-9]))"  # a Latin unit must end here; a Chinese one may run on
_VD_UNIT_RE = re.compile(r"[\s-]*(?:" + "|".join(rf"(?P<U_{d}>(?:{p}))" for d, p in _VD_UNITS) + ")" + _VD_END)
_VD_PER_ALT = "|".join(rf"(?P<P_{d}>(?:{p}))" for d, p in _VD_PER)
_VD_BODY = r"(?:\s*(?:of\s+)?(?:body\s*-?\s*weight|body\s+surface(?:\s+area)?|体重|体表面积))?"
_VD_PER_AFTER = re.compile(rf"\s*(?:/|per\b|每|an?\s+(?=hour|minute|day|week)|[·⋅]\s*(?=1\.73))\s*(?P<n>\d+(?:\.\d+)?)?\s*(?:{_VD_PER_ALT}){_VD_END}"
                           rf"{_VD_BODY}(?!\s*¤?\d+\s*次)")  # '5 mg每日1次' is a schedule, no '5 mg/日'
_VD_PER_BEFORE = re.compile(rf"每\s*(?P<n>\d+(?:\.\d+)?)?\s*(?:{_VD_PER_ALT}){_VD_END}{_VD_BODY}[^\d¤，,。；;、每次]{{0,8}}$")
_VD_PER_ADVERB = re.compile(r"\s*(?:(?P<P_hour>hourly)|(?P<P_day>daily)|(?P<P_week>weekly))\b", re.I)
_VD_BARE_PER_UL = re.compile(rf"\s*(?:(?:\w+\s+)?cells?|个?\s*(?:细胞)?)?\s*(?:/|per\s+|每)\s*(?:{dict(_VD_PER)['ul']}){_VD_END}")  # '1500/µL', '350 cells/mm3'
_VD_TIME_PER = frozenset({"day", "week", "month", "year"})  # often left to the schedule: '5 mg daily' = '每日一次，每次5 mg'
_VD_TEN_POWER = re.compile(r"\s*[×xX*]\s*10\s*[\^(（]?\s*(12|9|6|3|¹²|⁹|⁶|³)\s*[)）]?(?=\s*(?:/|per\b|每|个|cells?))")
_VD_TEN_NAMES = {"12": "tentwelve", "¹²": "tentwelve", "9": "tennine", "⁹": "tennine", "6": "tensix", "⁶": "tensix", "3": "tenthree", "³": "tenthree"}
_VD_EXPONENT_PER = re.compile(r"(?:(?<=[A-Za-zµμ])|(?<=-1))\s*[·⋅.]?\s*(kg|m|h|hr|min|d|day|s|L|dL|mL)\s*-\s*([12])(?!\d)")  # 'mg kg-1', 'mL·h-1', 'mg·m-2'
_VD_ATTACHED = re.compile(r"(?<=\d)(?=(?:[µμu]?[gLlm]|mcg|mm\s?Hg|cmaq|kPa|[pn]g|n?mol|[µμum]mol|[cn]m|f[Ll]|d[Ll]|mEq|mOsm|[mµμu]?I?U|kcal|kJ|c?Gy|[MG]Bq|mCi|"
                          r"ms|msec|bpm|h|hrs?|min|d|sqcm|m2)(?![A-Za-z0-9]))")


def _vd_measure(before: str, after: str, zh: bool, base: str | None = None, pos: int = 0) -> str | None:
    """Dimension of a number followed by a unit of measure: 'ml', 'ml/hour', 'ml/1.73m2/minute' (parts in fixed order)."""
    if base is None:
        if _VD_BARE_PER_UL.match(after):
            return "cells/ul"
        m = _VD_UNIT_RE.match(after)
        if not m:
            return None
        base, pos = m.lastgroup[2:], m.end()
    per = set()
    while m := _VD_PER_AFTER.match(after, pos):
        kind = m.lastgroup[2:]
        if not (m.group("n") and kind in ("hour", "minute", "second", *_VD_TIME_PER)):  # 'per 8 hours' is an interval
            per.add((m.group("n") or "") + kind)
        pos = m.end()
    if not zh and not per & _VD_TIME_PER and (m := _VD_PER_ADVERB.match(after, pos)):
        per.add(m.lastgroup[2:])
    while zh and (m := _VD_PER_BEFORE.search(before)):
        kind = m.lastgroup[2:]
        if not (m.group("n") and kind in ("hour", "minute", "second", *_VD_TIME_PER)):
            per.add((m.group("n") or "") + kind)
        before = before[:m.start()]
    return "/".join((base, *sorted(per)))


_VD_HOUR_ABBR = r"(?-i:hrs?|h)\b(?!\s?\+|-(?:positive|negative)\b)"
_VD_ADJ = (r"(?:(?!(?:of|in|with|among|per|from|who|that|had|have|has|and|or|to|for|were|was|at|by|on|the|weeks?|months?|days?|"
           r"years?|events?|cycles?|doses?|"
           # '41 completed all visits', '12 had two infusions': a verb or determiner in between, the number counts persons
           r"all|any|both|each|every|no|some|their|its|his|her|this|these|those|is|are|been|did|completed|received|missed|"
           r"attended|required|needed|underwent|took|experienced|developed|reported|suffered|showed|reached)\b)"
           r"[A-Za-z][A-Za-z-]*\s+){0,3}?")
_VD_PEOPLE = (r"(?:patients?|participants?|subjects?|people|persons?|individuals?|women|men|children|adults|volunteers?|infants?)"
              r"\b(?!-|\s+(?:visits?|events?|episodes?)\b)")
_VD_OCC = (r"(?:events?|episodes?|flares?|exacerbations?|relapses?|attacks?|bleeds?|deaths?|doses|infusions?|injections?|"
           r"administrations?|visits?|beats?|breaths?|hospitali[sz]ations?|occasions?)\b")
_VD_TIME_ADJ = r"(?:(?:calendar|consecutive|additional|further|more|full|treatment|study|successive)\s+)?"
_VD_OF_PEOPLE = rf"of\s+(?:the\s+|all\s+)?(?:{_VD_NUM})\s+{_VD_ADJ}{_VD_PEOPLE}"
_VD_ZH_EVENT = (r"(?:(?!患者|受试者|参与者|病人|志愿者)[^\d，,。；;、的]){0,6}(?:事件|反应|发作|复发|加重|出血|死亡)"
                r"(?!\s*的?\s*(?:患者|受试者|参与者|病人|者))")  # '12例复发患者' counts persons
_VD_EN_AFTER = tuple((re.compile(rf"[\s-]*(?:{p})", re.I), d) for p, d in (
    (r"%|percent(?:age)?\b|per\s+cent\b", "pct"), (r"bpm\b", "occ/minute"),
    (r"(?:patient|person|participant|subject)s?[- ](?:years?|months?)\b", "py"),
    (r"times\s+(?:daily|(?:a|per|each)\s+(?:day|week)|weekly)\b", "rate"),
    (r"(?:-fold|fold|times\s+(?:higher|greater|lower|as|more|the))\b", "fold"),
    (r"years?[- ](?:of\s+age|old)\b", "age"), (r"months?[- ](?:of\s+age|old)\b", "age"),
    (rf"{_VD_TIME_ADJ}weeks?\b|wks?\b", "week"), (rf"{_VD_TIME_ADJ}months?\b|(?-i:mos?)\b", "month"),
    (rf"{_VD_TIME_ADJ}days?\b", "day"), (rf"{_VD_TIME_ADJ}years?\b|yrs?\b", "year"),
    (rf"hours?\b|{_VD_HOUR_ABBR}", "hour"), (r"minutes?\b|min\b", "minute"),
    (r"(?:treatment\s+|dosing\s+|induction\s+|chemotherapy\s+)?cycles?\b|courses?\b", "cycle"),
    (r"points?\b", "point"), (rf"{_VD_ADJ}(?:sites?|cent(?:er|re)s?|countries|hospitals?)\b", "site"),
    (rf"(?:out\s+)?{_VD_OF_PEOPLE}|{_VD_ADJ}{_VD_PEOPLE}", "person"), (rf"{_VD_ADJ}{_VD_OCC}", "occ"), (r"times\b", "occ")))
_VD_ZH_AFTER = tuple((re.compile(rf"\s*(?:多|余)?\s*(?:{p})", re.I), d) for p, d in (
    (r"%|个百分点", "pct"), (r"bpm\b", "occ/minute"), (r"(?:人|患者|受试者)[- ]?(?:年|月)(?!龄)", "py"),
    (r"倍", "fold"), (r"周岁|岁|个?月龄|个月大", "age"), (r"次\s*/\s*(?:日|天|周)", "rate"),
    # 第12周期间 / 12周期间 = during week(s) 12, not a treatment cycle (周期); 周期间隔 stays a cycle interval
    (r"周(?!期(?!间(?!隔)))", "week"), (r"个\s*月", "month"), (r"月(?!\s*\d)", "month"), (r"天|日(?!常)", "day"), (r"年", "year"),
    (rf"小时|{_VD_HOUR_ABBR}", "hour"), (r"分钟|min\b", "minute"),
    (r"个?\s*(?:治疗|给药|诱导|化疗)?\s*(?:周期|疗程)", "cycle"),
    (r"分(?!钟|之|别|组|析|期|级|层|布|为)", "point"), (r"级", "grade"), (r"期(?!间)", "phase"),
    (r"(?:个|家|所)\s*(?:研究)?(?:中心|医院|国家|地区)", "site"),
    (rf"例次|人次|起|次|项\s*{_VD_ZH_EVENT}|例\s*{_VD_ZH_EVENT}", "occ"),
    (r"(?:例|名|位)[^\d，,。；;、]{0,8}?(?:患者|受试者|参与者|病人|志愿者|女性|男性|儿童|成人)|名|位|人(?!群|类|体|员)", "person"),
    (r"例", "count")))
_VD_EN_BEFORE = tuple((re.compile(rf"\b{w}s?\s+(?:{_VD_NUM}\s*(?:,|and|or|to|through|-|/)\s*)*$", re.I), w)
                      for w in ("week", "month", "day", "year", "cycle", "grade", "phase"))  # 'weeks 4, 8 and 12'
_VD_N_EQ = re.compile(r"\b[nN]\s*=\s*$")
_VD_EN_AGE = re.compile(r"\b(?:aged?|ages)\b[^.;\d]{0,24}(?:\d+(?:\.\d+)?\s*(?:years?\s*)?(?:to|and|-|,)\s*)?$", re.I)
_VD_ZH_AGE = re.compile(r"年龄[^，,。；;\d]{0,8}$")
_VD_EN_EVERY = re.compile(r"\bevery\s+$", re.I)
_VD_ZH_EVERY = re.compile(r"每\s*(?:隔)?\s*$")
_VD_ZH_RATE = re.compile(r"(?:每\s*(?:日|天|周)|(?:¤1|1)\s*(?:日|天))\s*(?:给药|服用|口服|注射)?\s*$")
_VD_PAREN = re.compile(r"\s*[\(（\[][^()（）\[\]]{0,24}[\)）\]]")
_VD_SEP_EN = re.compile(r"\s*(?:,\s*and|,\s*or|,|-|~|/|to|and|or|versus|vs\.?|through)\s*(?:[<>≤≥=]\s*)?", re.I)
_VD_SEP_ZH = re.compile(r"\s*(?:,|、|-|~|/|至|到|和|与|或|及|vs\.?|对比|对)\s*(?:[<>≤≥=]\s*)?", re.I)
_VD_CI = re.compile(
    rf"(?:(?P<lvl>{_VD_NUM})\s*%\s*)?(?:[a-z-]+\s+)?(?:CIs?\b|CrI\b|confidence\s+intervals?|credible\s+intervals?|"
    r"的?\s*置信区间|的?\s*可信区间|的?\s*置信限)(?:\s*[\(（]\s*CI\s*[\)）])?")
_VD_SIGNED_CI = re.compile(rf"(?<![\d.])-\s?{_VD_NUM}\s*%?\s*(?:-|to|,|，)\s*-?\s*\d")
_VD_CI_BOUNDS = re.compile(
    rf"[^\d.;；。]{{0,14}}?(?:{_VD_NUM}\s*%?\s*[\(（]\s*)?(?P<lo>{_VD_NUM})\s*(?:%|个月|months?|周|weeks?)?\s*"
    rf"(?:-|~|to|至|到|,|，|、)\s*-?\s*(?P<hi>{_VD_NUM})", re.I)
_VD_RATIO_STATS = tuple((d, re.compile(rf"{p}(?P<gap>[^\d.;；。]{{0,40}}?)(?P<v>{_VD_NUM})(?!\s*%)")) for d, p in (
    ("HR", r"(?:\bHRs?\b|(?i:hazard\s+ratios?)|风险比|危险比)"), ("OR", r"(?:\bORs?\b|(?i:odds\s+ratios?)|比值比|优势比)"),
    ("RR", r"(?:\bRRs?\b|(?i:risk\s+ratios?|relative\s+risks?|rate\s+ratios?)|相对危险度|相对风险|率比)")))
_VD_OTHER_STAT = re.compile(r"(?<![A-Za-z])(?:[Pp](?![A-Za-z])|HR|OR|RR)|(?i:ratio|risk\b)|风险|比值比|优势比|率比")
_VD_P = re.compile(
    r"(?<![A-Za-z-])[Pp](?:[- ]?values?)?\s*值?\s*(?:均|was|were|of|is|为|是|for\s+[a-z -]{1,30}?|,|:|：|=|<|>|≤|≥|小于|大于|等于|\s)*"
    rf"(?P<v>{_VD_NUM})(?!\s*%)")


def _vd_num(s: str) -> Decimal:
    return Decimal(s.replace(",", "")).normalize()


def _dimension_values(text: str, zh: bool) -> list[_DimValue]:
    """Every number of one side with the dimension it is explicitly written with (None when it carries none)."""
    t = _vd_normalize(text, zh)
    role: dict[int, str] = {}  # position of a number -> statistical role, which takes precedence over its unit
    masked = t
    for m in _VD_CI.finditer(t):
        if m.group("lvl"):
            role[m.start("lvl")] = "ci_level"
        masked = masked[:m.start()] + " " * (m.end() - m.start()) + masked[m.end():]
        b = _VD_CI_BOUNDS.match(t, m.end())
        if b and _vd_num(b.group("lo")) != _vd_num(b.group("hi")):
            role[b.start("lo")], role[b.start("hi")] = "ci_lo", "ci_hi"
    for d, rx in _VD_RATIO_STATS:
        for m in rx.finditer(masked):
            if not _VD_OTHER_STAT.search(m.group("gap")):  # '风险比的P值为0.03': the value belongs to P
                role.setdefault(m.start("v"), d)
    for m in _VD_P.finditer(masked):
        role.setdefault(m.start("v"), "p")

    nums = list(re.finditer(rf"(?P<weak>¤1)|{_VD_NUM}", t))
    dims: list[str | None] = []
    for m in nums:
        before, after = t[max(0, m.start() - 60):m.start()], t[m.end():m.end() + 80]
        if m.start() in role:
            dims.append(role[m.start()])
            continue
        if zh and (re.match(r"\s*年(?!龄)", after) and re.fullmatch(r"(?:19|20)\d\d", m.group())
                   or re.match(r"\s*月\s*(?:\d|份|底|初|末)", after)
                   or re.search(r"\d\s*年\s*$", before) and re.match(r"\s*月", after)
                   or re.search(r"\d\s*月\s*$", before) and re.match(r"\s*日", after)):
            dims.append("date")
            continue
        table = _VD_ZH_AFTER if zh else _VD_EN_AFTER
        dim = _vd_measure(before, after, zh)
        if dim is None:
            dim, end = next(((d, hit.end()) for rx, d in table if (hit := rx.match(after))), (None, 0))
            if dim == "occ":  # '72 beats per minute' / '每分钟72次', '3 doses per day' / '每日3次'
                per = _vd_measure(before, after, zh, "occ", end).split("/")[1:]
                dim = f"occ/{per[0]}" if per and per[0] in ("hour", "minute") else "rate" if per and per[0] in _VD_TIME_PER else dim
        if dim is None and (paren := _VD_PAREN.match(after)):  # '12 (27%) patients'
            dim = next((d for rx, d in table if d in ("person", "occ", "count") and rx.match(after[paren.end():])), None)
        if dim in ("week", "month", "day", "year") and (_VD_ZH_EVERY if zh else _VD_EN_EVERY).search(before):
            dim = "q" + dim
        elif zh and dim == "occ" and _VD_ZH_RATE.search(before):
            dim = "rate"
        elif zh and dim is None and _VD_ZH_AGE.search(before):
            dim = "age"
        elif not zh and dim in ("year", None) and _VD_EN_AGE.search(before):
            dim = "age"
        elif not zh and dim is None:
            dim = next((d for rx, d in _VD_EN_BEFORE if rx.search(before)), None)
        if dim is None and _VD_N_EQ.search(before):
            dim = "count"
        dims.append(dim)
    # '6, 9 and 12 months' / '12至24周': a number without a unit of its own takes the one of the next in the list
    sep = _VD_SEP_ZH if zh else _VD_SEP_EN
    for i in range(len(nums) - 2, -1, -1):
        if dims[i] is None and dims[i + 1] is not None and dims[i + 1] not in _VD_STAT \
                and sep.fullmatch(t[nums[i].end():nums[i + 1].start()]):
            dims[i] = dims[i + 1]
    return [_DimValue(Decimal(1) if m.group("weak") else _vd_num(m.group()), d, bool(m.group("weak"))) for m, d in zip(nums, dims)]


# 'M of N persons' in its usual word orders. Anything digit-free may stand between the two numbers (a verb, an adverbial,
# a relative clause), a unit after either number may not: 'Of 45 patients, 12 weeks after ...' is no part and total.
_VD_ZH_CL = r"(?:例次?|名|位|人(?!年|次|群|类|体|员))"
_VD_ZH_IN = r"(?:(?<!其)中(?!位|心|国|度|性|断|期|等|枢|止|重)|里)"
_VD_NOT_UNIT = (r"(?![\s-]*(?:%|percent|per\s+cent|(?:[µμmn]?g|mcg|kg|m[Ll]|IU|h|hrs?)\b|(?:\w+\s+)?(?:weeks?|months?|days?|years?|hours?|"
                r"minutes?|cycles?|doses?|times|points?|events?|episodes?|fold)\b|to\s+\d|[-~/]\s*\d|(?:out\s+)?of\b))")
_VD_EN_TOTAL = rf"(?P<b>{_VD_NUM}){_VD_NOT_UNIT}"
_VD_EN_PART = rf"(?P<a>{_VD_NUM}){_VD_NOT_UNIT}"
_VD_EN_PART_OF = (
    # 'M of N', 'M patients (27%) of the N', 'M out of N'
    re.compile(rf"(?P<a>{_VD_NUM})(?:\s*(?:{_VD_ADJ}{_VD_PEOPLE}))?\s*(?:[\(\[][^()\[\]]{{0,16}}[\)\]]\s*)?(?:out\s+)?of\s+"
               rf"(?:a\s+total\s+of\s+)?(?:the\s+|all\s+)?(?P<b>{_VD_NUM})(?!\s*(?:%|mg|weeks?|months?|days?|years?))", re.I),
    # 'Of N patients who ..., M had', 'Among the N enrolled, M'
    re.compile(rf"\b(?:of|among|amongst|in|from|within)\s+(?:a\s+total\s+of\s+)?(?:the\s+|all\s+|these\s+|those\s+)*(?:first\s+)?"
               rf"{_VD_EN_TOTAL}[^\d.;]{{1,110}}?{_VD_EN_PART}", re.I),
    # 'N were enrolled, of whom M', 'N patients took part. Of these, M', 'N patients, including M'
    re.compile(rf"{_VD_EN_TOTAL}[^\d;]{{1,110}}?\b(?:(?:of|among|amongst|from)\s+(?:whom|which|these|those|them)|including)\b"
               rf"[^\d.;]{{0,50}}?{_VD_EN_PART}", re.I),
    # 'M responded out of N', 'M recovered among the N treated'
    re.compile(rf"{_VD_EN_PART}[^\d.;]{{1,60}}?\b(?:out\s+of|among|amongst|(?:group|cohort|total|sample|population)\s+of)\s+"
               rf"(?:a\s+total\s+of\s+)?(?:the\s+|all\s+)?{_VD_EN_TOTAL}", re.I))
_VD_EN_NEXT_PART = re.compile(rf"[^\d.;]{{1,60}}?(?:\([^()]{{0,24}}\)[^\d.;]{{0,60}}?)?(?<![\d.])(?P<a>{_VD_NUM}){_VD_NOT_UNIT}", re.I)
_VD_ZH_COUNT_A = rf"(?P<a>{_VD_NUM})\s*(?:[\(（][^()（）]{{0,16}}[\)）]\s*)?{_VD_ZH_CL}"
_VD_ZH_COUNT_B = rf"(?P<b>{_VD_NUM})\s*{_VD_ZH_CL}"
_VD_ZH_PART_OF = (
    re.compile(rf"{_VD_ZH_COUNT_B}(?P<pre>[^\d，,。；;]{{0,30}}?){_VD_ZH_IN}(?P<gap>[^\d。；;]{{0,40}}?){_VD_ZH_COUNT_A}"),  # b例…中…a例
    re.compile(rf"{_VD_ZH_COUNT_B}(?P<pre>[^\d；;]{{0,60}}?)(?:其中|包括|包含)(?P<gap>[^\d。；;]{{0,40}}?){_VD_ZH_COUNT_A}"))  # b例…，其中a例
_VD_TOTAL_WORD = re.compile(r"共(?!同|存|识|病|价)|总(?!体|生存|缓解|剂量|有效|反应|应答)|全部|合计|累计")
_VD_ZH_TOTAL_WORD_BETWEEN = re.compile(  # x例…共y例
    rf"(?P<x>{_VD_NUM})\s*(?:[\(（][^()（）]{{0,16}}[\)）]\s*)?{_VD_ZH_CL}(?P<gap>[^\d。；;]{{0,40}}?(?:{_VD_TOTAL_WORD.pattern})"
    rf"[^\d，,。；;]{{0,12}}?)(?P<y>{_VD_NUM})\s*{_VD_ZH_CL}")
_VD_ZH_LIMITED = re.compile(rf"{_VD_ZH_IN}|其中|包括|包含")
_VD_PAREN_TOTAL = re.compile(rf"[（(]\s*(?:{_VD_TOTAL_WORD.pattern})")
# wording under which 'b例…中…a例' need not mean 'a out of b': '12例来自队列中的45例', '12例患者中…，另45例…'
_VD_ZH_BELONGS = re.compile(r"来自|属于|源自|占")
_VD_ZH_OPEN_PRE = re.compile(r"队列|全组|该组|总体")
_VD_ZH_OPEN_GAP = re.compile(r"另|其余|其他|其它|剩余|来自|属于|占|对照|相比|同期")
_VD_SLASH_LABEL = re.compile(r"[A-Za-z\u4e00-\u9fff]\s*/\s*[A-Za-z\u4e00-\u9fff]+[^\d/。；;]{0,10}$")  # '男/女 45/12': a list, no part and total
_VD_ZH_BARE = re.compile(rf"{_VD_ZH_COUNT_B}[^\d。；;]{{0,40}}?[，,](?P<gap>[^\d。；;]{{0,24}}?){_VD_ZH_COUNT_A}")  # b例…，a例…
_VD_SLASH = re.compile(rf"(?P<a>{_VD_NUM})\s*(?:{_VD_ZH_CL})?\s*/\s*(?P<b>{_VD_NUM})(?!\s*(?:级|期|%|mm))")


def _count_ratios(text: str, zh: bool) -> tuple[set[tuple[Decimal, Decimal]], set[tuple[Decimal, Decimal]]]:
    """(part, total) pairs of one side: (clearly written, possible readings)."""
    t = _vd_normalize(text, zh)
    if not zh:  # 'Of 45 patients, twelve improved'
        t = _NUMWORD_RUN_RE.sub(lambda m: next(iter(v)) if len(v := spelled_out_numbers(m.group()) - {"1", "0"}) == 1 else m.group(), t)

    def pair(m: re.Match[str]) -> tuple[Decimal, Decimal]:
        return _vd_num(m.group("a")), _vd_num(m.group("b"))

    clear = {pair(m) for m in _VD_SLASH.finditer(t) if not _VD_SLASH_LABEL.search(t[max(0, m.start() - 30):m.start()])}
    possible: set[tuple[Decimal, Decimal]] = set()
    # every number is tried as a start: finditer would skip a pair that shares a number with the one before
    starts = [m.start() for m in re.finditer(_VD_NUM, t)]
    if not zh:
        for k, rx in enumerate(_VD_EN_PART_OF):
            for m in (rx.finditer(t) if k == 1 else filter(None, (rx.match(t, p) for p in starts))):
                clear.add(pair(m))
                if k in (1, 2):  # 'Of 45 patients, 12 improved and 5 worsened': later numbers may be parts of the same total
                    pos = m.end()
                    while n := _VD_EN_NEXT_PART.match(t, pos):
                        possible.add((_vd_num(n.group("a")), _vd_num(m.group("b"))))
                        pos = n.end()
        return clear, possible - clear
    # 共 / 合计 / 总计 names the total ('12例缓解，共45例') or just sums up a part ('45例患者中，共12例缓解', '45例入组，共12例缓解').
    # The larger number is taken as the total, so this wording by itself never accuses, except the tight '45例改善（共12例）' (review).
    for m in filter(None, (_VD_ZH_TOTAL_WORD_BETWEEN.match(t, p) for p in starts)):
        x, y, gap = _vd_num(m.group("x")), _vd_num(m.group("y")), m.group("gap")
        limited, paren = _VD_ZH_LIMITED.search(gap), _VD_PAREN_TOTAL.search(gap)
        if x > y:
            if paren and not limited and not re.search("[，,]", gap):
                possible.add((x, y))
            else:
                clear.add((y, x))
        elif paren or not limited:
            clear.add((x, y))
    for k, rx in enumerate((*_VD_ZH_PART_OF, _VD_ZH_BARE)):
        for m in filter(None, (rx.match(t, p) for p in starts)):
            if pair(m)[::-1] in clear:
                continue  # '12例患者中观察到缓解（共45例）': 45 is the total, not a part
            if k < 2 and _VD_ZH_BELONGS.search(m.group("pre")) and pair(m)[1] < pair(m)[0]:
                clear.add(pair(m)[::-1])  # '12例来自队列中的45例': the first number is the part
                continue
            gap = m.group("gap")
            unsure = k == 2 or _VD_TOTAL_WORD.search(gap) or _VD_ZH_OPEN_GAP.search(gap) or _VD_ZH_OPEN_PRE.search(m.group("pre"))
            (possible if unsure else clear).add(pair(m))
    return clear, possible - clear


def _audit_count_ratios(pair: AlignedPair, s_all: list[_DimValue], t_all: list[_DimValue]) -> tuple[int, list[Finding]]:
    """'M of N' rendered as 'N of M'. HARD_FAIL only when both sides write the pair clearly and each number stands once as a
    count; several groups, repeated 其中 or a percentage that contradicts the pair leave the reading open: held for review."""
    s_clear, s_maybe = _count_ratios(pair.src_text, zh=False)
    t_clear, t_maybe = _count_ratios(pair.tgt_text, zh=True)
    counts = [Counter(x.val for x in xs if x.dim in (None, "person", "count", "occ")) for xs in (s_all, t_all)]
    src = _vd_normalize(pair.src_text, zh=False)
    certain, doubtful = [], []
    for a, b in sorted(s_clear | s_maybe):
        if not a < b or (b, a) in s_clear or (a, b) in t_clear | t_maybe or (b, a) not in t_clear | t_maybe:
            continue
        pct = re.search(rf"(?<![\d.]){a:f}\s*(?:{_VD_ADJ}{_VD_PEOPLE}\s*)?[\(\[]\s*(\d+(?:\.\d+)?)\s*%", src)
        clear = (a, b) in s_clear and (b, a) in t_clear and all(c[a] <= 1 and c[b] <= 1 for c in counts) \
            and pair.tgt_text.count("其中") <= 1 and not (pct and abs(100 * a / b - Decimal(pct.group(1))) > Decimal("1.5"))
        (certain if clear else doubtful).append((a, b))

    def show(xs) -> str:
        return "pairs=" + "; ".join(f"{a:f}/{b:f}" for a, b in xs[:8])

    findings = []
    if certain:
        findings.append(Finding(pair.seg_id, "RATIO_INVERTED", SEVERITY_HARD_FAIL,
                                "Part and total of a count are exchanged in the translation.", show(certain)))
    elif doubtful:
        findings.append(Finding(pair.seg_id, "RATIO_INVERTED", SEVERITY_WARN,
                                "Part and total of a count may be exchanged in the translation. Held for human review.",
                                show(doubtful), requires_review=True))
    return int(bool(s_clear)), findings


def _vd_in_base_units(x: _DimValue) -> tuple[Fraction, tuple] | None:
    """(value, kind) with every part of the unit reduced to one scale: 60 mL/h and 1 mL/min come out equal."""
    value, kind = Fraction(x.val), []
    for k, part in enumerate((x.dim or "").removeprefix("q").split("/")):
        number, name = re.match(r"([\d.]*)(.*)", part).groups()
        scale = next((i for i, sc in enumerate(_VD_SCALES) if name in sc), None)
        if k == 0 and scale is None:
            return None
        factor = Fraction(number or 1) * (Fraction(_VD_SCALES[scale][name]) if scale is not None else 1)
        value = value * factor if k == 0 else value / factor
        kind.append((k > 0, name if scale is None else scale))
    return value, ((x.dim or "").startswith("q"), *sorted(kind, key=str))


def _vd_equivalent(a: _DimValue, b: _DimValue) -> bool:
    """2 weeks = 14 days, 12 months = 1 year, 1 L = 1000 mL, 60 mL/h = 1 mL/min, every 2 weeks = every 14 days."""
    return a.dim != b.dim and (x := _vd_in_base_units(a)) is not None and x == _vd_in_base_units(b)


def _vd_without_time(dim: str) -> str:
    return "/".join(p for i, p in enumerate(dim.split("/")) if i == 0 or p not in _VD_TIME_PER)


def _vd_compatible(a: str, b: str) -> bool:
    return frozenset((a, b)) in _VD_COMPAT or _vd_without_time(a) == _vd_without_time(b)


def _vd_cancel(src: list[_DimValue], tgt: list[_DimValue], same) -> tuple[list[_DimValue], list[_DimValue]]:
    left, rest = [], list(tgt)
    for a in src:
        hit = next((i for i, b in enumerate(rest) if same(a, b)), None)
        if hit is None:
            left.append(a)
        else:
            rest.pop(hit)
    return left, rest


def _vd_reach(edges: dict[str, set[str]], start: str, goal: str) -> bool:
    seen, todo = set(), [start]
    while todo:
        x = todo.pop()
        if x == goal:
            return True
        if x not in seen:
            seen.add(x)
            todo += edges.get(x, ())
    return False


def _audit_value_dimensions(pair: AlignedPair) -> tuple[int, list[Finding]]:
    s_all, t_all = _dimension_values(pair.src_text, zh=False), _dimension_values(pair.tgt_text, zh=True)
    ratio_claims, findings = _audit_count_ratios(pair, s_all, t_all)
    # 例 counts persons or events: take the source's reading when it has only one of the two
    kinds = {x.dim for x in s_all} & {"person", "occ"}
    if len(kinds) == 1:
        kind = next(iter(kinds))
        s_all, t_all = ([_DimValue(x.val, kind, x.weak) if x.dim == "count" else x for x in xs] for xs in (s_all, t_all))
    s, t = [x for x in s_all if x.dim], [x for x in t_all if x.dim]
    if not s:
        return ratio_claims, findings
    s_free, t_free = {x.val for x in s_all if not x.dim}, {x.val for x in t_all if not x.dim}
    s, t = _vd_cancel(s, t, lambda a, b: a.val == b.val and a.dim == b.dim)
    s, t = _vd_cancel(s, t, _vd_equivalent)
    s_dims: dict[Decimal, set[str]] = defaultdict(set)
    t_dims: dict[Decimal, set[str]] = defaultdict(set)
    for xs, dims in ((s, s_dims), (t, t_dims)):
        for x in xs:
            if not x.weak:
                dims[x.val].add(x.dim)
    moved = {v: (s_dims[v], t_dims[v]) for v in sorted(s_dims) if v in t_dims}
    edges: dict[str, set[str]] = defaultdict(set)
    for ds, dt in moved.values():
        for a in ds:
            edges[a] |= dt - {a}
    loose = defaultdict(set, {k: set(v) for k, v in edges.items()})  # an undecided 例 may stand for either
    for k in ("person", "occ"):
        loose[k].add("count")
        loose["count"].add(k)
    certain, doubtful = [], []
    for v, (ds, dt) in moved.items():
        explained = v in s_free or v in t_free  # the same number also stands somewhere without a readable dimension
        for a in sorted(ds):
            for b in sorted(dt - {a}):
                compatible = _vd_compatible(a, b)
                if _vd_reach(edges, b, a):
                    (certain if len(ds) == len(dt) == 1 and not explained else doubtful).append((v, a, b))
                elif not compatible and _vd_reach(loose, b, a):
                    doubtful.append((v, a, b))
                elif not compatible and not {a, b} & (_VD_STAT | _VD_CASUAL) and not explained:
                    doubtful.append((v, a, b))
    sure: dict[str, set[str]] = defaultdict(set)  # HARD_FAIL only for a cycle in which every step is certain
    for _, a, b in certain:
        sure[a].add(b)
    hard = [x for x in certain if _vd_reach(sure, x[2], x[1])]
    if {d for x in hard for d in x[1:]} == {"ci_lo", "ci_hi"} and _VD_SIGNED_CI.search(_vd_normalize(pair.src_text, zh=False)):
        hard = []  # bounds are read without their sign: '-1.9 to -1.1' and '1.1 to 1.9 lower' are the same interval
    if all(_vd_without_time(a) == _vd_without_time(b) for _, a, b in hard):
        hard = []  # only 'mg' against 'mg daily' and the like: wording, held for review
    doubtful += [x for x in certain if x not in hard]

    def show(xs) -> str:
        return "moved=" + "; ".join(f"{v:f}:{a}->{b}" for v, a, b in xs[:8])

    if hard:
        findings.append(Finding(pair.seg_id, "VALUE_DIMENSION_SWAP", SEVERITY_HARD_FAIL,
                                "Numbers traded their units / roles in the translation (e.g. a percentage and a duration).",
                                show(hard)))
    elif doubtful:
        findings.append(Finding(pair.seg_id, "VALUE_DIMENSION_UNVERIFIED", SEVERITY_WARN,
                                "A number carries another unit / role than in the source. Held for human review.",
                                show(doubtful), requires_review=True))
    return 1, findings


V053_RULES = {"VALUE_DIMENSION_SWAP": SEVERITY_HARD_FAIL, "RATIO_INVERTED": "HARD_FAIL (certain) / WARN (unclear)",
              "VALUE_DIMENSION_UNVERIFIED": SEVERITY_WARN}


def run_audit_gate(
    aligned_pairs: list[AlignedPair],
    glossary_terms: list[GlossaryTerm],
    provenance: ProvenanceBundle,
    doc_text: str | None = None,
) -> AuditReport:
    """Run all deterministic per-segment and document-level consistency audit checks. doc_text: the whole source document when
    aligned_pairs hold only a part of it; it is read for the meaning of abbreviations and nothing else."""
    doc_text = doc_text or "\n\n".join(p.src_text for p in aligned_pairs)
    per_seg_findings: dict[str, list[Finding]] = {}
    per_seg_claims: dict[str, int] = {}
    term_usage_by_id: dict[str, list[tuple[str, bool]]] = defaultdict(list)
    term_lookup: dict[str, GlossaryTerm] = {t.id: t for t in glossary_terms}

    for pair in aligned_pairs:
        c_num, f_num = _audit_numbers(pair)
        c_unit, f_unit = _audit_units(pair)
        c_glo, f_glo, matched_terms = _audit_glossary(pair, glossary_terms, doc_text)
        c_abb, f_abb = _audit_abbrev_sense(pair, glossary_terms, doc_text)
        c_glo, f_glo = c_glo + c_abb, f_glo + f_abb
        c_mod, f_mod = _audit_modals(pair)
        c_log, f_log = _audit_clinical_logic(pair)
        c_arm, f_arm = _audit_arm_binding(pair, glossary_terms)
        c_inn, f_inn = _audit_drug_inn(pair, glossary_terms)
        c_inn2, f_inn2 = _audit_drug_inn_unlisted(pair, glossary_terms)
        c_inn, f_inn = c_inn + c_inn2, f_inn + f_inn2
        c_v05, f_v05 = _audit_v05_hard_rules(pair)
        c_v051, f_v051 = _audit_v051_rules(pair)
        c_v053, f_v053 = _audit_value_dimensions(pair)
        c_v05, f_v05 = c_v05 + c_v051 + c_v053, f_v05 + f_v051 + f_v053

        per_seg_findings[pair.seg_id] = f_num + f_unit + f_glo + f_mod + f_log + f_arm + f_inn + f_v05
        per_seg_claims[pair.seg_id] = c_num + c_unit + c_glo + c_mod + c_log + c_arm + c_inn + c_v05

        for term in matched_terms:
            # Consistency is about the Chinese rendering: a kept acronym ('PFS') does not prove the
            # paragraph used the same Chinese term as the others.
            used_preferred = any(z and z in pair.tgt_text for z in (term.zh_preferred,) + term.zh_accepted)
            term_usage_by_id[term.id].append((pair.seg_id, used_preferred))

    # Document-level cross-segment terminology consistency check
    for term_id, occurrences in term_usage_by_id.items():
        if len(occurrences) < 2:
            continue
        has_pref = any(flag for _, flag in occurrences)
        has_non_pref = any(not flag for _, flag in occurrences)
        if has_pref and has_non_pref:
            term = term_lookup[term_id]
            for seg_id, used_pref in occurrences:
                if not used_pref:
                    per_seg_findings[seg_id].append(
                        Finding(
                            seg_id=seg_id,
                            rule="DOC_TERM_CONSISTENCY",
                            severity=SEVERITY_WARN,
                            message=(
                                f"Cross-segment terminology drift for '{term.en}': other paragraphs use "
                                f"'{term.zh_preferred}', but this paragraph omits it."
                            ),
                            evidence=f"term_id={term.id} | preferred={term.zh_preferred}",
                        )
                    )

    seg_audits: list[SegmentAudit] = []
    total_claims = 0
    total_hard = 0
    total_warn = 0

    for pair in aligned_pairs:
        findings = per_seg_findings[pair.seg_id]
        claims = per_seg_claims[pair.seg_id]
        total_claims += claims

        seg_hard = sum(1 for f in findings if f.severity == SEVERITY_HARD_FAIL)
        seg_warn = sum(1 for f in findings if f.severity == SEVERITY_WARN)
        total_hard += seg_hard
        total_warn += seg_warn

        if seg_hard > 0:
            seg_status = SEVERITY_HARD_FAIL
        elif seg_warn > 0:
            seg_status = SEVERITY_WARN
        else:
            seg_status = "PASS"

        seg_audits.append(
            SegmentAudit(
                seg_id=pair.seg_id,
                src_text=pair.src_text,
                tgt_text=pair.tgt_text,
                status=seg_status,
                claims_checked=claims,
                findings=findings,
            )
        )

    if total_hard > 0:
        overall = SEVERITY_HARD_FAIL
    elif total_warn > 0:
        overall = SEVERITY_WARN
    else:
        overall = "PASS"

    return AuditReport(
        status=overall,
        total_segments=len(seg_audits),
        total_claims_checked=total_claims,
        hard_fail_count=total_hard,
        warn_count=total_warn,
        provenance=provenance,
        segments=seg_audits,
    )
