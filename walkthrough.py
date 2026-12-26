"""Nine made-up sentences through the rule gate: conclusion -> rule -> glossary entry -> original sentence.
九句自编句子过一遍规则门禁：从结论追到规则、词表条目和原句。No model, no download. See WALKTHROUGH.md."""
import re
import sys

from biotrans_audit import gate
from biotrans_audit.aligner import verify_alignment
from biotrans_audit.glossary import load_glossary
from biotrans_audit.provenance import ProvenanceBundle, sha256_file
from biotrans_audit.segmenter import Segment

GLOSSARY = "glossary/core_v0.5.yaml"
CASES = [  # id, English, Chinese, what the Chinese did / 译文做了什么, status expected on v0.5.4
    ("P001", "Median PFS was 9.4 months with the study drug and 6.1 months with placebo.",
     "试验药组中位无进展生存期为9.4个月，安慰剂组为6.1个月。", "faithful / 译对", "PASS"),
    ("P002", "The response rate was 12% at 6 weeks.",
     "第12周时缓解率为6%。", "12% and 6 weeks traded places / 百分数和周数对调", "HARD_FAIL"),
    ("P003", "The difference between the groups was not statistically significant.",
     "两组差异具有统计学意义。", "'not' lost / 漏了“无”", "HARD_FAIL"),
    ("P004", "Patients took 50 mg BID for 28 days.",
     "患者每日一次服用50 mg，连续28天。", "twice daily became once daily / 每日两次变一次", "HARD_FAIL"),
    ("P005", "Any TEAE was reported in 41 patients.",
     "41例患者报告了治疗相关不良事件。", "'during treatment' became 'caused by treatment' / “期间出现”变“相关”", "HARD_FAIL"),
    ("P006", "Blood samples for PD were collected before each dose.",
     "每次给药前采集疾病进展血样。", "KNOWN MISS: PD here is pharmacodynamics / 已知会漏：PD 这里是药效学", "PASS"),
    ("P007", "Blood samples for PD were collected before each dose.",
     "每次给药前采集药效学血样。", "correct; older versions flagged it / 译对，旧版会误报", "PASS"),
    ("P009", "Pharmacodynamics (PD) were studied. Blood samples for PD were collected before each dose.",
     "研究了药效学（PD）。每次给药前采集疾病进展血样。", "PD spelled out, still mistranslated: held for a person / 写明了全称仍译错：转人工", "WARN"),
    ("P008", "The ORR was 30% and the DCR was 70%.",
     "客观缓解率为70%，疾病控制率为30%。","KNOWN MISS: two percentages swapped / 已知会漏：两个百分数对调", "PASS"),
]


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    terms = load_glossary(GLOSSARY)
    by_id = {t.id: t for t in terms}
    version = re.search(r"v\d+(?:\.\d+)+", gate.__doc__ or "")
    print(f"gate {version.group(0) if version else '?'} sha256 {sha256_file(gate.__file__)[:12]} | "
          f"{GLOSSARY} sha256 {sha256_file(GLOSSARY)[:12]}")
    changed = 0
    for seg_id, en, zh, note, expected in CASES:  # one sentence = one document, so sentences cannot affect each other
        pairs = verify_alignment([Segment(seg_id, en)], {seg_id: zh})
        seg = gate.run_audit_gate(pairs, terms, ProvenanceBundle.build(GLOSSARY, GLOSSARY, {"model": "none"})).segments[0]
        changed += seg.status != expected
        print(f"\n[{seg.status}] {seg.seg_id} {note}" + ("" if seg.status == expected else f"  <-- expected {expected}"))
        print(f"  EN {seg.src_text}\n  ZH {seg.tgt_text}")
        for f in seg.findings:
            print(f"  rule {f.rule} ({f.severity}) | {f.evidence}")
            term = by_id.get((re.search(r"term_id=([\w-]+)", f.evidence) or [None, None])[1])
            if term:
                print(f"  glossary {term.id}: {term.en} = {term.zh_preferred}; forbidden: {'、'.join(term.zh_forbidden)}")
    print(f"\n{len(CASES) - changed}/{len(CASES)} as expected for gate v0.5.4")
    return 1 if changed else 0


if __name__ == "__main__":
    sys.exit(main())
