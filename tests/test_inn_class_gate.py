"""R-09 / EXP01-AUTO-inn: class-level drug-name (INN) checks. All sentences are synthetic; no protected data."""

from __future__ import annotations

from pathlib import Path

import pytest

from biotrans_audit.aligner import AlignedPair
from biotrans_audit.gate import SEVERITY_WARN, _audit_drug_inn, _audit_drug_inn_unlisted
from biotrans_audit.glossary import load_glossary

ROOT = Path(__file__).resolve().parents[1]
TERMS = load_glossary(ROOT / "glossary" / "core_v0.3.yaml")


def _rules(src: str, tgt: str) -> list[str]:
    p = AlignedPair("P1", src, tgt)
    fs = _audit_drug_inn(p, TERMS)[1] + _audit_drug_inn_unlisted(p, TERMS)[1]
    assert all(f.severity == SEVERITY_WARN and f.requires_review for f in fs)
    return [f.rule for f in fs]


# 1. three kinds of error are flagged: phonetic wrong characters, other drug name, omission
@pytest.mark.parametrize("tgt", [
    "患者接受司普奇拜单抗联合化疗。",   # phonetic wrong characters (glossary drug)
    "患者接受帕博利珠单抗联合化疗。",   # replaced by another glossary drug
    "患者接受联合化疗。",               # drug omitted
])
def test_glossary_drug_three_error_kinds(tgt: str) -> None:
    assert "DRUG_INN_MISMATCH" in _rules("Patients received serplulimab plus chemotherapy.", tgt)


@pytest.mark.parametrize("src,tgt", [
    ("Patients received zelfotamab plus chemotherapy.", "患者接受联合化疗。"),          # mAb omitted
    ("Patients received zelfotamab plus chemotherapy.", "患者接受泽福替尼联合化疗。"),  # mAb -> kinase inhibitor
    ("Patients received quarvotinib daily.", "患者每日接受某抑制剂。"),                 # -nib omitted
    ("Patients received lumavorciclib daily.", "患者每日接受卢马替尼。"),               # -ciclib -> -nib
    ("Zelfotamab and tolkamab were given.", "给予泽福单抗。"),                          # two mAbs, one dropped
])
def test_unlisted_drug_omission_or_class_swap_flagged(src: str, tgt: str) -> None:
    assert "DRUG_INN_MISMATCH" in _rules(src, tgt)


# 2. correct renderings are not flagged
@pytest.mark.parametrize("src,tgt", [
    ("Patients received serplulimab plus chemotherapy.", "患者接受斯鲁利单抗联合化疗。"),
    ("Patients received serplulimab plus chemotherapy.", "患者接受斯鲁利单抗（serplulimab，汉斯状）联合化疗。"),
    ("Patients received zelfotamab plus chemotherapy.", "患者接受泽福他单抗联合化疗。"),
    ("Patients received zelfotamab plus chemotherapy.", "患者接受zelfotamab联合化疗。"),
    ("Patients received Zelfotamab plus chemotherapy.", "患者接受泽福他单克隆抗体联合化疗。"),
    ("Patients received quarvotinib daily.", "患者每日接受夸伏替尼。"),
    ("Zelfotamab and tolkamab were given.", "给予泽福单抗和托卡单抗。"),
    ("Serplulimab and zelfotamab were given.", "给予斯鲁利单抗和泽福单抗。"),
    ("The intercept and nucleotide changes were small.", "截距和核苷酸变化很小。"),
])
def test_correct_renderings_not_flagged(src: str, tgt: str) -> None:
    assert _rules(src, tgt) == []


# 3. substitution check does not fire on longer names containing a source drug's Chinese name
def test_substring_of_source_drug_name_not_substitution() -> None:
    src = "Trastuzumab deruxtecan was given."
    p = AlignedPair("P1", src, "给予德曲妥珠单抗。")
    assert _audit_drug_inn_unlisted(p, TERMS)[1] == []
