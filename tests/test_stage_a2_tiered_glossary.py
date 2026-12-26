"""Stage A2 tests: two-tier glossary v0.3 (A_GATE vs B_PROMPT_ONLY), exclude_context, and zero-leakage provenance."""

from __future__ import annotations

from pathlib import Path

import pytest

from biotrans_audit.corpus_validator import validate_corpus_and_glossary
from biotrans_audit.glossary import TIER_A_GATE, TIER_B_PROMPT_ONLY, load_glossary, match_terms_in_text

ROOT = Path(__file__).resolve().parents[1]
GLOSSARY_V03 = ROOT / "glossary" / "core_v0.3.yaml"
MANIFEST_PATH = ROOT / "corpus" / "manifest.yaml"


def test_glossary_v03_scale_and_tier_split() -> None:
    terms = load_glossary(GLOSSARY_V03)
    tier_a = [t for t in terms if t.tier_level == TIER_A_GATE]
    tier_b = [t for t in terms if t.tier_level == TIER_B_PROMPT_ONLY]

    assert len(terms) >= 450
    assert len(tier_a) >= 125
    assert len(tier_b) >= 320


def test_gate_only_filter_excludes_tier_b_prompt_terms() -> None:
    terms = load_glossary(GLOSSARY_V03)
    text = "Patients with non-small-cell lung cancer received pembrolizumab monotherapy; ORR was 45.0%."

    all_matched = match_terms_in_text(text, terms, gate_only=False)
    gate_matched = match_terms_in_text(text, terms, gate_only=True)

    all_en = {t.en for t in all_matched}
    gate_en = {t.en for t in gate_matched}

    assert "pembrolizumab" in all_en
    assert "pembrolizumab" not in gate_en
    assert "ORR" in gate_en


def test_exclude_context_suppresses_hr_and_pr_in_breast_cancer_stratification() -> None:
    terms = load_glossary(GLOSSARY_V03)
    bc_text = "Randomization was stratified by hormone receptor (HR) status (ER and/or PgR positive vs ER and PR negative)."

    matched_ids = {t.id for t in match_terms_in_text(bc_text, terms, gate_only=False)}
    assert "END-017" not in matched_ids  # HR = hazard ratio suppressed!
    assert "END-009" not in matched_ids  # PR = partial response suppressed!
    assert "CLD-BIO-001" in matched_ids  # hormone receptor matched!


@pytest.mark.slow
def test_glossary_v03_passes_corpus_validator() -> None:
    summary = validate_corpus_and_glossary(MANIFEST_PATH, GLOSSARY_V03, repo_root=ROOT)
    assert summary.ok is True, f"Validator errors: {summary.errors}"
