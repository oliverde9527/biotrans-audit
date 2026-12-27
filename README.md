# BioTrans-Audit

English | [中文](README.zh-CN.md)

[![tests](https://github.com/oliverde9527/biotrans-audit/actions/workflows/ci.yml/badge.svg)](https://github.com/oliverde9527/biotrans-audit/actions/workflows/ci.yml)
![license](https://img.shields.io/badge/license-GPL--3.0-blue)
![python](https://img.shields.io/badge/python-3.10%2B-blue)
![gate](https://img.shields.io/badge/gate-rule--based%2C%20no%20model%20calls-lightgrey)

**A rule-based check for English → Chinese translations of clinical-trial text.** It finds the errors that read smoothly: a swapped number, a changed unit, a lost "not". Paragraphs it cannot trust are held back, and every finding names the rule and the evidence.

It runs locally, makes no model calls, and gives the same result for the same input.

## What it catches

Made-up sentences. Every Chinese sentence below reads well; four are wrong.

| English | Chinese | What changed | Result | Rule |
|---|---|---|---|---|
| The ORR was 60% in the treatment group and 20% in the control group. | 治疗组的客观缓解率为60%，对照组为20%。 | nothing | ✅ `PASS` | – |
| The ORR was 60% in the treatment group and 20% in the control group. | 治疗组的客观缓解率为**20%**，对照组为**60%**。 | arms swapped | ⛔ `HARD_FAIL` | `ARM_VALUE_SWAP` |
| Patients received 5.4 mg/kg Q3W. | 患者每3周接受 5.4 **mg/m2** 给药。 | unit changed | ⛔ `HARD_FAIL` | `DOSING_UNIT_CONSERVATION`, `VALUE_DIMENSION_UNVERIFIED` |
| The hazard ratio was 0.68. | 风险比为**0.86**。 | digits swapped | ⛔ `HARD_FAIL` | `NUMERIC_CONSERVATION` |
| The difference was not statistically significant. | 差异**具有**统计学意义。 | negation lost | ⛔ `HARD_FAIL` | `CLINICAL_LOGIC_NEGATION` |

`PASS` means no rule fired. It does not mean the translation is correct.

## How it works

```mermaid
flowchart LR
    A["English source<br/>paragraph anchors"] --> B["Local model<br/>+ controlled glossary"]
    B --> C{"Aligned<br/>one to one?"}
    C -- no --> X["Document refused"]
    C -- yes --> D["Rule gate"]
    D --> H["HARD_FAIL<br/>quarantined"]
    D --> W["WARN<br/>held for a person"]
    D --> P["PASS<br/>released"]
    H --> R["Report with<br/>SHA-256 fingerprints"]
    W --> R
    P --> R
```

The gate checks numbers, units and dosing schedules, which arm a value belongs to, negation and statistical qualifiers, the direction of comparisons, and controlled terms.

## Results so far

All figures are machine flags. Nobody judged the translations, so none of these is an accuracy or an error rate.

| What was run | Result |
|---|---|
| One locked run on a validation set (gate v0.5.4, a 9B local model) | 529 documents, 3,261 paragraphs: 141 `HARD_FAIL`, 341 `WARN`, 2,779 `PASS`; 0 documents failed to process. Passed paragraphs were not spot-checked. |
| Blind test of the number rules: made-up sentences written by an AI model that had not seen the rules | missed 1 of 6, then 2 of 8 after a fix. The gate still leaks. |
| Agreement of two AI reviewers on "is there a critical error" (development set) | Cohen's kappa 0.57 on 60 units, below the 0.60 set beforehand, so formal scoring was paused. |
| Behind this repository, not published: values extracted by a language model from 181 trial families and traced back to their source by script; no person checked them one by one (development set) | 18,116 values: 16,882 located, 189 derived, 784 pending, 261 rejected. "Located" means the number was found at the cited place, not that population, time point and denominator were checked. |
| Three attempts to reduce translation errors, on 32 self-selected development-set paragraphs, judged by models only | None met the standard set beforehand; the current prompt stays. [Comparison table](docs/PLAN-C-RESULTS.en.md) |

## Try it

Python 3.10 or newer. No model and no data download.

```bash
python -m pip install -e . pytest
python walkthrough.py     # nine made-up sentences, from the finding back to the rule
python -m pytest -q       # 596 passed, 73 skipped, 6 expected failures, 0 failed (27 December 2026)
```

To translate and check your own file, run a local OpenAI-compatible server (LM Studio or llama.cpp) with a model from `models/profiles.yaml`:

```bash
python -m biotrans_audit.cli --input your_text.txt --profile index-translate-9b
```

## Where to look

| If you care about | Look at |
|---|---|
| The rules and how they are tested | [`src/biotrans_audit/gate.py`](src/biotrans_audit/gate.py), [`tests/test_gate_v053.py`](tests/test_gate_v053.py) (known misses are kept in as expected failures) |
| Tracing one finding to its rule and glossary entry | [`WALKTHROUGH.md`](WALKTHROUGH.md) |
| Evaluation design: sampling, adjudication, stratified estimates | [`protocols/evaluation_protocol_v1.md`](protocols/evaluation_protocol_v1.md), [`src/biotrans_audit/stats.py`](src/biotrans_audit/stats.py) |
| Keeping evaluation data from being read by accident | [`src/biotrans_audit/split_guard.py`](src/biotrans_audit/split_guard.py), [`INVARIANTS.md`](INVARIANTS.md) |
| Controlled terminology | [`glossary/core_v0.5.yaml`](glossary/core_v0.5.yaml) |
| A registry record turned into a reading page with every number anchored | [`examples/`](examples/) (one ClinicalTrials.gov record, data as processed on 17 December 2026, excerpted and translated under that site's terms; written by an AI model, not by this program) |
| Clinical-operations practice on made-up data | [`examples/cra_practice/`](examples/cra_practice/): four translation errors in patient-facing material, two of which the gate misses, and a small site document and reconciliation checker. Neither is clinical monitoring. |

## Limits

- **No human review.** No bilingual reviewer has judged any translation.
- **No formal evaluation.** The validation set was run once as a diagnostic. The pre-registered evaluation has not been run and the hold-out set stays sealed, because without human reviewers no error rate can be obtained.
- **Gate v0.5.4 is a candidate.** Of the two AI models asked to sign off, one agreed with conditions; the other rejected two earlier drafts and was not sent the final one. The project lead decided to proceed for that one diagnostic.
- **Known gaps.** Two numbers of the same kind can trade places unnoticed (a response rate and a disease control rate). Unknown units, wrong clinical inference and an abbreviation used in the wrong sense are often missed.
- **Scope.** English → Chinese only; trial abstracts and registry results. No drug-label text was in the runs above.
- **Not a compliance tool.** The SHA-256 values show whether inputs changed. They are not electronic signatures.

## About this repository

It is generated from a private working repository by an allowlist export, so each release is one commit. Source documents, model translations, evaluation sets and internal records are not here: publisher abstracts are copyrighted, and publishing evaluation lists would spoil them. `RELEASE_MANIFEST.json` lists every file with its hash.

The rules, tests and documents were written with AI coding agents under one project lead.

License: GPL-3.0-only for the main body; MIT for the small tools under `tools/` and `scripts/` and for `walkthrough.py`. See [`REUSE.toml`](REUSE.toml). Releases up to 27 December 2026 (commit `fa12743`) were published under Apache-2.0.
