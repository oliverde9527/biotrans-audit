# BioTrans-Audit

English | [中文](README.zh-CN.md)

[![tests](https://github.com/oliverde9527/biotrans-audit/actions/workflows/ci.yml/badge.svg)](https://github.com/oliverde9527/biotrans-audit/actions/workflows/ci.yml)
![license](https://img.shields.io/badge/license-Apache--2.0-blue)
![python](https://img.shields.io/badge/python-3.10%2B-blue)
![gate](https://img.shields.io/badge/gate-rule--based%2C%20no%20model%20calls-lightgrey)

A local, rule-based gate that checks English → Chinese translations of clinical-trial and drug-label text, and holds back the paragraphs it cannot trust.

## What it catches

Five made-up sentence pairs, run through the gate exactly as in [Try it](#try-it-no-model-and-no-data-download). The first translation is faithful; each of the others has one thing changed.

| English source | Chinese translation | What changed | Gate result | Rule that fired |
|---|---|---|---|---|
| The ORR was 60% in the treatment group and 20% in the control group. | 治疗组的客观缓解率为60%，对照组为20%。 | nothing | ✅ `PASS` | – |
| The ORR was 60% in the treatment group and 20% in the control group. | 治疗组的客观缓解率为**20%**，对照组为**60%**。 | arms swapped | ⛔ `HARD_FAIL` | `ARM_VALUE_SWAP` |
| Patients received 5.4 mg/kg Q3W. | 患者每3周接受 5.4 **mg/m2** 给药。 | unit changed | ⛔ `HARD_FAIL` | `DOSING_UNIT_CONSERVATION`, `VALUE_DIMENSION_UNVERIFIED` |
| The hazard ratio was 0.68. | 风险比为**0.86**。 | digits swapped | ⛔ `HARD_FAIL` | `NUMERIC_CONSERVATION` |
| The difference was not statistically significant. | 差异**具有**统计学意义。 | negation lost | ⛔ `HARD_FAIL` | `CLINICAL_LOGIC_NEGATION` |

All five Chinese sentences read smoothly. `PASS` means no rule fired, not that the translation is correct; what the gate still misses is listed under [Limits](#limits).

## The problem

A bad clinical translation rarely looks bad. It reads smoothly while one unit, one number or one "not" has changed. A reader who only sees the Chinese cannot tell, and asking a second model to judge adds another opinion, not a check that can be repeated. This project tests what plain, repeatable rules can catch before a person reads the text.

## How it works

```mermaid
flowchart TD
    A["English source (.txt)<br/>split into paragraphs with fixed anchors P001, P002, ..."] --> B["Local translation model"]
    G["Controlled glossary<br/>EN term → preferred / forbidden ZH"] --> B
    B --> C{"Alignment check"}
    C -- "a paragraph is missing, extra or empty" --> X["Whole document refused"]
    C -- "aligned" --> D["Rule gate, paragraph by paragraph<br/>numbers · units and schedules · values tied to the right arm<br/>negation and statistical qualifiers · comparison direction · controlled terms"]
    D --> H["HARD_FAIL<br/>quarantined"]
    D --> W["WARN needing review<br/>held for a person to rule on (logged)"]
    D --> P["PASS / minor WARN<br/>released: no rule fired, not 'correct'"]
    H --> R["Report (JSON / HTML)<br/>SHA-256 fingerprints of source, glossary and model settings"]
    W --> R
    P --> R
```

The gate makes no model calls. The same input gives the same result, and every finding names the rule and the evidence.

## What has been measured

Development set / diagnostic, except the row marked as validation. The machine did the flagging; nobody judged the translations.

| What | Result | Read it as |
|---|---|---|
| Three local models plus one control setup, on a computer with 8 GB of GPU memory | 0 failed runs; 15 documents, 184 paragraphs each | the pipeline runs end to end; 12 abstracts and 3 registry results, no drug labels |
| Paragraphs flagged HARD_FAIL (gate v0.5.2, glossary in the prompt) | Index-Translate-9B 5/184, Qwen3.6-35B-A3B 3/184, Qwen4-35B-A3B 1/184 | machine flags, not a model ranking; the same samples were used to find and to fix rule errors |
| One run on the validation set with a locked configuration (gate v0.5.4, glossary v0.5, Index-Translate-9B) | 529 documents, 3,261 paragraphs: 141 HARD_FAIL, 341 WARN, 2,779 PASS; 0 of 529 documents failed to process | validation set / diagnostic; machine flags, no human judgment; passed paragraphs were not spot-checked, so how many errors got through is unknown; 526 abstracts and 3 registry results, no drug labels |
| Two rounds of made-up sentences with swapped numbers, written by a reviewing AI model that had not seen the rules | missed 1 of 6, then 2 of 8 | the gate still leaks; the kind missed in round one was fixed before round two, so the two rounds tested different versions |
| Agreement between two AI reviewers on "is there a critical error" | Cohen's kappa 0.57 on 60 units; the bar set beforehand was 0.60 | below the bar, so formal scoring was paused; this is not human agreement |

## Try it (no model and no data download)

Python 3.10 or newer. Installing fetches a few packages from PyPI; after that the example runs offline. From the repository root:

```bash
python -m pip install -e . pytest
```

Save this as `demo.py`. The sentences are made up; the third column shows what went wrong.

```python
from biotrans_audit.aligner import verify_alignment
from biotrans_audit.gate import run_audit_gate
from biotrans_audit.glossary import load_glossary
from biotrans_audit.provenance import ProvenanceBundle
from biotrans_audit.segmenter import Segment

GLOSSARY = "glossary/core_v0.5.yaml"
CASES = [  # English, Chinese, what was done to the Chinese
    ("The ORR was 60% in the treatment group and 20% in the control group.",
     "治疗组的客观缓解率为60%，对照组为20%。", "faithful"),
    ("The ORR was 60% in the treatment group and 20% in the control group.",
     "治疗组的客观缓解率为20%，对照组为60%。", "arms swapped"),
    ("Patients received 5.4 mg/kg Q3W.", "患者每3周接受 5.4 mg/m2 给药。", "unit changed"),
    ("The hazard ratio was 0.68.", "风险比为0.86。", "digits swapped"),
    ("The difference was not statistically significant.", "差异具有统计学意义。", "negation lost"),
]
source = [Segment(f"P{i:03d}", en) for i, (en, _, _) in enumerate(CASES, 1)]
target = {f"P{i:03d}": zh for i, (_, zh, _) in enumerate(CASES, 1)}
report = run_audit_gate(verify_alignment(source, target), load_glossary(GLOSSARY),
                        ProvenanceBundle.build(GLOSSARY, GLOSSARY, {"model": "none"}))
for seg, (_, _, note) in zip(report.segments, CASES):
    print(f"[{seg.status}] {seg.seg_id} {note}: {', '.join(sorted({f.rule for f in seg.findings})) or '-'}")
```

```bash
python demo.py
```

You should see one `PASS` line for the faithful sentence and four `HARD_FAIL` lines, each naming the rule that fired.

To translate and check your own file you need a local OpenAI-compatible server (LM Studio or llama.cpp) with a model from `models/profiles.yaml` loaded:

```bash
python -m biotrans_audit.cli --input your_text.txt --profile index-translate-9b
```

[`examples/`](examples/) shows a finished reading page and audit page built from one ClinicalTrials.gov record (data as processed on 17 December 2026), excerpted and translated under that site's terms. It was written by an AI model, not by this program.

[`examples/cra_practice/`](examples/cra_practice/) holds two practice samples on made-up data: four translation errors in patient-facing material ([English](examples/cra_practice/ICF-PATIENT-PROOFREAD.en.md), [中文](examples/cra_practice/ICF-PATIENT-PROOFREAD.zh.md)), two of which the rule gate misses, and a small site document and reconciliation checker ([English](examples/cra_practice/SITE-TRACKER-SAMPLE.en.md), [中文](examples/cra_practice/SITE-TRACKER-SAMPLE.zh.md)). Neither is clinical monitoring.

[`WALKTHROUGH.md`](WALKTHROUGH.md) follows nine more made-up sentences from the finding back to the rule and the glossary entry, including two known misses.

## Tests

```bash
python -m pytest -q
```

When this copy was exported (27 December 2026): 590 passed, 73 skipped, 6 expected failures, 0 failed. They cover the gate rules (made-up sentence pairs: faithful, wrong, and look-alikes that must stay quiet), alignment, model adapters against a fake server, batch and resume, the hold-out guard, and the scoring code. Tests that need files not published here are skipped and say which file is missing. The expected failures are gate misses already known; they stay in the suite as such. Passing tests say the code does what was written down, not that a translation is right.

## Limits

- **No human review.** No outside bilingual reviewer has taken part, the checks planned for the project lead were dropped, and there is no independent arbitration.
- **No formal evaluation.** The validation set was run once, on 25 December 2026, as a diagnostic only. The formal evaluation in [`protocols/`](protocols/evaluation_protocol_v1.md) has not been run and the hold-out set stays sealed, because without human reviewers no error rate can be obtained.
- **The gate version here, v0.5.4, is a candidate.** It was locked for the validation diagnostic only. Of the two AI models asked to sign off, one agreed with conditions; the other rejected two earlier drafts and was not sent the final one. The project lead decided to proceed. That decision does not extend to the formal evaluation.
- **Known gaps.** Two numbers of the same kind can trade places unnoticed (say, a response rate and a disease control rate). Units it does not know, wrong clinical inference and awkward paraphrase are outside its rules. An abbreviation used in the wrong sense is often missed when the source never spells it out.
- **English → Chinese only**, built with trial abstracts, registry results and label text in mind. The model runs above contained no label text.
- **It is not a compliance tool.** The SHA-256 values show whether inputs changed. They are not electronic signatures.

## What is not in this repository

Source documents, model translations, the evaluation sets and their lists, and internal work records. Publisher abstracts are copyrighted and cannot be passed on; publishing evaluation lists would spoil them. Names of protected sets inside the code were replaced by neutral labels when this copy was generated. `RELEASE_MANIFEST.json` lists every file with its hash.

## Where to look first

| File | Why |
|---|---|
| `src/biotrans_audit/gate.py` | all gate rules |
| `tests/test_gate_v053.py` | how one rule was tested, including the misses left in |
| `glossary/core_v0.5.yaml` | controlled terms with forbidden renderings |
| `src/biotrans_audit/split_guard.py` | how evaluation data is kept from being read by accident |

This repository is generated from a private working repository by an allowlist export and is not edited by hand, so each release is one commit. The rules every change must keep are in [`INVARIANTS.md`](INVARIANTS.md).

The rules, tests and documents were written with AI coding agents under one project lead.

License: Apache-2.0.
