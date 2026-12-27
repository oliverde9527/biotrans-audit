# Changelog

What changed for a reader of this repository: gate rules, glossary, evaluation protocol, public tests. Dates are 2026.
Nothing here is a statement about translation quality; no person has reviewed the translations.

## Unreleased

### Licence change (27 December)

- Licence changed from Apache-2.0 to GPL-3.0-only for the main body and MIT for the small tools and scripts. Releases up to commit `fa12743` remain available under Apache-2.0.

### Results page and practice samples (27 December)

- New: `docs/PLAN-C-RESULTS.en.md` and `.zh.md`, three attempts to reduce translation errors. None met the standard set beforehand. Development set, judged by models only.
- New: `examples/cra_practice/`, two practice samples on made-up data, and `tools/site_tracker/` with its tests.
- Front pages rewritten to be shorter.

### Gate v0.5.4 and glossary v0.5 (25 December): candidates, not final

- Fixed: the glossary used to force one meaning on abbreviations that have several ("OS" in an eye study became "overall survival"). A meaning spelled out in the document now comes first; where the meaning stays open, the prompt no longer forces a rendering.
- New: a translation that uses the wrong meaning is held for review (`ABBREV_SENSE_MISMATCH`, a warning, never `HARD_FAIL`).
- This did not reach our own bar in three blind rounds of made-up texts written by a reviewing AI model. When the full name is written out in a sentence rather than in brackets, the mistake often still passes.
- Fixed: the correct rendering of "neoadjuvant therapy" (新辅助治疗) was always `HARD_FAIL`, because it contains the forbidden 辅助治疗.

### Gate v0.5.3 (24 December): candidate, replaced by v0.5.4

- New: two numbers that trade units or meaning ("12% at 6 weeks" → "6% at 12 weeks"), or a numerator and denominator that trade places, are `HARD_FAIL`. A change that is one-way or ambiguous is held for review.
- Still missed: two numbers of the same kind trading places, and some number formats and units the rules do not know. Known misses stay in `tests/test_gate_v053.py` as expected failures.

### Gate v0.5 to v0.5.2 (21–22 December): candidates, replaced later

- v0.5: the comparison sign on a number must be kept; event counts must not become patient counts; "not reached" and "not estimable" must be kept; person-time denominators must be kept; required caveats such as "interpret with caution" must be kept.
- v0.5.1: confidence levels other than 95% must be kept; "one-sided" and "two-sided" must not be flipped or dropped; a placebo-to-drug switch arm must not be shortened to "placebo group".
- v0.5.2: negated comparisons ("no more than 2") are read by sentence type in both languages; numbers inside biomarker names are no longer treated as results.

### Glossary v0.4 (21 December)

- 536 terms, up from 478. All 58 additions are prompt hints only; the 127 terms the gate enforces are the same number as in v0.3.

### Public tests

- Added one test file for each gate step: `test_gate_v051.py`, `test_gate_v052.py`, `test_gate_v053.py`.
- Tests that need files not published here are skipped and name the missing file.

## 0.4.0 (15 December)

- Scoring refuses to give a result while any document or review is missing, and reports agreement between two reviewers.
- Glossary v0.3: separate entries for BICR and BIRC; false matches for "PD" and "SD" removed.
- File paths in reports are relative to the repository.
- Apache-2.0 licence added.

## 0.3.0 (14 December)

- Gate v0.3.1: negation and modal verbs, values swapped between study arms, and numbers added in the translation.
- Two-level glossary v0.3: terms the gate enforces, and terms used only as prompt hints.
- Evaluation protocol v1 written down before any formal run; amended on 14 and 15 December, also before any run. It has not been carried out.
- Hold-out guard: evaluation data cannot be read without an explicit grant.

## 0.1.0 (11 December)

- First version: paragraph alignment, checks on numbers, units and terms, SHA-256 fingerprints, HTML report.
