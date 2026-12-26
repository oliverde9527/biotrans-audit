# Invariants

Rules that every change to this repository must keep true, whether a person or an AI coding agent makes it. They are the public part of the project's working rules; the internal rules about task cards and reviews are not published.

## The gate

- **No model calls inside the gate.** `src/biotrans_audit/gate.py` is plain rules. The same source, translation, glossary and settings must give the same findings.
- **Every finding names its rule and its evidence.** A finding without the matched text from source and translation is a bug.
- **Fail closed.** When alignment fails (a paragraph is missing, extra or empty) the whole document is refused. A paragraph is never released because a check could not run.
- **`PASS` means "no rule fired", not "correct".** Documents, reports and messages must not say otherwise.
- **Fix the class, not the sentence.** A rule change must cover the kind of sentence that exposed the problem and come with tests for look-alikes that must stay quiet. A patch that only makes one probe sentence pass is not accepted.
- **Do not loosen a check to reduce alarms.** Number, quote and anchor checks are relaxed only with a test that shows the old behaviour was wrong.
- **Known misses stay visible.** A miss that is not fixed is kept as an expected-failure test, not deleted. The six expected failures in the test run are such cases.

## Evaluation data

- **Hold-out data is refused without a grant.** `src/biotrans_audit/split_guard.py` is the only entry point; it logs each access. Tests use made-up sets.
- **Nothing is tuned on diagnostic or hold-out sets.** Glossary, rules and prompts change only on development data. Results of the validation run on 25 December 2026 were not used to change them.
- **A locked run is not edited.** After a run starts, gate, glossary, prompts and scoring plan stay as locked; a change is a new version.
- **Splits are by trial family.** No family and no identifier may appear in two splits. This is an identifier-level check and is described as such.

## Reporting

- **Counts carry their denominator and their set.** Development numbers are labelled "development set / diagnostic", the validation run "validation set / diagnostic; machine flags, no human judgment".
- **No accuracy, error rate or catch rate is reported.** None can be derived without human review, and there has been none.
- **Fingerprints are not signatures.** The SHA-256 values show whether an input changed. They do not make this a compliance tool.

## This repository

- **It is generated.** The public tree is exported from a private working repository by a script with an allowlist, then scanned for secrets, local paths, protected set names and licence labels. It is not edited by hand; changes are made upstream and exported again. That is why the history here is one commit per release.
- **No source documents, translations or evaluation lists are published**, public or not. `RELEASE_MANIFEST.json` lists every file with its hash.
- **Tests that need a withheld file are skipped and say which file.** They are not rewritten to pass without it.
