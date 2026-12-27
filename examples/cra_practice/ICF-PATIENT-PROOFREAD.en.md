# Patient-facing material: four translation errors (practice sample)

**What this is.** Four made-up English sentences of the kind found in consent forms, dosing cards and emergency cards, each with a Chinese translation that reads smoothly and is wrong, and a corrected version. Readers of these documents are trial participants, not clinicians, so a smooth wrong sentence is not caught by the reader.

**What it is not.** Every sentence and number is made up. Nothing here comes from a real consent form, site, patient or trial, and this is not clinical monitoring or source data verification.

| # | Document | English (made up) | Smooth but wrong | What went wrong | Corrected |
| --- | --- | --- | --- | --- | --- |
| 1 | Consent form, right to withdraw | You may withdraw from this study at any time without giving a reason, and your decision will not affect your regular medical care. | 您可在研究期间申请退出，需说明原因，退出后不会影响您的常规医疗。 | "without giving a reason" became "a reason is required", and "at any time" became "may apply during the study". This changes the participant's right to withdraw freely. | 您可随时退出本研究且无须说明理由，您的决定不会影响您的常规医疗照护。 |
| 2 | Dosing card | Take 2 tablets (100 mg total) by mouth once daily with food; do not crush or chew. | 每日口服 2 次，每次 100 mg，随餐服用，请勿咀嚼。 | Once daily became twice daily, so the daily dose doubles; "do not crush" was dropped, which matters for a modified-release tablet. | 每日一次，随餐口服 2 片（共 100 mg）；请勿压碎或咀嚼。 |
| 3 | Consent form, contraception | Female participants of childbearing potential must use highly effective contraception during treatment and for at least 6 months after the last dose. | 育龄期女性受试者在治疗期间及末次给药后 6 周内须采取有效避孕措施。 | "at least 6 months" became "within 6 weeks", and "highly effective" became "effective". The contraception period is far too short. | 育龄期女性受试者在治疗期间及末次给药后至少 6 个月内，必须采取高效避孕措施。 |
| 4 | Emergency card | Report any hospitalization or severe symptoms to your study doctor immediately (within 24 hours) using the 24-hour site contact number below. | 如出现住院或严重症状，请在下次常规随访时告知研究医生，或拨打下方研究中心电话。 | "immediately (within 24 hours)" became "at your next routine visit". The site may learn late of a possible serious adverse event. | 如出现任何住院或严重症状，请立即（24 小时内）拨打下方研究中心 24 小时联系电话告知研究医生。 |

## What this repository's rule gate says about them

Run on 27 December 2026 with gate v0.5.4 and glossary core_v0.5. The gate was built for abstracts and registry results, not for patient material.

| # | Wrong version | Corrected version |
| --- | --- | --- |
| 1 | PASS: **missed** | PASS |
| 2 | PASS: **missed** | PASS |
| 3 | WARN, `VALUE_DIMENSION_UNVERIFIED` | PASS |
| 4 | HARD_FAIL, `NUMERIC_CONSERVATION` | PASS |

It stops one of the four, holds one for a person and lets two through. In sentence 2 every number of the source is still present (2 and 100 mg), so the number rule sees nothing; sentence 1 has no number and no glossary term. Four sentences written for this page are not a measurement; they show why this kind of material still needs a person to read it.

## A reading order for the reviewer

1. Rights first: voluntary participation, withdrawal at any time without a reason or penalty, confidentiality, compensation for injury.
2. Then numbers: dose, unit, how often, time windows ("at least"), and comparison signs.
3. Then what the site filled in: site name, investigator, 24-hour phone number, ethics committee contact, version and date, against the site's expected document list.
4. Write each finding down with the source sentence, where it is, the proposed fix and whether it was closed.
