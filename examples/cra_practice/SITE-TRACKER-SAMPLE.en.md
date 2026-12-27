# Site readiness and reconciliation tracker: practice sample

**What this is.** A small rule-based checker (`tools/site_tracker/tracker.py`, Python standard library only) and five made-up sites. It practises the desk checks of an in-house or trainee CRA: expected documents, system access, missing vendor data, and open safety and data items.

**What it is not.** All data are made up. There is no real site, patient or trial here, and this is not clinical monitoring or source data verification. The thresholds (30 days, 14 days, 5 items) and the escalation wording are invented for practice; they come from no sponsor's or CRO's SOP.

## Rules

| Area | RED | YELLOW |
| --- | --- | --- |
| Expected documents | missing, incomplete or expired | expires within 30 days (the expiry day itself counts as 0 days left) |
| System access | staff who left still hold access (anything other than revoked) | active staff still waiting for access |
| Vendor data (ECG, lab, e-diary) | 5 or more missing records in total | 1 to 4 missing |
| Safety and data items | an SAE not reconciled between the safety database and the EDC | queries open more than 14 days; open protocol deviations |

A status the checker does not know (for example `Missing` with a capital letter) raises an error. It is not read as "no finding".

## Output for the five made-up sites

This is what the code prints for the reference date 2026-12-27; it was pasted in, not written by hand.

As of `2026-12-27` | Sites: `5` | RED alerts: `6` | YELLOW alerts: `5` | Clean sites: `SYNTH-SITE-001`

| Site | Level | Category | Code | Finding | Next Action / Escalation |
| --- | :---: | --- | --- | --- | --- |
| SYNTH-SITE-002 | 🔴 RED | EDL | `DOC_EXPIRED` | GCP_CERT expired 17d ago (2026-12-10) | Immediate site follow-up & eTMF/EDL update; notify RCRA/CTM |
| SYNTH-SITE-002 | 🔴 RED | EDL | `DOC_MISSING` | SITE_ICF is missing | Follow up with CRC/Site; escalate to RCRA if overdue >5 business days |
| SYNTH-SITE-002 | 🔴 RED | ACCESS | `DEPARTED_ACCESS_NOT_REVOKED` | Departed Sub-I still has EDC access (granted) | Submit urgent revocation ticket immediately & document in eTMF |
| SYNTH-SITE-003 | 🟡 YELLOW | EDL | `DOC_EXPIRING_SOON` | LAB_CERT expires in 19d (2027-01-15) | Send proactive renewal reminder to CRC |
| SYNTH-SITE-003 | 🟡 YELLOW | ACCESS | `ACTIVE_ACCESS_PENDING` | Active CRC awaiting IWRS access | Verify training completion & follow up with IT/vendor helpdesk |
| SYNTH-SITE-003 | 🔴 RED | VENDOR_DATA | `MISSING_VENDOR_DATA` | Missing vendor records: ECG=3, Lab=2 | Reconcile vendor tracker with EDC; perform RCA if recurring at same site |
| SYNTH-SITE-003 | 🟡 YELLOW | DATA_RECON | `QUERIES_AGING_GT14D` | 6 open CRF queries aging >14 days | Send prioritized query list to CRC; flag to On-Site/Remote CRA |
| SYNTH-SITE-004 | 🔴 RED | SAFETY_RECON | `SAE_UNRECONCILED` | 1 SAE(s) unreconciled between Safety DB and EDC | Priority safety reconciliation with Pharmacovigilance & RCRA/CTM |
| SYNTH-SITE-004 | 🟡 YELLOW | DATA_RECON | `OPEN_DEVIATIONS` | 2 open protocol deviation(s) pending RCA/CAPA | Confirm deviation log completeness & escalate recurring pattern to CTM |
| SYNTH-SITE-005 | 🔴 RED | EDL | `DOC_INCOMPLETE` | GCP_CERT is incomplete | Follow up with CRC/Site; escalate to RCRA if overdue >5 business days |
| SYNTH-SITE-005 | 🟡 YELLOW | VENDOR_DATA | `MISSING_VENDOR_DATA` | Missing vendor records: e-Diary=2 | Reconcile vendor tracker with EDC; perform RCA if recurring at same site |

## Run it

```bash
python -m pytest -v tests/test_site_tracker.py
```

Six tests: the five-site case, the expiry boundaries (yesterday, today, day 30, day 31), the vendor threshold (4 against 5), departed staff with pending access, refusal of unknown statuses, and the alert counts.
