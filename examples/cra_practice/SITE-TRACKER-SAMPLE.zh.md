# 研究中心准备度与对账追踪：练习样板

**这是什么。** 一个按规则检查的小程序（`tools/site_tracker/tracker.py`，只用 Python 标准库）和五个自编的研究中心。练的是办公室 CRA 或 Trainee CRA 的日常核对：应有文件、系统权限、供应商缺失数据、未结的安全性和数据事项。

**这不是什么。** 数据全部是自编的，没有真实的医院、受试者或试验，也不是临床监查或原始数据核查（SDV）。阈值（30 天、14 天、5 条）和升级措辞是为练习编的，不出自任何申办方或 CRO 的 SOP。

## 规则

| 类别 | 红灯 | 黄灯 |
| --- | --- | --- |
| 应有文件 | 缺失、不完整或已过期 | 30 天内到期（到期当天算剩 0 天） |
| 系统权限 | 已离开的人员权限没有注销（只要不是“已注销”就算） | 在岗人员权限还在等开通 |
| 供应商数据（心电图、化验、电子日记） | 缺失合计 5 条及以上 | 缺 1 到 4 条 |
| 安全性和数据事项 | 安全数据库和 EDC 之间有 SAE 没对上 | 质疑超过 14 天没关；方案偏离没结 |

程序不认识的状态（比如首字母大写的 `Missing`）会报错，不会被当成“没有问题”。

## 五个自编中心的输出

下面是程序以 2026-12-27 为基准日打印的结果，直接贴入，不是手写的。输出本身是英文。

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

## 运行

```bash
python -m pytest -v tests/test_site_tracker.py
```

共 6 个测试：五个中心的整体情况、到期边界（昨天、当天、第 30 天、第 31 天）、供应商阈值（4 条和 5 条）、已离开人员权限待开通、不认识的状态被拒绝、告警计数。
