"""Deterministic Site Readiness, EDL, Access & Reconciliation Checker (stdlib-only).

100% synthetic demonstration aligned with In-House / Trainee CRA daily workflows:
- EDL crucial document completeness & expiry triage (expired / <=30d / missing)
- System access revocation check for departed site staff
- Third-party vendor data reconciliation (missing ECG / Lab / e-Diary)
- Open query, protocol deviation, and SAE reconciliation tracking

The thresholds (30 days, 14 days, 5 items) and the escalation wording are made up for practice. They are not taken
from any sponsor's or CRO's SOP. A status the checker does not know raises ValueError: a typo must not read as "no
finding".
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date
from typing import List, Sequence

DOC_STATUSES = ("complete", "missing", "incomplete")
STAFF_STATUSES = ("active", "departed")
ACCESS_STATUSES = ("granted", "pending", "revoked")


def _require(value: str, allowed: Sequence[str], what: str) -> None:
    if value not in allowed:
        raise ValueError(f"unknown {what} {value!r}; expected one of {', '.join(allowed)}")


@dataclass(frozen=True)
class DocumentItem:
    doc_type: str  # e.g., "GCP_CERT", "IRB_APPROVAL", "LAB_CERT", "SITE_ICF"
    status: str    # "complete" | "missing" | "incomplete"
    expiry_date: date | None = None

    def __post_init__(self) -> None:
        _require(self.status, DOC_STATUSES, "document status")


@dataclass(frozen=True)
class StaffAccessItem:
    role: str           # e.g., "Sub-I", "CRC"
    staff_status: str   # "active" | "departed"
    system_name: str    # e.g., "EDC", "eTMF", "IWRS"
    access_status: str  # "granted" | "pending" | "revoked"

    def __post_init__(self) -> None:
        _require(self.staff_status, STAFF_STATUSES, "staff status")
        _require(self.access_status, ACCESS_STATUSES, "access status")


@dataclass(frozen=True)
class SiteRecord:
    site_id: str
    documents: Sequence[DocumentItem]
    staff_access: Sequence[StaffAccessItem]
    missing_ecg: int = 0
    missing_lab: int = 0
    missing_ediary: int = 0
    open_queries_gt14d: int = 0
    unreconciled_sae: int = 0
    open_deviations: int = 0

    def __post_init__(self) -> None:
        for name in ("missing_ecg", "missing_lab", "missing_ediary", "open_queries_gt14d", "unreconciled_sae",
                     "open_deviations"):
            if getattr(self, name) < 0:
                raise ValueError(f"{name} cannot be negative")


@dataclass(frozen=True)
class TrackerAlert:
    site_id: str
    severity: str  # "RED" | "YELLOW"
    category: str  # "EDL" | "ACCESS" | "VENDOR_DATA" | "SAFETY_RECON" | "DATA_RECON"
    code: str
    detail: str
    escalation: str


@dataclass
class TrackerSummary:
    as_of: date
    sites_total: int
    red_count: int
    yellow_count: int
    clean_sites: List[str] = field(default_factory=list)
    alerts: List[TrackerAlert] = field(default_factory=list)


def audit_site_records(
    sites: Sequence[SiteRecord],
    as_of: date,
    expiry_warn_days: int = 30,
) -> TrackerSummary:
    alerts: List[TrackerAlert] = []
    clean_sites: List[str] = []

    for site in sites:
        site_alerts: List[TrackerAlert] = []

        # 1. EDL Crucial Documents
        for doc in site.documents:
            if doc.status in ("missing", "incomplete"):
                site_alerts.append(
                    TrackerAlert(
                        site.site_id, "RED", "EDL", f"DOC_{doc.status.upper()}",
                        f"{doc.doc_type} is {doc.status}",
                        "Follow up with CRC/Site; escalate to RCRA if overdue >5 business days",
                    )
                )
            elif doc.expiry_date is not None:
                days_left = (doc.expiry_date - as_of).days
                if days_left < 0:
                    site_alerts.append(
                        TrackerAlert(
                            site.site_id, "RED", "EDL", "DOC_EXPIRED",
                            f"{doc.doc_type} expired {-days_left}d ago ({doc.expiry_date})",
                            "Immediate site follow-up & eTMF/EDL update; notify RCRA/CTM",
                        )
                    )
                elif days_left <= expiry_warn_days:
                    site_alerts.append(
                        TrackerAlert(
                            site.site_id, "YELLOW", "EDL", "DOC_EXPIRING_SOON",
                            f"{doc.doc_type} expires in {days_left}d ({doc.expiry_date})",
                            "Send proactive renewal reminder to CRC",
                        )
                    )

        # 2. System Access Compliance (departed staff MUST be revoked)
        for st in site.staff_access:
            if st.staff_status == "departed" and st.access_status != "revoked":
                site_alerts.append(
                    TrackerAlert(
                        site.site_id, "RED", "ACCESS", "DEPARTED_ACCESS_NOT_REVOKED",
                        f"Departed {st.role} still has {st.system_name} access ({st.access_status})",
                        "Submit urgent revocation ticket immediately & document in eTMF",
                    )
                )
            elif st.staff_status == "active" and st.access_status == "pending":
                site_alerts.append(
                    TrackerAlert(
                        site.site_id, "YELLOW", "ACCESS", "ACTIVE_ACCESS_PENDING",
                        f"Active {st.role} awaiting {st.system_name} access",
                        "Verify training completion & follow up with IT/vendor helpdesk",
                    )
                )

        # 3. Third-Party Vendor Missing Data (ECG / Lab / e-Diary)
        if site.missing_ecg > 0 or site.missing_lab > 0 or site.missing_ediary > 0:
            parts = []
            if site.missing_ecg:
                parts.append(f"ECG={site.missing_ecg}")
            if site.missing_lab:
                parts.append(f"Lab={site.missing_lab}")
            if site.missing_ediary:
                parts.append(f"e-Diary={site.missing_ediary}")
            sev = "RED" if (site.missing_ecg + site.missing_lab + site.missing_ediary) >= 5 else "YELLOW"
            site_alerts.append(
                TrackerAlert(
                    site.site_id, sev, "VENDOR_DATA", "MISSING_VENDOR_DATA",
                    "Missing vendor records: " + ", ".join(parts),
                    "Reconcile vendor tracker with EDC; perform RCA if recurring at same site",
                )
            )

        # 4. SAE reconciliation (safety); aging queries and open deviations (data)
        if site.unreconciled_sae > 0:
            site_alerts.append(
                TrackerAlert(
                    site.site_id, "RED", "SAFETY_RECON", "SAE_UNRECONCILED",
                    f"{site.unreconciled_sae} SAE(s) unreconciled between Safety DB and EDC",
                    "Priority safety reconciliation with Pharmacovigilance & RCRA/CTM",
                )
            )
        if site.open_queries_gt14d > 0:
            site_alerts.append(
                TrackerAlert(
                    site.site_id, "YELLOW", "DATA_RECON", "QUERIES_AGING_GT14D",
                    f"{site.open_queries_gt14d} open CRF queries aging >14 days",
                    "Send prioritized query list to CRC; flag to On-Site/Remote CRA",
                )
            )
        if site.open_deviations > 0:
            site_alerts.append(
                TrackerAlert(
                    site.site_id, "YELLOW", "DATA_RECON", "OPEN_DEVIATIONS",
                    f"{site.open_deviations} open protocol deviation(s) pending RCA/CAPA",
                    "Confirm deviation log completeness & escalate recurring pattern to CTM",
                )
            )

        if not site_alerts:
            clean_sites.append(site.site_id)
        alerts.extend(site_alerts)

    return TrackerSummary(
        as_of=as_of,
        sites_total=len(sites),
        red_count=sum(1 for a in alerts if a.severity == "RED"),
        yellow_count=sum(1 for a in alerts if a.severity == "YELLOW"),
        clean_sites=clean_sites,
        alerts=alerts,
    )


def build_synthetic_sites() -> List[SiteRecord]:
    """Build 5 purely synthetic sites demonstrating all Trainee CRA triage rules."""
    return [
        SiteRecord(
            site_id="SYNTH-SITE-001",
            documents=[
                DocumentItem("GCP_CERT", "complete", date(2027, 6, 30)),
                DocumentItem("IRB_APPROVAL", "complete", date(2027, 8, 15)),
            ],
            staff_access=[StaffAccessItem("CRC", "active", "EDC", "granted")],
        ),
        SiteRecord(
            site_id="SYNTH-SITE-002",
            documents=[
                DocumentItem("GCP_CERT", "complete", date(2026, 12, 10)),  # expired
                DocumentItem("SITE_ICF", "missing"),
            ],
            staff_access=[StaffAccessItem("Sub-I", "departed", "EDC", "granted")],  # unrevoked!
        ),
        SiteRecord(
            site_id="SYNTH-SITE-003",
            documents=[DocumentItem("LAB_CERT", "complete", date(2027, 1, 15))],  # expiring in 19d
            staff_access=[StaffAccessItem("CRC", "active", "IWRS", "pending")],
            missing_ecg=3,
            missing_lab=2,
            open_queries_gt14d=6,
        ),
        SiteRecord(
            site_id="SYNTH-SITE-004",
            documents=[DocumentItem("IRB_APPROVAL", "complete", date(2027, 9, 1))],
            staff_access=[StaffAccessItem("CRC", "active", "eTMF", "granted")],
            unreconciled_sae=1,
            open_deviations=2,
        ),
        SiteRecord(
            site_id="SYNTH-SITE-005",
            documents=[DocumentItem("GCP_CERT", "incomplete")],
            staff_access=[StaffAccessItem("CRC", "departed", "eTMF", "revoked")],
            missing_ediary=2,
        ),
    ]


def render_markdown_summary(summary: TrackerSummary) -> str:
    lines = [
        f"As of `{summary.as_of.isoformat()}` | Sites: `{summary.sites_total}` | "
        f"RED alerts: `{summary.red_count}` | YELLOW alerts: `{summary.yellow_count}` | "
        f"Clean sites: `{', '.join(summary.clean_sites) or 'none'}`",
        "",
        "| Site | Level | Category | Code | Finding | Next Action / Escalation |",
        "| --- | :---: | --- | --- | --- | --- |",
    ]
    for a in summary.alerts:
        icon = "🔴 RED" if a.severity == "RED" else "🟡 YELLOW"
        lines.append(f"| {a.site_id} | {icon} | {a.category} | `{a.code}` | {a.detail} | {a.escalation} |")
    return "\n".join(lines)
