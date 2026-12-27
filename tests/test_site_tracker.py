"""Synthetic tests for tools/site_tracker (Trainee CRA site readiness & reconciliation)."""
from __future__ import annotations

from datetime import date

from tools.site_tracker import (
    audit_site_records,
    build_synthetic_sites,
    render_markdown_summary,
)


def test_synthetic_5_site_tracker_triage():
    sites = build_synthetic_sites()
    summary = audit_site_records(sites, as_of=date(2026, 12, 27))

    assert summary.sites_total == 5
    assert summary.clean_sites == ["SYNTH-SITE-001"]

    codes_by_site: dict[str, set[str]] = {}
    for a in summary.alerts:
        codes_by_site.setdefault(a.site_id, set()).add(a.code)

    # Site 002: expired GCP, missing ICF, and departed Sub-I with unrevoked EDC access
    assert {"DOC_EXPIRED", "DOC_MISSING", "DEPARTED_ACCESS_NOT_REVOKED"} <= codes_by_site["SYNTH-SITE-002"]
    # Site 003: expiring Lab Cert (19d <= 30d), pending IWRS access, 5 missing vendor items (RED), aging queries
    assert {"DOC_EXPIRING_SOON", "ACTIVE_ACCESS_PENDING", "MISSING_VENDOR_DATA", "QUERIES_AGING_GT14D"} <= codes_by_site["SYNTH-SITE-003"]
    # Site 004: unreconciled SAE (RED) + open deviations
    assert {"SAE_UNRECONCILED", "OPEN_DEVIATIONS"} <= codes_by_site["SYNTH-SITE-004"]
    # Site 005: incomplete GCP + missing e-diary; departed CRC already revoked -> NO access alert
    assert "DOC_INCOMPLETE" in codes_by_site["SYNTH-SITE-005"]
    assert "MISSING_VENDOR_DATA" in codes_by_site["SYNTH-SITE-005"]
    assert "DEPARTED_ACCESS_NOT_REVOKED" not in codes_by_site["SYNTH-SITE-005"]

    md = render_markdown_summary(summary)
    assert "SYNTH-SITE-001" in md and "DEPARTED_ACCESS_NOT_REVOKED" in md and "SAE_UNRECONCILED" in md


def _one(site, as_of=date(2026, 12, 27)):
    return audit_site_records([site], as_of=as_of).alerts


def test_expiry_boundaries():
    from tools.site_tracker.tracker import DocumentItem, SiteRecord

    def codes(expiry):
        return [a.code for a in _one(SiteRecord("S", [DocumentItem("GCP_CERT", "complete", expiry)], []))]

    assert codes(date(2026, 12, 26)) == ["DOC_EXPIRED"]        # yesterday
    assert codes(date(2026, 12, 27)) == ["DOC_EXPIRING_SOON"]  # expires today: still valid, 0 days left
    assert codes(date(2027, 1, 26)) == ["DOC_EXPIRING_SOON"]   # exactly 30 days
    assert codes(date(2027, 1, 27)) == []                      # 31 days
    assert codes(None) == []                                   # a complete document with no expiry date


def test_vendor_threshold_and_categories():
    from tools.site_tracker.tracker import SiteRecord

    four = _one(SiteRecord("S", [], [], missing_ecg=4))
    five = _one(SiteRecord("S", [], [], missing_ecg=2, missing_lab=2, missing_ediary=1))
    assert [a.severity for a in four] == ["YELLOW"] and [a.severity for a in five] == ["RED"]
    recon = _one(SiteRecord("S", [], [], unreconciled_sae=1, open_queries_gt14d=1, open_deviations=1))
    assert {a.code: a.category for a in recon} == {
        "SAE_UNRECONCILED": "SAFETY_RECON", "QUERIES_AGING_GT14D": "DATA_RECON", "OPEN_DEVIATIONS": "DATA_RECON"}


def test_departed_staff_with_pending_access_is_red():
    from tools.site_tracker.tracker import SiteRecord, StaffAccessItem

    alerts = _one(SiteRecord("S", [], [StaffAccessItem("CRC", "departed", "EDC", "pending")]))
    assert [(a.code, a.severity) for a in alerts] == [("DEPARTED_ACCESS_NOT_REVOKED", "RED")]


def test_unknown_status_is_refused_not_passed():
    import pytest

    from tools.site_tracker.tracker import DocumentItem, SiteRecord, StaffAccessItem

    with pytest.raises(ValueError):
        DocumentItem("GCP_CERT", "Missing")          # wrong case must not read as "no finding"
    with pytest.raises(ValueError):
        StaffAccessItem("CRC", "left", "EDC", "granted")
    with pytest.raises(ValueError):
        StaffAccessItem("CRC", "departed", "EDC", "removed")
    with pytest.raises(ValueError):
        SiteRecord("S", [], [], missing_lab=-1)


def test_counts_match_alert_list():
    summary = audit_site_records(build_synthetic_sites(), as_of=date(2026, 12, 27))
    assert summary.red_count + summary.yellow_count == len(summary.alerts)
    assert (summary.red_count, summary.yellow_count) == (6, 5)
