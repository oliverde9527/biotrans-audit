"""Self-contained single-file interactive HTML audit report (zero external dependencies).

Public API (unchanged, relied on by cli.py, batch.py and tests):
    render_html_report(report, title="BioTrans-Audit Clinical Report") -> str
    write_html_report(report, output_path, title="BioTrans-Audit Clinical Report") -> Path

Page layout:
  1. Sticky provenance bar: overall status + the three SHA-256 hashes (copy buttons).
  2. Clinical quick-look card: phase/design, sample size, efficacy numbers (PFS, OS, ORR, HR,
     95% CI, p-values), analysis sets and safety signals, extracted from the SOURCE paragraphs
     by deterministic regex. Every chip links to its paragraph anchor (#P00x).
  3. Rule summary: findings grouped by gate rule; click to filter.
  4. Bilingual aligned table with status / rule / text filters, keyboard navigation (j/k) over
     flagged rows, and number highlighting (a source number named in a NUMERIC_CONSERVATION
     finding is marked red).
The quick-look extraction is a reading aid, not an audit result: it never changes report status.
"""

from __future__ import annotations

import html
import json
import re
from collections import Counter, OrderedDict
from pathlib import Path

from .gate import SEVERITY_HARD_FAIL, SEVERITY_WARN, AuditReport

_NUM = r"\d+(?:[.·]\d+)?"
# (category, label, pattern). Patterns run on source text only; matches are shown verbatim.
_QUICKLOOK: tuple[tuple[str, str, re.Pattern[str]], ...] = (
    ("design", "Phase", re.compile(r"\b[Pp]hase\s?(?:1b|1/2|2/3|I{1,3}b?|[123][ab]?)\b")),
    ("design", "Design", re.compile(r"\b(?:randomi[sz]ed|double-blind|open-label|single-arm|placebo-controlled|non-?inferiority|first-in-human)\b", re.I)),
    ("design", "Sample size", re.compile(r"\b[nN]\s?=\s?\d[\d,]*|\b\d[\d,]{1,6}\s+(?:patients|participants|subjects)\b")),
    ("efficacy", "PFS", re.compile(rf"\b(?:median\s+)?(?:progression-free survival|m?PFS)\b[^.;]{{0,70}}?{_NUM}\s*(?:months|mo)\b", re.I)),
    ("efficacy", "OS", re.compile(rf"\b(?:median\s+)?(?:overall survival|m?OS)\b[^.;]{{0,70}}?{_NUM}\s*(?:months|mo)\b")),
    ("efficacy", "ORR", re.compile(rf"\b(?:objective response rate|overall response rate|ORR)\b[^.;]{{0,60}}?{_NUM}\s?%(?!\s*(?:CI|confidence))")),
    ("efficacy", "HR", re.compile(rf"\b(?:hazard ratio|HR)\b[\]\[,:\s(HR)]{{0,12}}(?:\[HR\])?[,:\s]*\.?{_NUM}(?:\s*[\[(]\s*95(?:[.·]\d)?%\s*(?:CI|confidence interval)[,:\s]*\.?{_NUM}\s*(?:-|–|to|,)\s*\.?{_NUM})?")),
    # USPI / CSR table rows rendered as "label | arm A | arm B" (e.g. "Hazard Ratio (95% CI) | 0.52 (0.36, 0.74)").
    ("efficacy", "HR (table)", re.compile(r"\b(?:Hazard [Rr]atio|HR)\b[^|\n]{0,240}\|\s*\.?\d+(?:\.\d+)?\s*\(\s*\.?\d+(?:\.\d+)?\s*,\s*\.?\d+(?:\.\d+)?\s*\)")),
    ("efficacy", "Median (table)", re.compile(r"\bMedian\b[^|\n]{0,60}\|\s*(?:\d+(?:\.\d+)?|NR|NE)\s*\([^)|]*\)\s*\|\s*(?:\d+(?:\.\d+)?|NR|NE)\s*\([^)|]*\)")),
    ("efficacy", "P value (table)", re.compile(r"\b[Pp]-value\b[^|\n]{0,240}\|\s*[<>]?\s*0?\.\d+")),
    ("efficacy", "95% CI", re.compile(rf"\b95(?:[.·]\d)?%\s*(?:CI|confidence interval)[,:\s]*\.?{_NUM}\s*(?:-|–|to|,)\s*\.?{_NUM}", re.I)),
    ("efficacy", "P value", re.compile(r"(?:(?:one|two|1|2)-sided\s+)?(?:log-rank\s+)?\b[Pp](?:-value)?\s?[=<>≤]\s?0?[.·]\d+")),
    ("population", "Analysis set", re.compile(r"\b(?:ITT|mITT|FAS|SAS|PPS)\b|\b(?:intention|intent)-to-treat\b|\bfull analysis set\b|\bsafety analysis set\b|\bper-protocol\b", re.I)),
    ("population", "Assessment", re.compile(r"\b(?:BICR|BIRC|IRRC|IRC|ICR|INV)\b|\bblinded independent (?:central )?review\b|\binvestigator[- ]assessed\b", re.I)),
    ("safety", "Grade ≥3", re.compile(rf"\b[Gg]rade\s?(?:≥|>=|3 or (?:higher|greater|worse)|3-4|3 or 4)\s?3?\b[^.;]{{0,80}}?{_NUM}\s?%(?!\s*(?:CI|confidence))")),
    ("safety", "TEAE/TRAE/SAE/irAE", re.compile(rf"\b(?:TEAEs?|TRAEs?|SAEs?|irAEs?|serious adverse events?|treatment-related adverse events?|immune-related adverse events?)\b[^.;]{{0,60}}?{_NUM}\s?%", re.I)),
    ("safety", "Discontinuation / death", re.compile(r"\b(?:discontinu\w+|treatment-related deaths?|fatal|grade 5)\b[^.;]{0,60}", re.I)),
)
_CAT_TITLES = OrderedDict([("design", "Phase & design"), ("efficacy", "Efficacy numbers"), ("population", "Population & assessment"), ("safety", "Safety signals")])
_MAX_PER_LABEL = 4

_NUM_HL = re.compile(r"(?<![A-Za-z0-9])[<>≤≥]?\.?\d+(?:[.,·]\d+)*%?")
_SRC_NUM_IN_EVIDENCE = re.compile(r"src=([0-9.]+)")


def _status_cls(status: str) -> str:
    return "fail" if status == SEVERITY_HARD_FAIL else ("warn" if status == SEVERITY_WARN else "pass")


def extract_quicklook(report: AuditReport) -> "OrderedDict[str, list[dict]]":
    """Deterministic clinical quick-look items from source paragraphs, each tied to a seg_id."""
    found: "OrderedDict[str, list[dict]]" = OrderedDict((c, []) for c in _CAT_TITLES)
    per_label: Counter[str] = Counter()
    seen: set[tuple[str, str]] = set()
    for seg in report.segments:
        for cat, label, pat in _QUICKLOOK:
            for m in pat.finditer(seg.src_text):
                snippet = re.sub(r"\s+", " ", m.group(0)).strip(" ,;:")
                # Table rows carry long footnotes ("[Note: ...]"); keep the label head and the values.
                snippet = re.sub(r"\s*\[Note:[^\]]*\]", "", snippet)
                if len(snippet) > 160:
                    snippet = snippet[:157] + "…"
                key = (label, snippet.lower())
                if per_label[label] >= _MAX_PER_LABEL or key in seen or len(snippet) < 2:
                    continue
                seen.add(key)
                per_label[label] += 1
                found[cat].append({"label": label, "text": snippet, "seg": seg.seg_id, "status": seg.status})
    return found


def _highlight_numbers(text: str, missing: set[str]) -> str:
    out, pos = [], 0
    for m in _NUM_HL.finditer(text):
        out.append(html.escape(text[pos : m.start()]))
        tok = m.group(0)
        norm = tok.lstrip("<>≤≥").rstrip("%").replace(",", "").replace("·", ".")
        cls = "n miss" if norm in missing or norm.lstrip("0") in missing else "n"
        out.append(f'<mark class="{cls}">{html.escape(tok)}</mark>')
        pos = m.end()
    out.append(html.escape(text[pos:]))
    return "".join(out)


def render_html_report(report: AuditReport, title: str = "BioTrans-Audit Clinical Report") -> str:
    prov = report.provenance
    cfg = prov.model_runtime_config or {}
    rule_counts: Counter[str] = Counter()
    rule_sev: dict[str, str] = {}
    rows: list[str] = []

    for seg in report.segments:
        missing = {
            m.group(1)
            for f in seg.findings
            if f.rule == "NUMERIC_CONSERVATION"
            for m in [_SRC_NUM_IN_EVIDENCE.search(f.evidence)]
            if m
        }
        rules = sorted({f.rule for f in seg.findings})
        for f in seg.findings:
            rule_counts[f.rule] += 1
            if rule_sev.get(f.rule) != SEVERITY_HARD_FAIL:
                rule_sev[f.rule] = f.severity
        if seg.findings:
            findings_html = "".join(
                f'<div class="finding f-{_status_cls(f.severity)}"><span class="f-rule">{html.escape(f.rule)}</span>'
                f'<span class="f-msg">{html.escape(f.message)}</span>'
                + (
                    f'<details class="f-ev"><summary>evidence</summary>{html.escape(f.evidence)}</details></div>'
                    if len(f.evidence) > 120
                    else f'<div class="f-ev">{html.escape(f.evidence)}</div></div>'
                )
                for f in seg.findings
            )
        else:
            findings_html = '<div class="finding f-pass">All deterministic checks passed.</div>'
        sc = _status_cls(seg.status)
        rows.append(
            f'<tr class="seg-row row-{sc}" id="{html.escape(seg.seg_id)}" data-status="{html.escape(seg.status)}" '
            f'data-rules="{html.escape(" ".join(rules))}">'
            f'<td class="col-id"><a class="seg-id" href="#{html.escape(seg.seg_id)}">{html.escape(seg.seg_id)}</a>'
            f'<span class="badge b-{sc}">{html.escape(seg.status)}</span><div class="claims-meta">{seg.claims_checked} claims</div></td>'
            f'<td class="col-text src">{_highlight_numbers(seg.src_text, missing)}</td>'
            f'<td class="col-text tgt">{_highlight_numbers(seg.tgt_text, set())}</td>'
            f'<td class="col-audit">{findings_html}</td></tr>'
        )

    ql = extract_quicklook(report)
    ql_blocks = []
    for cat, items in ql.items():
        if not items:
            body = '<div class="muted small">Not found in source text.</div>'
        else:
            body = "".join(
                f'<a class="chip c-{_status_cls(it["status"])}" href="#{html.escape(it["seg"])}" data-seg="{html.escape(it["seg"])}">'
                f'<span class="chip-l">{html.escape(it["label"])}</span>{html.escape(it["text"])}<span class="chip-s">{html.escape(it["seg"])}</span></a>'
                for it in items
            )
        ql_blocks.append(f'<div class="ql-cat"><h3>{html.escape(_CAT_TITLES[cat])}</h3>{body}</div>')

    rule_chips = "".join(
        f'<button class="rule r-{_status_cls(rule_sev[r])}" data-rule="{html.escape(r)}">{html.escape(r)} <b>{n}</b></button>'
        for r, n in rule_counts.most_common()
    ) or '<span class="muted small">No findings.</span>'
    rule_options = "".join(f'<option value="{html.escape(r)}">{html.escape(r)}</option>' for r in rule_counts)
    n_pass = sum(1 for s in report.segments if s.status not in (SEVERITY_HARD_FAIL, SEVERITY_WARN))
    n_fail_rows = sum(1 for s in report.segments if s.status == SEVERITY_HARD_FAIL)
    n_warn_rows = sum(1 for s in report.segments if s.status == SEVERITY_WARN)
    cfg_json = html.escape(json.dumps(cfg, ensure_ascii=False, sort_keys=True))
    st = _status_cls(report.status)

    hashes = [
        ("source_doc_sha256", prov.source_doc_sha256, prov.source_doc_path),
        ("glossary_sha256", prov.glossary_sha256, prov.glossary_path),
        ("model_runtime_sha256", prov.model_runtime_sha256, f"{cfg.get('model', 'unknown')} · {cfg.get('quant', 'unknown')}"),
    ]
    hash_rows = "".join(
        f'<div class="hk">{k}</div><div class="hv"><code>{html.escape(v)}</code> <button class="copy" data-c="{html.escape(v)}">copy</button>'
        f'<span class="muted small"> {html.escape(str(note))}</span></div>'
        for k, v, note in hashes
    )

    return f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>{html.escape(title)}</title>
<style>
:root {{ --bg:#f6f7f9; --card:#fff; --border:#dde2e8; --text:#1c2430; --muted:#5b6675; --accent:#2457c5; --accent-soft:#e7eefc;
  --pass-bg:#e6f4ea; --pass-fg:#1e7a3c; --warn-bg:#fff4dc; --warn-fg:#8a5a00; --fail-bg:#fbe9e7; --fail-fg:#b3261e;
  --num:#e9f1ff; --miss:#ffd6d1; --hl:#fff2a8; --head:#16202c; --head-fg:#f3f5f8; }}
@media (prefers-color-scheme: dark) {{ :root:not([data-theme="light"]) {{ --bg:#11151b; --card:#1a2029; --border:#2c3542; --text:#e6eaf0; --muted:#9aa5b4;
  --accent:#7aa2ff; --accent-soft:#1f2b45; --pass-bg:#16301f; --pass-fg:#7bd88f; --warn-bg:#352a12; --warn-fg:#ffcc66; --fail-bg:#3a1d1b; --fail-fg:#ff8a80;
  --num:#1d2c47; --miss:#5a2320; --hl:#4d4415; --head:#0b0f14; --head-fg:#e6eaf0; }} }}
:root[data-theme="dark"] {{ --bg:#11151b; --card:#1a2029; --border:#2c3542; --text:#e6eaf0; --muted:#9aa5b4; --accent:#7aa2ff; --accent-soft:#1f2b45;
  --pass-bg:#16301f; --pass-fg:#7bd88f; --warn-bg:#352a12; --warn-fg:#ffcc66; --fail-bg:#3a1d1b; --fail-fg:#ff8a80; --num:#1d2c47; --miss:#5a2320; --hl:#4d4415; --head:#0b0f14; --head-fg:#e6eaf0; }}
* {{ box-sizing:border-box; }}
body {{ margin:0; font:14px/1.55 -apple-system,BlinkMacSystemFont,"Segoe UI","PingFang SC","Microsoft YaHei",sans-serif; background:var(--bg); color:var(--text); }}
.top {{ background:var(--head); color:var(--head-fg); padding:10px 20px; }}
.top h1 {{ margin:0; font-size:17px; display:flex; gap:10px; align-items:center; flex-wrap:wrap; }}
.top .meta {{ font-size:12px; opacity:.8; }}
.hash-grid {{ display:grid; grid-template-columns:170px 1fr; gap:3px 10px; margin-top:6px; font-size:12px; }}
.hash-grid code {{ font-family:ui-monospace,SFMono-Regular,Consolas,monospace; word-break:break-all; }}
.hk {{ opacity:.75; font-family:ui-monospace,Consolas,monospace; }}
.copy {{ border:1px solid rgba(255,255,255,.35); background:transparent; color:inherit; border-radius:4px; font-size:11px; padding:0 6px; cursor:pointer; }}
.wrap {{ padding:14px 20px; max-width:1600px; margin:0 auto; }}
.summary {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(150px,1fr)); gap:10px; }}
.card {{ background:var(--card); border:1px solid var(--border); border-radius:8px; padding:10px 14px; }}
.card .label {{ font-size:11px; color:var(--muted); text-transform:uppercase; letter-spacing:.04em; }}
.card .val {{ font-size:22px; font-weight:700; }}
.ql {{ margin-top:12px; }} .ql h2, .rules h2 {{ font-size:14px; margin:0 0 6px; }}
.ql-grid {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(280px,1fr)); gap:10px; }}
.ql-cat h3 {{ font-size:12px; color:var(--muted); margin:0 0 6px; text-transform:uppercase; letter-spacing:.04em; }}
.chip {{ display:inline-flex; align-items:baseline; gap:6px; margin:0 6px 6px 0; padding:3px 8px; border-radius:6px; border:1px solid var(--border);
  background:var(--card); color:var(--text); text-decoration:none; font-size:12.5px; max-width:100%; }}
.chip:hover {{ border-color:var(--accent); }} .chip-l {{ font-weight:700; color:var(--accent); white-space:nowrap; }}
.chip-s {{ font-family:ui-monospace,Consolas,monospace; color:var(--muted); font-size:11px; }}
.chip.c-fail {{ border-left:3px solid var(--fail-fg); }} .chip.c-warn {{ border-left:3px solid var(--warn-fg); }}
.rules {{ margin-top:12px; }}
.rule {{ border:1px solid var(--border); background:var(--card); color:var(--text); border-radius:6px; padding:4px 10px; margin:0 6px 6px 0; cursor:pointer; font:inherit; font-size:12.5px; }}
.rule.r-fail {{ border-left:3px solid var(--fail-fg); }} .rule.r-warn {{ border-left:3px solid var(--warn-fg); }} .rule.on {{ background:var(--accent-soft); border-color:var(--accent); }}
.toolbar {{ display:flex; gap:8px; flex-wrap:wrap; align-items:center; margin:12px 0 8px; }}
.btn {{ border:1px solid var(--border); background:var(--card); color:var(--text); padding:5px 11px; border-radius:6px; cursor:pointer; font:inherit; font-size:13px; }}
.btn.active {{ background:var(--accent); color:#fff; border-color:var(--accent); }}
select, input[type=search] {{ background:var(--card); color:var(--text); border:1px solid var(--border); border-radius:6px; padding:5px 8px; font:inherit; font-size:13px; }}
input[type=search] {{ flex:1; min-width:200px; }}
.table-wrap {{ background:var(--card); border:1px solid var(--border); border-radius:8px; overflow-x:auto; }}
table {{ width:100%; border-collapse:collapse; table-layout:fixed; min-width:820px; }}
th {{ position:sticky; top:0; background:var(--card); text-align:left; padding:8px 10px; font-size:12px; color:var(--muted); border-bottom:1px solid var(--border); }}
td {{ padding:10px; vertical-align:top; border-bottom:1px solid var(--border); word-wrap:break-word; }}
.col-id {{ width:92px; }} .col-text {{ width:33%; }} .col-audit {{ width:25%; }}
tr.row-fail td.col-id {{ border-left:4px solid var(--fail-fg); }} tr.row-warn td.col-id {{ border-left:4px solid var(--warn-fg); }}
tr.target td {{ background:var(--hl); transition:background .3s; }}
.seg-id {{ display:block; font-family:ui-monospace,Consolas,monospace; font-weight:700; margin-bottom:4px; color:var(--text); text-decoration:none; }}
.claims-meta {{ font-size:11px; color:var(--muted); margin-top:4px; }}
.badge {{ display:inline-block; padding:1px 8px; border-radius:999px; font-size:11px; font-weight:700; }}
.b-pass {{ background:var(--pass-bg); color:var(--pass-fg); }} .b-warn {{ background:var(--warn-bg); color:var(--warn-fg); }} .b-fail {{ background:var(--fail-bg); color:var(--fail-fg); }}
.finding {{ padding:6px 9px; border-radius:6px; margin-bottom:6px; font-size:12px; }}
.f-fail {{ background:var(--fail-bg); color:var(--fail-fg); border-left:3px solid var(--fail-fg); }}
.f-warn {{ background:var(--warn-bg); color:var(--warn-fg); border-left:3px solid var(--warn-fg); }}
.f-pass {{ background:var(--pass-bg); color:var(--pass-fg); }}
.f-rule {{ font-family:ui-monospace,Consolas,monospace; font-weight:700; display:block; }}
.f-ev {{ font-family:ui-monospace,Consolas,monospace; font-size:11px; opacity:.85; margin-top:3px; word-break:break-all; }}
mark.n {{ background:var(--num); color:inherit; border-radius:3px; padding:0 1px; }} mark.n.miss {{ background:var(--miss); outline:1px solid var(--fail-fg); }}
.muted {{ color:var(--muted); }} .small {{ font-size:12px; }}
.legend {{ font-size:12px; color:var(--muted); margin:4px 0 0; }}
@media (max-width:700px) {{ .hash-grid {{ grid-template-columns:1fr; }} .wrap {{ padding:12px 16px; }} .top {{ padding:10px 16px; }} }}
</style>
</head>
<body>
<div class="top">
  <h1>{html.escape(title)} <span class="badge b-{st}">{html.escape(report.status)}</span>
    <button class="copy" id="theme" style="margin-left:auto">theme</button></h1>
  <div class="meta">Model: {html.escape(str(cfg.get("model", "unknown")))} ({html.escape(str(cfg.get("quant", "unknown")))}) · Generated UTC: {html.escape(prov.generated_at_utc)}</div>
  <div class="hash-grid">{hash_rows}</div>
</div>
<div class="wrap">
<section class="summary">
  <div class="card"><div class="label">Aligned segments</div><div class="val">{report.total_segments}</div></div>
  <div class="card"><div class="label">Verifiable claims checked</div><div class="val">{report.total_claims_checked}</div></div>
  <div class="card"><div class="label">Hard fails</div><div class="val" style="color:var(--fail-fg)">{report.hard_fail_count}</div><div class="small muted">{n_fail_rows} segments</div></div>
  <div class="card"><div class="label">Warnings</div><div class="val" style="color:var(--warn-fg)">{report.warn_count}</div><div class="small muted">{n_warn_rows} segments</div></div>
  <div class="card"><div class="label">Passed segments</div><div class="val" style="color:var(--pass-fg)">{n_pass}</div></div>
</section>

<section class="card ql">
  <h2>本篇临床核心要素速览 · Clinical quick-look</h2>
  <div class="ql-grid">{"".join(ql_blocks)}</div>
  <p class="legend">Extracted from the English source by deterministic patterns (reading aid only; it does not affect the audit status). Click a chip to jump to its paragraph. A coloured left edge means that paragraph has gate findings.</p>
</section>

<section class="card rules">
  <h2>Findings by rule</h2>
  <div>{rule_chips}</div>
</section>

<div class="toolbar">
  <button class="btn active" data-f="ALL">All ({report.total_segments})</button>
  <button class="btn" data-f="HARD_FAIL">Hard fails ({n_fail_rows})</button>
  <button class="btn" data-f="WARN">Warnings ({n_warn_rows})</button>
  <button class="btn" data-f="PASS">Passed ({n_pass})</button>
  <select id="rule"><option value="">All rules</option>{rule_options}</select>
  <input type="search" id="q" placeholder="Search source or translation text…" />
  <span class="small muted" id="shown"></span>
  <span class="small muted">j / k: next / previous flagged segment</span>
</div>

<div class="table-wrap">
  <table>
    <thead><tr><th class="col-id">Anchor</th><th class="col-text">Source (EN)</th><th class="col-text">Translation (ZH)</th><th class="col-audit">Deterministic gate audit</th></tr></thead>
    <tbody>{"".join(rows)}</tbody>
  </table>
</div>
<p class="legend">Numbers are shaded; a red outline marks a source number that a NUMERIC_CONSERVATION finding reports as missing or changed. Runtime config: <code>{cfg_json}</code></p>
</div>
<script>
(function () {{
  var state = {{ status: 'ALL', rule: '', q: '' }};
  var rows = Array.prototype.slice.call(document.querySelectorAll('tr.seg-row'));
  function apply() {{
    var n = 0;
    rows.forEach(function (r) {{
      var ok = (state.status === 'ALL' || r.dataset.status === state.status)
        && (!state.rule || (' ' + r.dataset.rules + ' ').indexOf(' ' + state.rule + ' ') >= 0)
        && (!state.q || r.textContent.toLowerCase().indexOf(state.q) >= 0);
      r.style.display = ok ? '' : 'none'; if (ok) n++;
    }});
    document.getElementById('shown').textContent = n + ' / ' + rows.length + ' shown';
  }}
  document.querySelectorAll('.toolbar .btn').forEach(function (b) {{
    b.addEventListener('click', function () {{
      document.querySelectorAll('.toolbar .btn').forEach(function (x) {{ x.classList.remove('active'); }});
      b.classList.add('active'); state.status = b.dataset.f; apply();
    }});
  }});
  var sel = document.getElementById('rule');
  sel.addEventListener('change', function () {{ state.rule = sel.value; syncRuleChips(); apply(); }});
  document.getElementById('q').addEventListener('input', function (e) {{ state.q = e.target.value.toLowerCase(); apply(); }});
  function syncRuleChips() {{ document.querySelectorAll('.rule').forEach(function (c) {{ c.classList.toggle('on', c.dataset.rule === state.rule); }}); }}
  document.querySelectorAll('.rule').forEach(function (c) {{
    c.addEventListener('click', function () {{ state.rule = state.rule === c.dataset.rule ? '' : c.dataset.rule; sel.value = state.rule; syncRuleChips(); apply(); }});
  }});
  function focusSeg(id) {{
    var r = document.getElementById(id); if (!r) return;
    if (r.style.display === 'none') {{ state = {{ status: 'ALL', rule: '', q: '' }}; sel.value = ''; document.getElementById('q').value = '';
      document.querySelectorAll('.toolbar .btn').forEach(function (x) {{ x.classList.toggle('active', x.dataset.f === 'ALL'); }}); syncRuleChips(); apply(); }}
    rows.forEach(function (x) {{ x.classList.remove('target'); }}); r.classList.add('target');
    r.scrollIntoView({{ block: 'center' }});
  }}
  document.querySelectorAll('a.chip, a.seg-id').forEach(function (a) {{
    a.addEventListener('click', function (e) {{ e.preventDefault(); var id = a.getAttribute('href').slice(1); history.replaceState(null, '', '#' + id); focusSeg(id); }});
  }});
  var flagged = rows.filter(function (r) {{ return r.dataset.status !== 'PASS'; }}), cur = -1;
  document.addEventListener('keydown', function (e) {{
    if (e.target.tagName === 'INPUT' || e.target.tagName === 'SELECT' || !flagged.length) return;
    if (e.key === 'j') cur = (cur + 1) % flagged.length; else if (e.key === 'k') cur = (cur - 1 + flagged.length) % flagged.length; else return;
    focusSeg(flagged[cur].id);
  }});
  document.querySelectorAll('.copy[data-c]').forEach(function (b) {{
    b.addEventListener('click', function () {{ if (navigator.clipboard) navigator.clipboard.writeText(b.dataset.c); b.textContent = 'copied'; }});
  }});
  document.getElementById('theme').addEventListener('click', function () {{
    var r = document.documentElement, dark = r.dataset.theme ? r.dataset.theme === 'dark' : matchMedia('(prefers-color-scheme: dark)').matches;
    r.dataset.theme = dark ? 'light' : 'dark';
  }});
  apply();
  if (location.hash) focusSeg(location.hash.slice(1));
}})();
</script>
</body>
</html>
"""


def write_html_report(report: AuditReport, output_path: str | Path, title: str = "BioTrans-Audit Clinical Report") -> Path:
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(render_html_report(report, title=title), encoding="utf-8")
    return out
