"""Blind A/B readability evaluation for two translations of the same source document.

Build a rating page (single offline HTML) and a separate key file:
  python scripts/build_human_eval_html.py build --source corpus/seeds/X.txt \
      --a model_a.json --b model_b.json --out outputs/human_eval/X.eval.html --key /secure/X.eval_key.json

Score exported ratings against the key:
  python scripts/build_human_eval_html.py score --key /secure/X.eval_key.json ratings1.json [ratings2.json ...]

Blinding:
  * A/B sides are shuffled independently per paragraph (seeded; the seed lives only in the key).
  * The HTML contains no model names, file names or input hashes. It carries only an eval_id
    and a SHA-256 commitment of the key, so a ratings file can later be matched to its key and
    the key cannot be swapped after the fact.
  * Keep the key file away from raters; the page alone cannot be de-blinded.

Accepted translation inputs (JSON): {"model": "...", "segments": {"P001": "..."}}, an AuditReport
JSON (segments[].seg_id / tgt_text, provenance.model_runtime_config.model), or a flat {"P001": "..."}.
"""

from __future__ import annotations

import argparse
import hashlib
import html
import json
import math
import random
import secrets
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
if (ROOT / "src/biotrans_audit/path_guard.py").is_file():  # refuses and logs protected paths; not part of the public release
    from biotrans_audit import path_guard
    path_guard.install_default()
from biotrans_audit.segmenter import segment_file  # noqa: E402


def _sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def canonical(obj) -> bytes:
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")


def load_translation(path: str | Path) -> tuple[str, dict[str, str]]:
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    if isinstance(raw, dict) and isinstance(raw.get("segments"), dict):
        return str(raw.get("model") or Path(path).stem), {k: str(v) for k, v in raw["segments"].items()}
    if isinstance(raw, dict) and isinstance(raw.get("segments"), list):
        model = ((raw.get("provenance") or {}).get("model_runtime_config") or {}).get("model") or Path(path).stem
        return str(model), {s["seg_id"]: s["tgt_text"] for s in raw["segments"]}
    if isinstance(raw, dict) and all(isinstance(v, str) for v in raw.values()):
        return Path(path).stem, dict(raw)
    raise ValueError(f"Unrecognised translation file format: {path}")


def build(source: str, a_path: str, b_path: str, out: str, key_path: str, seed: int | None, title: str | None,
          allow_missing: bool = False) -> dict:
    segs = segment_file(source)
    name_x, tx = load_translation(a_path)
    name_y, ty = load_translation(b_path)
    if name_x == name_y:
        name_x, name_y = f"{name_x} (input 1)", f"{name_y} (input 2)"
    seed = seed if seed is not None else secrets.randbelow(2**31)
    rng = random.Random(seed)
    items, assignment, missing = [], {}, []
    for s in segs:
        absent = [m for m, t in (("X", tx), ("Y", ty)) if not str(t.get(s.seg_id, "")).strip()]
        if absent:
            # A missing translation is a result (an untranslated paragraph), not something to drop silently
            # (remediation R13). It is recorded in the key and shown on the page as an excluded paragraph.
            missing.append({"seg_id": s.seg_id, "missing_in": absent})
            continue
        flip = rng.random() < 0.5
        assignment[s.seg_id] = {"A": "Y" if flip else "X", "B": "X" if flip else "Y"}
        a_txt, b_txt = (ty, tx) if flip else (tx, ty)
        items.append({"seg_id": s.seg_id, "src": s.text, "a": a_txt[s.seg_id], "b": b_txt[s.seg_id]})
    if missing and not allow_missing:
        raise SystemExit(f"{len(missing)} paragraph(s) lack a translation in at least one input: "
                         f"{[m['seg_id'] for m in missing][:10]}. Fix the inputs or pass --allow-missing to record them as "
                         "untranslated (counted against the model that missed them).")
    if not items:
        raise SystemExit("No paragraph is present in both translations.")
    eval_id = f"EV-{datetime.now(timezone.utc).strftime('%Y%m%d%H%M%S')}-{secrets.token_hex(3)}"
    key = {
        "eval_id": eval_id,
        "created_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "seed": seed,
        "models": {"X": name_x, "Y": name_y},
        "inputs": {"source": {"path": str(source), "sha256": _sha(Path(source).read_bytes())},
                   "X": {"path": str(a_path), "sha256": _sha(Path(a_path).read_bytes())},
                   "Y": {"path": str(b_path), "sha256": _sha(Path(b_path).read_bytes())}},
        "assignment": assignment,
        "source_paragraphs": len(segs),
        "missing_segments": missing,
    }
    commitment = _sha(canonical(key))
    Path(key_path).parent.mkdir(parents=True, exist_ok=True)
    Path(key_path).write_text(json.dumps(key, ensure_ascii=False, indent=1), encoding="utf-8")
    page = render_page(eval_id, commitment, items, title or f"双盲译文可读性评测 · {Path(source).stem}",
                       excluded=[m["seg_id"] for m in missing])
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text(page, encoding="utf-8")
    return {"eval_id": eval_id, "items": len(items), "missing_segments": missing, "commitment": commitment,
            "out": out, "key": key_path}


def render_page(eval_id: str, commitment: str, items: list[dict], title: str, excluded: list[str] | None = None) -> str:
    data = json.dumps({"eval_id": eval_id, "commitment": commitment, "items": items}, ensure_ascii=False).replace("</", "<\\/")
    return f"""<!DOCTYPE html>
<html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>{html.escape(title)}</title>
<style>
:root{{--bg:#f6f7f9;--card:#fff;--line:#dde2e8;--ink:#1c2430;--muted:#5b6675;--accent:#2457c5;--soft:#e7eefc;--ok:#1e7a3c;--okbg:#e6f4ea}}
@media (prefers-color-scheme:dark){{:root{{--bg:#11151b;--card:#1a2029;--line:#2c3542;--ink:#e6eaf0;--muted:#9aa5b4;--accent:#7aa2ff;--soft:#1f2b45;--ok:#7bd88f;--okbg:#16301f}}}}
*{{box-sizing:border-box}}body{{margin:0;background:var(--bg);color:var(--ink);font:15px/1.65 -apple-system,"Segoe UI","PingFang SC","Microsoft YaHei",sans-serif}}
header{{position:sticky;top:0;z-index:5;background:var(--card);border-bottom:1px solid var(--line);padding:10px 20px}}
h1{{font-size:17px;margin:0}}.sub{{font-size:12.5px;color:var(--muted)}}.bar{{height:6px;background:var(--line);border-radius:3px;margin-top:6px}}.bar i{{display:block;height:100%;background:var(--accent);border-radius:3px;width:0}}
main{{max-width:1100px;margin:0 auto;padding:14px 20px 80px}}.card{{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:14px 16px;margin-bottom:14px}}
.card.done{{border-left:4px solid var(--ok)}}.pid{{font-family:ui-monospace,Consolas,monospace;font-weight:700}}.src{{color:var(--muted);font-size:14px;margin:6px 0 10px}}
.ab{{display:grid;grid-template-columns:1fr 1fr;gap:12px}}.cand{{border:1px solid var(--line);border-radius:8px;padding:10px 12px}}.cand h3{{margin:0 0 6px;font-size:13px;color:var(--accent)}}
.rate{{display:grid;grid-template-columns:110px 1fr;gap:6px;align-items:center;margin-top:8px;font-size:13px}}
.scale{{display:flex;gap:4px;flex-wrap:wrap}}.scale label{{border:1px solid var(--line);border-radius:6px;padding:2px 9px;cursor:pointer;user-select:none}}
.scale input{{display:none}}.scale input:checked+span{{color:#fff}}.scale label:has(input:checked){{background:var(--accent);border-color:var(--accent);color:#fff}}
.win{{display:flex;gap:6px;margin-top:10px;flex-wrap:wrap}}.win label{{border:1px solid var(--line);border-radius:6px;padding:4px 12px;cursor:pointer}}.win input{{display:none}}
.win label:has(input:checked){{background:var(--okbg);border-color:var(--ok);color:var(--ok);font-weight:700}}
textarea{{width:100%;margin-top:8px;border:1px solid var(--line);border-radius:6px;background:var(--card);color:var(--ink);font:inherit;font-size:13px;padding:6px}}
.tools{{display:flex;gap:8px;flex-wrap:wrap;align-items:center;margin-top:8px}}button,input[type=text]{{border:1px solid var(--line);background:var(--card);color:var(--ink);border-radius:6px;padding:5px 12px;font:inherit;font-size:13px}}
button.primary{{background:var(--accent);border-color:var(--accent);color:#fff;cursor:pointer}}.muted{{color:var(--muted)}}.small{{font-size:12px}}
@media (max-width:760px){{.ab{{grid-template-columns:1fr}}main{{padding:12px 16px 70px}}header{{padding:10px 16px}}.rate{{grid-template-columns:1fr}}}}
</style></head><body>
<header><h1>{html.escape(title)}</h1>
<div class="sub">评测编号 <code>{html.escape(eval_id)}</code> · 每段的 A / B 已随机打乱，页面不含任何模型信息。请对比译文与英文原文后打分：术语地道度、阅读流畅度（1 = 很差，5 = 很好），并选出更好的一方。</div>
<div class="tools"><input type="text" id="rater" placeholder="评测人代号（必填）"><span id="prog" class="small muted"></span>
<button class="primary" id="export">导出结果 JSON</button><button id="clear">清空本页记录</button></div><div class="bar"><i id="pbar"></i></div>{('<div class="sub">未纳入打分的段落（至少一份译文缺失）：' + html.escape(', '.join(excluded)) + '</div>') if excluded else ''}</header>
<main id="list"></main>
<script type="application/json" id="eval-data">{data}</script>
<script>
(function(){{
  var D=JSON.parse(document.getElementById('eval-data').textContent), KEY='blind-eval:'+D.eval_id, S={{}};
  try{{S=JSON.parse(localStorage.getItem(KEY)||'{{}}')}}catch(e){{S={{}}}}
  function esc(s){{return String(s).replace(/[&<>"]/g,function(c){{return{{'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}}[c]}})}}
  function scale(id,field){{var h='<div class="scale">';for(var v=1;v<=5;v++)h+='<label><input type="radio" name="'+id+'-'+field+'" value="'+v+'" data-f="'+field+'"><span>'+v+'</span></label>';return h+'</div>'}}
  var list=document.getElementById('list');
  list.innerHTML=D.items.map(function(it,i){{var id='s'+i;return '<div class="card" id="'+id+'" data-seg="'+esc(it.seg_id)+'"><span class="pid">'+esc(it.seg_id)+'</span>'+
    '<div class="src">'+esc(it.src)+'</div><div class="ab"><div class="cand"><h3>A</h3>'+esc(it.a)+'</div><div class="cand"><h3>B</h3>'+esc(it.b)+'</div></div>'+
    '<div class="rate"><span>A 术语地道度</span>'+scale(id,'term_a')+'<span>B 术语地道度</span>'+scale(id,'term_b')+
    '<span>A 阅读流畅度</span>'+scale(id,'flu_a')+'<span>B 阅读流畅度</span>'+scale(id,'flu_b')+'</div>'+
    '<div class="win"><label><input type="radio" name="'+id+'-winner" value="A" data-f="winner">A 胜</label><label><input type="radio" name="'+id+'-winner" value="tie" data-f="winner">平局</label><label><input type="radio" name="'+id+'-winner" value="B" data-f="winner">B 胜</label></div>'+
    '<textarea rows="2" data-f="comment" placeholder="备注（可选）：例如哪个术语译错、哪句读不顺"></textarea></div>'}}).join('');
  function save(){{try{{localStorage.setItem(KEY,JSON.stringify(S))}}catch(e){{}}progress()}}
  function complete(r){{return r&&r.term_a&&r.term_b&&r.flu_a&&r.flu_b&&r.winner}}
  function progress(){{var n=0;document.querySelectorAll('.card').forEach(function(c){{var ok=complete(S[c.dataset.seg]);c.classList.toggle('done',!!ok);if(ok)n++}});
    document.getElementById('prog').textContent='已完成 '+n+' / '+D.items.length+' 段';document.getElementById('pbar').style.width=(100*n/D.items.length)+'%'}}
  document.querySelectorAll('.card').forEach(function(c){{var seg=c.dataset.seg,r=S[seg]||{{}};
    c.querySelectorAll('input[type=radio]').forEach(function(inp){{if(String(r[inp.dataset.f])===inp.value)inp.checked=true;
      inp.addEventListener('change',function(){{S[seg]=S[seg]||{{}};S[seg][inp.dataset.f]=inp.dataset.f==='winner'?inp.value:Number(inp.value);save()}})}});
    var ta=c.querySelector('textarea');ta.value=r.comment||'';ta.addEventListener('input',function(){{S[seg]=S[seg]||{{}};S[seg].comment=ta.value;save()}})}});
  var rater=document.getElementById('rater');rater.value=S.__rater||'';rater.addEventListener('input',function(){{S.__rater=rater.value;save()}});
  document.getElementById('export').addEventListener('click',function(){{
    if(!(S.__rater||'').trim()){{alert('请先填写评测人代号');document.getElementById('rater').focus();return}}
    var out={{eval_id:D.eval_id,key_commitment:D.commitment,rater:S.__rater||'',exported_at:new Date().toISOString(),
      ratings:D.items.map(function(it){{var r=S[it.seg_id]||{{}};return{{seg_id:it.seg_id,term_a:r.term_a||null,term_b:r.term_b||null,flu_a:r.flu_a||null,flu_b:r.flu_b||null,winner:r.winner||null,comment:r.comment||''}}}})}};
    var blob=new Blob([JSON.stringify(out,null,1)],{{type:'application/json'}}),a=document.createElement('a');
    a.href=URL.createObjectURL(blob);a.download=D.eval_id+(out.rater?'-'+out.rater:'')+'.ratings.json';document.body.appendChild(a);a.click();a.remove()}});
  document.getElementById('clear').addEventListener('click',function(){{if(confirm('清空本页所有打分？')){{S={{}};save();location.reload()}}}});
  progress();
}})();
</script></body></html>
"""


def _wilson(k: int, n: int, z: float = 1.959964) -> tuple[float, float]:
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def _sign_test_two_sided(k: int, n: int) -> float:
    if n == 0:
        return float("nan")
    tail = sum(math.comb(n, i) for i in range(0, min(k, n - k) + 1)) / 2**n
    return min(1.0, 2 * tail)


VALID_SCALE = {1, 2, 3, 4, 5}
VALID_WINNER = {"A", "B", "tie"}


def score(key_path: str, rating_paths: list[str]) -> dict:
    """De-blind exported ratings (remediation R13).

    * Every file must match the key's eval_id and SHA-256 commitment.
    * One submission per (rater, eval_id): identical re-imports are counted once; a later export from the
      same rater replaces the earlier one (reported as replaced). Files without a rater id are rejected.
    * Each row must carry integer 1-5 scores and winner A / B / tie; anything else is rejected and counted.
    * Paragraphs missing from one input (recorded at build time) are reported per model, not dropped.
    """
    key = json.loads(Path(key_path).read_text(encoding="utf-8"))
    commitment = _sha(canonical(key))
    submissions: dict[str, dict] = {}
    seen_hashes: set[str] = set()
    dup_identical, replaced, rejected_files = 0, [], []
    for rp in rating_paths:
        raw_bytes = Path(rp).read_bytes()
        r = json.loads(raw_bytes.decode("utf-8"))
        if r.get("eval_id") != key["eval_id"] or r.get("key_commitment") != commitment:
            raise SystemExit(f"{rp}: eval_id / key commitment does not match this key (wrong key or modified key).")
        rater = str(r.get("rater") or "").strip()
        if not rater:
            rejected_files.append({"file": str(rp), "reason": "missing rater id"})
            continue
        content = _sha(canonical(r.get("ratings", [])) + rater.encode("utf-8"))
        if content in seen_hashes:
            dup_identical += 1
            continue
        seen_hashes.add(content)
        prev = submissions.get(rater)
        if prev is None or str(r.get("exported_at", "")) >= str(prev.get("exported_at", "")):
            if prev is not None:
                replaced.append({"rater": rater, "kept_exported_at": r.get("exported_at"), "dropped_exported_at": prev.get("exported_at")})
            submissions[rater] = r
        else:
            replaced.append({"rater": rater, "kept_exported_at": prev.get("exported_at"), "dropped_exported_at": r.get("exported_at")})

    per = {"X": {"term": [], "flu": []}, "Y": {"term": [], "flu": []}}
    wins = {"X": 0, "Y": 0, "tie": 0}
    used, incomplete, invalid = 0, 0, []
    for rater, r in sorted(submissions.items()):
        seen_seg = set()
        for row in r.get("ratings", []):
            sid = row.get("seg_id")
            asg = key["assignment"].get(sid)
            if not asg:
                invalid.append({"rater": rater, "seg_id": sid, "reason": "unknown paragraph"})
                continue
            if sid in seen_seg:
                invalid.append({"rater": rater, "seg_id": sid, "reason": "duplicate row"})
                continue
            seen_seg.add(sid)
            vals = [row.get(f) for f in ("term_a", "term_b", "flu_a", "flu_b")]
            if all(v is None for v in vals) and not row.get("winner"):
                incomplete += 1
                continue
            if not all(isinstance(v, int) and not isinstance(v, bool) and v in VALID_SCALE for v in vals) or row.get("winner") not in VALID_WINNER:
                invalid.append({"rater": rater, "seg_id": sid, "reason": f"out of scale / invalid choice: {vals + [row.get('winner')]}"})
                continue
            used += 1
            for side in ("a", "b"):
                m = asg[side.upper()]
                per[m]["term"].append(row[f"term_{side}"])
                per[m]["flu"].append(row[f"flu_{side}"])
            wins["tie" if row["winner"] == "tie" else asg[row["winner"]]] += 1
    decisive = wins["X"] + wins["Y"]
    lo, hi = _wilson(wins["X"], decisive)
    mean = lambda xs: round(sum(xs) / len(xs), 3) if xs else None  # noqa: E731
    missing = key.get("missing_segments", [])
    return {
        "eval_id": key["eval_id"],
        "models": key["models"],
        "valid_raters": len(submissions),
        "rated_paragraph_judgements": used,
        "skipped_incomplete": incomplete,
        "rejected_rows": invalid,
        "rejected_files": rejected_files,
        "duplicate_identical_files": dup_identical,
        "replaced_submissions": replaced,
        "source_paragraphs": key.get("source_paragraphs"),
        "untranslated_paragraphs": {key["models"][m]: [x["seg_id"] for x in missing if m in x["missing_in"]] for m in ("X", "Y")},
        "mean_terminology": {key["models"][m]: mean(per[m]["term"]) for m in ("X", "Y")},
        "mean_fluency": {key["models"][m]: mean(per[m]["flu"]) for m in ("X", "Y")},
        "wins": {key["models"]["X"]: wins["X"], key["models"]["Y"]: wins["Y"], "tie": wins["tie"]},
        "win_rate_excluding_ties": {key["models"]["X"]: round(wins["X"] / decisive, 3) if decisive else None,
                                    "wilson_95ci": [round(lo, 3), round(hi, 3)] if decisive else None,
                                    "sign_test_two_sided_p": round(_sign_test_two_sided(wins["X"], decisive), 4) if decisive else None},
        "caveat": "Descriptive only: paragraphs of one document are not independent and one rater's judgements are "
                  "correlated. Pool across trial families and raters and use a method that handles both before inference. "
                  "The commitment proves which key was used; it does not authenticate the rater.",
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--source", required=True)
    b.add_argument("--a", required=True)
    b.add_argument("--b", required=True)
    b.add_argument("--out", required=True)
    b.add_argument("--key", required=True, help="where to write the de-blinding key (keep away from raters)")
    b.add_argument("--seed", type=int, default=None)
    b.add_argument("--title", default=None)
    b.add_argument("--allow-missing", action="store_true", help="record paragraphs missing in an input instead of failing")
    s = sub.add_parser("score")
    s.add_argument("--key", required=True)
    s.add_argument("ratings", nargs="+")
    a = ap.parse_args(argv)
    if a.cmd == "build":
        print(json.dumps(build(a.source, a.a, a.b, a.out, a.key, a.seed, a.title, a.allow_missing), ensure_ascii=False, indent=1))
    else:
        print(json.dumps(score(a.key, a.ratings), ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
