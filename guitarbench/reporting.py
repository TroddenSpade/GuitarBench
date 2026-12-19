"""JSON, CSV, and printable HTML validation reports."""

from __future__ import annotations

import csv
from datetime import datetime, timezone
import html
import json
import os
from pathlib import Path
from typing import Iterable

from . import __version__
from .models import GuitarConfig
from .validators import STATUS_LABELS, TestResult


def summarize(results: Iterable[TestResult]) -> dict[str, int]:
    counts = {"pass": 0, "warn": 0, "fail": 0, "skipped": 0, "not_tested": 0}
    for result in results:
        counts[result.status] = counts.get(result.status, 0) + 1
    return counts


def report_document(
    config: GuitarConfig,
    results: list[TestResult],
    device_name: str = "",
    created_at: str | None = None,
    baseline: dict | None = None,
) -> dict:
    config.validate()
    counts = summarize(results)
    input_names = list(dict.fromkeys(result.input_name for result in results if result.input_name))
    input_label = "; ".join(input_names) if input_names else device_name or "Input not recorded"
    document = {
        "schema_version": 1,
        "application": {"name": "GuitarBench", "version": __version__},
        "generated_at": created_at or datetime.now(timezone.utc).isoformat(),
        "guitar": config.to_dict(),
        "input": input_label,
        "inputs": input_names,
        "summary": counts,
        "results": [result.to_dict() for result in results],
        "limitations": (
            "Acoustic tests verify signal behavior; they do not identify component models, "
            "DC resistance, or every internal wiring fault."
        ),
    }
    if baseline:
        document["baseline"] = baseline
    return document


def save_report(
    path: str | os.PathLike[str],
    config: GuitarConfig,
    results: list[TestResult],
    device_name: str = "",
    baseline: dict | None = None,
) -> Path:
    destination = Path(path)
    suffix = destination.suffix.lower()
    if suffix not in {".json", ".csv", ".html", ".htm"}:
        destination = destination.with_suffix(".html")
        suffix = ".html"
    destination.parent.mkdir(parents=True, exist_ok=True)
    document = report_document(config, results, device_name, baseline=baseline)
    if suffix == ".json":
        _write_json(destination, document)
    elif suffix == ".csv":
        _write_csv(destination, results)
    else:
        _write_html(destination, document)
    return destination


def _write_json(path: Path, document: dict) -> None:
    with path.open("w", encoding="utf-8") as handle:
        json.dump(document, handle, indent=2, ensure_ascii=False)
        handle.write("\n")


def _write_csv(path: Path, results: list[TestResult]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["Test", "Component", "Status", "Summary", "Details", "Measurements", "Timestamp", "Input"])
        for result in results:
            writer.writerow(
                [
                    result.title,
                    result.category,
                    STATUS_LABELS.get(result.status, result.status),
                    result.summary,
                    result.details,
                    json.dumps(result.metrics, ensure_ascii=False) if result.metrics else "",
                    result.timestamp,
                    result.input_name,
                ]
            )


def _status_class(status: str) -> str:
    return status if status in {"pass", "warn", "fail", "skipped"} else "not-tested"


def _clip(text: str, length: int = 180) -> str:
    text = " ".join(str(text).split())
    return text if len(text) <= length else text[: length - 1] + "..."


def _baseline_html(baseline: dict | None, results: list[dict]) -> str:
    if not isinstance(baseline, dict) or not baseline.get("results"):
        return ""
    current = {str(item.get("id")): item for item in results}
    lines = []
    for item in baseline.get("results", []):
        result_id = str(item.get("id"))
        title = html.escape(str(item.get("title") or result_id))
        base_status = STATUS_LABELS.get(str(item.get("status", "")), str(item.get("status", "")).title())
        now = current.get(result_id)
        if now is None:
            lines.append(f"<li><strong>{title}</strong><span>Baseline {html.escape(base_status)} - not re-tested</span></li>")
            continue
        now_status = STATUS_LABELS.get(str(now.get("status", "")), str(now.get("status", "")).title())
        base_metrics = item.get("metrics", {}) or {}
        now_metrics = now.get("metrics", {}) or {}
        if isinstance(base_metrics.get("capture"), dict):
            base_metrics = base_metrics["capture"]
        if isinstance(now_metrics.get("capture"), dict):
            now_metrics = now_metrics["capture"]
        deltas = []
        for key, label, unit in (("dbfs", "level", "dB"), ("spectral_centroid_hz", "brightness", "Hz")):
            base_value = base_metrics.get(key)
            now_value = now_metrics.get(key)
            if isinstance(base_value, (int, float)) and isinstance(now_value, (int, float)):
                deltas.append(f"{label} {now_value - base_value:+.1f} {unit}")
        delta_text = "; ".join(deltas) if deltas else "no comparable metric"
        lines.append(
            f"<li><strong>{title}</strong><span>{html.escape(base_status)} to {html.escape(now_status)}; {delta_text}</span></li>"
        )
    created = html.escape(str(baseline.get("created_at", ""))[:19].replace("T", " "))
    profile = html.escape(str(baseline.get("profile", "")))
    return (
        '<section class="card" style="margin-bottom:22px">'
        "<h2>Saved baseline comparison</h2>"
        f'<p class="muted">Baseline for {profile or "this profile"} saved {created} UTC.</p>'
        f"<ul class=\"pickups\">{''.join(lines)}</ul>"
        "</section>"
    )


def _write_html(path: Path, document: dict) -> None:
    guitar = document["guitar"]
    results = document["results"]
    counts = document["summary"]
    generated = document["generated_at"]
    try:
        stamp = datetime.fromisoformat(generated).astimezone().strftime("%d %b %Y - %H:%M")
    except (ValueError, TypeError):
        stamp = str(generated)

    pickups = "".join(
        f"<li><strong>{html.escape(item.get('id', ''))}</strong>"
        f"<span>{html.escape(str(item.get('position', '')).replace('_', ' ').title())} - "
        f"{html.escape(str(item.get('kind', '')).replace('_', ' ').title())}</span></li>"
        for item in guitar.get("pickups", [])
    )
    features = []
    if guitar.get("master_volume"):
        features.append("Master volume")
    if guitar.get("individual_volumes"):
        features.append("Pickup volumes")
    if guitar.get("master_tone"):
        features.append("Master tone")
    if guitar.get("individual_tones"):
        features.append("Pickup tones")
    if guitar.get("coil_split") != "none":
        features.append(f"Coil split ({guitar.get('coil_split')})")
    if guitar.get("varicoil_switch"):
        features.append("VariCoil switch")
    if guitar.get("varicoil_knob"):
        features.append("VariCoil knob")
    if guitar.get("phase_switch"):
        features.append("Phase switch")
    if guitar.get("series_parallel_switch"):
        features.append("Series / parallel")
    features_html = "".join(f"<span class='chip'>{html.escape(item)}</span>" for item in features) or "<span class='muted'>No optional controls configured</span>"

    rows = []
    for result in results:
        status = str(result.get("status", "not_tested"))
        label = STATUS_LABELS.get(status, status.title())
        summary = html.escape(_clip(result.get("summary", ""), 240))
        details = html.escape(result.get("details", "") or "No additional notes.").replace("\n", "<br>")
        timestamp = html.escape(str(result.get("timestamp", "")).replace("T", " ")[:19] or "Unknown time")
        input_name = html.escape(result.get("input_name") or "Input not recorded")
        metrics = html.escape(json.dumps(result.get("metrics", {}), indent=2, ensure_ascii=False))
        rows.append(
            f"""
            <tr>
              <td><strong>{html.escape(result.get('title', ''))}</strong><br><span class="category">{html.escape(result.get('category', ''))}</span></td>
              <td><span class="badge {_status_class(status)}">{html.escape(label)}</span></td>
              <td>{summary}</td>
            </tr>
            <tr class="detail-row">
              <td colspan="3"><details><summary>Measurements and notes</summary>
                <div class="capture-meta">Captured {timestamp} UTC<br>{input_name}</div>
                <div>{details}</div><pre>{metrics}</pre>
              </details></td>
            </tr>
            """
        )

    baseline_section = _baseline_html(document.get("baseline"), results)

    content = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>GuitarBench report - {html.escape(guitar.get('name', 'Guitar'))}</title>
<style>
  :root {{ color-scheme: light; --ink:#172026; --muted:#66757e; --line:#dde3e5; --paper:#f7f5ef; --card:#fff; --accent:#ad6a20; }}
  * {{ box-sizing:border-box; }}
  body {{ margin:0; background:var(--paper); color:var(--ink); font:14px/1.55 -apple-system,BlinkMacSystemFont,"Segoe UI",Arial,sans-serif; }}
  .page {{ max-width:960px; margin:0 auto; padding:44px 28px 70px; }}
  header {{ display:flex; justify-content:space-between; gap:20px; border-bottom:1px solid var(--line); padding-bottom:22px; }}
  .brand {{ font-size:12px; letter-spacing:.18em; text-transform:uppercase; color:var(--accent); font-weight:700; }}
  h1 {{ margin:7px 0 4px; font:600 34px/1.1 Georgia,serif; }}
  .muted {{ color:var(--muted); }}
  .date {{ color:var(--muted); text-align:right; font-size:12px; }}
  .summary {{ display:grid; grid-template-columns:repeat(4,1fr); gap:12px; margin:26px 0; }}
  .stat {{ background:var(--card); border:1px solid var(--line); border-radius:10px; padding:15px 17px; }}
  .stat b {{ display:block; font:600 26px/1.1 Georgia,serif; }}
  .stat span {{ color:var(--muted); font-size:11px; text-transform:uppercase; letter-spacing:.08em; }}
  .grid {{ display:grid; grid-template-columns:1.1fr 1fr; gap:18px; margin-bottom:22px; }}
  .card {{ background:var(--card); border:1px solid var(--line); border-radius:12px; padding:20px; }}
  h2 {{ margin:0 0 12px; font:600 17px/1.3 Georgia,serif; }}
  ul.pickups {{ list-style:none; padding:0; margin:0; }}
  ul.pickups li {{ display:flex; justify-content:space-between; border-bottom:1px solid var(--line); padding:7px 0; }}
  ul.pickups li:last-child {{ border:0; }}
  ul.pickups span {{ color:var(--muted); }}
  .chip {{ display:inline-block; border:1px solid var(--line); border-radius:999px; padding:3px 9px; margin:0 4px 6px 0; font-size:11px; }}
  table {{ width:100%; border-collapse:collapse; background:var(--card); border:1px solid var(--line); border-radius:12px; overflow:hidden; }}
  th {{ text-align:left; font-size:11px; letter-spacing:.07em; text-transform:uppercase; color:var(--muted); background:#f0eee8; padding:11px 13px; }}
  td {{ padding:13px; border-top:1px solid var(--line); vertical-align:top; }}
  td:nth-child(1) {{ width:31%; }} td:nth-child(2) {{ width:95px; }}
  .category {{ color:var(--muted); font-size:11px; }}
  .badge {{ display:inline-block; font-size:10px; font-weight:700; letter-spacing:.06em; text-transform:uppercase; border-radius:999px; padding:3px 8px; }}
  .pass {{ color:#16634e; background:#e0f3eb; }} .warn {{ color:#785817; background:#fbf1d8; }}
  .fail {{ color:#9c302d; background:#fbe6e5; }} .skipped,.not-tested {{ color:#607078; background:#edf1f2; }}
  .detail-row td {{ border-top:0; padding-top:0; color:var(--muted); font-size:12px; }}
  details summary {{ cursor:pointer; color:var(--accent); }}
  details div {{ margin-top:8px; padding:12px; background:#f7f5ef; border-radius:7px; }}
  details .capture-meta {{ padding:0 0 8px; background:transparent; color:var(--muted); font-size:11px; }}
  pre {{ white-space:pre-wrap; overflow-wrap:anywhere; padding:12px; background:#f7f5ef; border-radius:7px; font:11px/1.5 ui-monospace,SFMono-Regular,Consolas,monospace; }}
  footer {{ border-top:1px solid var(--line); color:var(--muted); font-size:11px; margin-top:28px; padding-top:17px; }}
  @media print {{ body {{ background:#fff; }} .page {{ max-width:none; padding:20px; }} .card, table, .stat {{ break-inside:avoid; }} details > div {{ display:block; }} }}
  @media (max-width:650px) {{ .summary {{ grid-template-columns:1fr 1fr; }} .grid {{ grid-template-columns:1fr; }} header {{ display:block; }} .date {{ text-align:left; margin-top:10px; }} }}
</style>
</head>
<body>
<main class="page">
  <header>
    <div>
      <div class="brand">GuitarBench - Validation report</div>
      <h1>{html.escape(guitar.get('name', 'Guitar'))}</h1>
      <div class="muted">{html.escape(document.get('input') or 'Input not recorded')}</div>
    </div>
    <div class="date">Generated<br><strong>{html.escape(stamp)}</strong></div>
  </header>
  <section class="summary">
    <div class="stat"><b>{counts.get('pass', 0)}</b><span>Passed</span></div>
    <div class="stat"><b>{counts.get('warn', 0)}</b><span>Needs check</span></div>
    <div class="stat"><b>{counts.get('fail', 0)}</b><span>Failed</span></div>
    <div class="stat"><b>{counts.get('skipped', 0)}</b><span>Skipped</span></div>
  </section>
  <section class="grid">
    <div class="card">
      <h2>Pickup layout</h2>
      <ul class="pickups">{pickups}</ul>
    </div>
    <div class="card">
      <h2>Configured controls</h2>
      <div>{features_html}</div>
      <p class="muted">Selector: {guitar.get('selector_positions', 0)} positions</p>
    </div>
  </section>
  {baseline_section}
  <table>
    <thead><tr><th>Test</th><th>Result</th><th>Finding</th></tr></thead>
    <tbody>{''.join(rows) or '<tr><td colspan="3">No tests were recorded.</td></tr>'}</tbody>
  </table>
  <footer>
    {html.escape(document.get('limitations', ''))} Reports reflect the performance of the complete signal path at the time of testing.
    GuitarBench v{html.escape(__version__)}.
  </footer>
</main>
</body>
</html>
"""
    path.write_text(content, encoding="utf-8")
