"""JSON/HTML renderers and console table helpers.

All report strings pass through ``sanitize_text`` and HTML escaping.  No raw
bytes, NUL or control characters are ever emitted.
"""

from __future__ import annotations

import html
import json
from typing import Any, Dict, List, Optional, Sequence

from .models import RESULT_STATUSES, VERSION
from .safety import format_bytes, sanitize_data, sanitize_text

STATUS_ORDER = RESULT_STATUSES
_BADGE_CLASSES = {
    "extracted": "ok",
    "detected": "info",
    "truncated": "warn",
    "suspect": "warn",
    "unsupported": "muted",
    "error": "bad",
}


def _esc(value: Any) -> str:
    if value is None:
        return ""
    return html.escape(str(value), quote=True)


# ---------------------------------------------------------------------------
# JSON
# ---------------------------------------------------------------------------


def clean_report(report: Dict[str, Any]) -> Dict[str, Any]:
    cleaned = sanitize_data(report)
    if not isinstance(cleaned, dict):  # pragma: no cover - defensive
        return {}
    return cleaned


def build_json(report: Dict[str, Any]) -> str:
    """Serialise the report with every string sanitised; never contains NUL."""

    cleaned = clean_report(report)
    text = json.dumps(cleaned, ensure_ascii=False, indent=2) + "\n"
    # Defence in depth: json.dumps already escapes NUL, but never trust it.
    return text.replace("\x00", "\\u0000")


# ---------------------------------------------------------------------------
# HTML
# ---------------------------------------------------------------------------

_CSS = """
:root { color-scheme: light dark; --bg:#0f1419; --panel:#171e26; --line:#2a3542;
  --text:#e6edf3; --muted:#93a1b1; --accent:#5cc8ff; --ok:#3fb950; --warn:#d29922;
  --bad:#f85149; --info:#58a6ff; --mono:"Cascadia Code","SFMono-Regular",Consolas,monospace; }
@media (prefers-color-scheme: light) {
  :root { --bg:#f4f6f8; --panel:#ffffff; --line:#d5dde5; --text:#17212b;
    --muted:#5a6b7b; --accent:#0969da; --ok:#1a7f37; --warn:#9a6700; --bad:#cf222e; --info:#0969da; }
}
* { box-sizing: border-box; }
body { margin:0; background:var(--bg); color:var(--text);
  font:14px/1.45 system-ui,-apple-system,"Segoe UI",Roboto,sans-serif; }
.wrap { max-width: 1280px; margin: 0 auto; padding: 24px 20px 48px; }
h1 { font-size: 24px; margin: 0 0 4px; }
h2 { font-size: 17px; margin: 28px 0 10px; border-bottom: 1px solid var(--line); padding-bottom: 6px; }
.sub { color: var(--muted); margin: 0 0 18px; }
.cards { display:flex; flex-wrap:wrap; gap:10px; margin: 14px 0 6px; }
.card { background:var(--panel); border:1px solid var(--line); border-radius:8px;
  padding:10px 14px; min-width:128px; }
.card .num { font-size:22px; font-weight:650; font-variant-numeric: tabular-nums; }
.card .lbl { color:var(--muted); font-size:12px; text-transform:uppercase; letter-spacing:.04em; }
table { width:100%; border-collapse:collapse; background:var(--panel);
  border:1px solid var(--line); border-radius:8px; overflow:hidden; }
th, td { text-align:left; padding:7px 9px; border-bottom:1px solid var(--line);
  vertical-align:top; word-break:break-word; }
th { font-size:12px; color:var(--muted); text-transform:uppercase; letter-spacing:.04em;
  background:rgba(127,127,127,.08); }
tr:last-child td { border-bottom:0; }
code, .mono { font-family:var(--mono); font-size:12.5px; }
.meta td:first-child { width:170px; color:var(--muted); }
.badge { display:inline-block; padding:1px 8px; border-radius:999px; font-size:12px;
  font-weight:600; border:1px solid currentColor; white-space:nowrap; }
.badge.ok { color:var(--ok); } .badge.info { color:var(--info); }
.badge.warn { color:var(--warn); } .badge.muted { color:var(--muted); }
.badge.bad { color:var(--bad); } .badge.unknown { color:var(--muted); }
.num { text-align:right; white-space:nowrap; font-variant-numeric:tabular-nums; }
.tree, .tree ul { list-style:none; margin:0; padding-left:0; }
.tree ul { margin-left: 22px; padding-left: 14px; border-left: 1px dashed var(--line); }
.tree li { margin: 5px 0; }
.node { background:var(--panel); border:1px solid var(--line); border-radius:6px;
  padding:5px 9px; display:inline-block; max-width:100%; }
.node .sep { color:var(--muted); margin:0 4px; }
.note { color:var(--muted); font-size:12.5px; }
.warnbox { background:var(--panel); border:1px solid var(--warn); border-radius:8px;
  padding:10px 14px; margin:12px 0; }
.warnbox ul { margin:6px 0 0 18px; padding:0; }
.small { font-size:12px; color:var(--muted); }
.empty { color:var(--muted); padding:12px 0; }
footer { margin-top:32px; color:var(--muted); font-size:12px; }
"""


def _badge(status: Any) -> str:
    text = sanitize_text(status)
    css = _BADGE_CLASSES.get(text, "unknown")
    return '<span class="badge %s">%s</span>' % (css, _esc(text))


def _size_cell(compressed: Optional[int], uncompressed: Optional[int], raw: bool = False) -> str:
    if raw:
        comp = "-" if compressed is None else "%d B" % compressed
        uncomp = "-" if uncompressed is None else "%d B" % uncompressed
    else:
        comp = format_bytes(compressed)
        uncomp = format_bytes(uncompressed)
    if compressed is None:
        comp_title = ""
    else:
        comp_title = ' title="%d bytes"' % compressed
    if uncompressed is None:
        uncomp_title = ""
    else:
        uncomp_title = ' title="%d bytes"' % uncompressed
    return '<td class="num"><span%s>%s</span></td><td class="num"><span%s>%s</span></td>' % (
        comp_title,
        _esc(comp),
        uncomp_title,
        _esc(uncomp),
    )


def _render_tree_nodes(nodes: Sequence[Dict[str, Any]]) -> str:
    if not nodes:
        return ""
    parts: List[str] = ['<ul class="tree">']
    for node in nodes:
        node_id = node.get("id")
        offset = node.get("offset", 0)
        try:
            offset_text = "0x%08x" % int(offset)
        except (TypeError, ValueError):
            offset_text = str(offset)
        virtual = sanitize_text(node.get("virtual_path") or "")
        reason = sanitize_text(node.get("reason") or "")
        output = node.get("output_path") or node.get("output_dir") or ""
        parts.append("<li>")
        parts.append('<div class="node">')
        parts.append('<span class="mono">#%s</span> ' % _esc(node_id))
        parts.append(_badge(node.get("status")))
        parts.append(' <strong>%s</strong>' % _esc(node.get("type")))
        parts.append('<span class="sep">@</span><span class="mono">%s</span>' % _esc(offset_text))
        parts.append('<span class="sep">·</span><span class="small">depth %s</span>' % _esc(node.get("depth")))
        if virtual:
            parts.append('<span class="sep">·</span><span class="mono">%s</span>' % _esc(virtual))
        if output:
            parts.append('<span class="sep">→</span><span class="mono">%s</span>' % _esc(output))
        if reason:
            parts.append('<div class="note">%s</div>' % _esc(reason))
        parts.append("</div>")
        children = node.get("children") or []
        if children:
            parts.append(_render_tree_nodes(children))
        parts.append("</li>")
    parts.append("</ul>")
    return "".join(parts)


def build_html(report: Dict[str, Any]) -> str:
    """Build a self-contained HTML report (inline CSS, no JS, no CDN)."""

    rep = clean_report(report)
    file_name = rep.get("file", "")
    title = "fwx report — %s" % sanitize_text(file_name, 120)
    findings: List[Dict[str, Any]] = rep.get("findings") or []
    tree: List[Dict[str, Any]] = rep.get("tree") or []
    files: List[Dict[str, Any]] = rep.get("files") or []
    limits: Dict[str, Any] = rep.get("limits") or {}
    summary: Dict[str, Any] = rep.get("summary") or {}
    warnings: List[Any] = rep.get("warnings") or []
    by_status: Dict[str, Any] = summary.get("by_status") or {}

    out: List[str] = []
    out.append("<!DOCTYPE html>")
    out.append('<html lang="en"><head><meta charset="utf-8">')
    out.append('<meta name="viewport" content="width=device-width, initial-scale=1">')
    out.append("<title>%s</title>" % _esc(title))
    out.append("<style>%s</style></head><body><main class=\"wrap\">" % _CSS)
    out.append("<h1>fwx extraction report</h1>")
    out.append(
        '<p class="sub">%s · fwx %s · self-contained report (no external resources)</p>'
        % (_esc(sanitize_text(file_name)), _esc(rep.get("version", VERSION)))
    )

    # Summary cards
    out.append('<div class="cards">')
    cards = [
        ("Findings", summary.get("total_findings", len(findings))),
        ("Files written", summary.get("files_written", len(files))),
        ("Bytes written", format_bytes(summary.get("bytes_written"))),
    ]
    for status in STATUS_ORDER:
        cards.append((status, by_status.get(status, 0)))
    for label, value in cards:
        out.append(
            '<div class="card"><div class="num">%s</div><div class="lbl">%s</div></div>'
            % (_esc(value), _esc(label))
        )
    out.append("</div>")

    # Input / run metadata
    out.append("<h2>Input</h2><table class=\"meta\"><tbody>")
    meta_rows = [
        ("Tool", "fwx %s" % rep.get("version", VERSION)),
        ("File", sanitize_text(file_name)),
        ("Size", "%s (%s bytes)" % (format_bytes(rep.get("size")), rep.get("size", 0))),
        ("SHA-256", rep.get("sha256", "")),
        (
            "Limits",
            "depth %s · files %s · total %s · per-file %s"
            % (
                limits.get("max_depth"),
                limits.get("max_files"),
                format_bytes(limits.get("max_total_bytes")),
                format_bytes(limits.get("max_file_bytes")),
            ),
        ),
        ("Limit reached", summary.get("limit_reached") or "no"),
        ("Write error", summary.get("io_error") or "no"),
    ]
    for key, value in meta_rows:
        out.append("<tr><td>%s</td><td>%s</td></tr>" % (_esc(key), _esc(value)))
    out.append("</tbody></table>")

    all_warnings = [sanitize_text(w) for w in warnings]
    for f in findings:
        if f.get("status") in ("error", "unsupported", "truncated", "suspect") and f.get("reason"):
            all_warnings.append("finding #%s: %s" % (f.get("id"), sanitize_text(f.get("reason"))))
    if all_warnings:
        out.append('<div class="warnbox"><strong>Warnings</strong><ul>')
        for warning in all_warnings:
            out.append("<li>%s</li>" % _esc(warning))
        out.append("</ul></div>")

    # Findings table
    out.append("<h2>Findings</h2>")
    if findings:
        out.append(
            "<table><thead><tr><th>ID</th><th>Parent</th><th>Depth</th><th>Offset</th>"
            "<th>Type</th><th>Status</th><th class=\"num\">Compressed</th>"
            "<th class=\"num\">Uncompressed</th><th>Virtual / output path</th><th>Reason / warnings</th>"
            "</tr></thead><tbody>"
        )
        for f in findings:
            parent = f.get("parent")
            parent_text = "-" if parent is None else "#%s" % parent
            try:
                offset_text = "0x%08x" % int(f.get("offset", 0))
            except (TypeError, ValueError):
                offset_text = str(f.get("offset"))
            paths: List[str] = []
            artifacts = f.get("artifacts") or []
            if f.get("virtual_path"):
                paths.append('<span class="mono">%s</span>' % _esc(sanitize_text(f.get("virtual_path"))))
            if f.get("output_path"):
                paths.append('output: <span class="mono">%s</span>' % _esc(sanitize_text(f.get("output_path"))))
            elif f.get("output_dir"):
                paths.append('dir: <span class="mono">%s</span>' % _esc(sanitize_text(f.get("output_dir"))))
            for a in artifacts:
                paths.append(
                    '<span class="mono">%s</span> → <span class="mono">%s</span>'
                    % (
                        _esc(sanitize_text(a.get("virtual_path"))),
                        _esc(sanitize_text(a.get("output_path"))),
                    )
                )
            details: List[str] = []
            if f.get("reason"):
                details.append(_esc(sanitize_text(f.get("reason"))))
            for warning in f.get("warnings") or []:
                details.append('<span class="note">%s</span>' % _esc(sanitize_text(warning)))
            if f.get("warnings_omitted"):
                details.append(
                    '<span class="note">(+%s warnings omitted)</span>'
                    % _esc(f.get("warnings_omitted"))
                )
            out.append(
                "<tr><td>#%s</td><td>%s</td><td>%s</td><td class=\"mono\">%s</td>"
                "<td>%s</td><td>%s</td>%s<td>%s</td><td>%s</td></tr>"
                % (
                    _esc(f.get("id")),
                    _esc(parent_text),
                    _esc(f.get("depth")),
                    _esc(offset_text),
                    _esc(sanitize_text(f.get("type"))),
                    _badge(f.get("status")),
                    _size_cell(f.get("compressed_size"), f.get("uncompressed_size")),
                    "<br>".join(paths) if paths else "-",
                    "<br>".join(details) if details else "-",
                )
            )
        out.append("</tbody></table>")
    else:
        out.append('<p class="empty">No embedded containers were found.</p>')

    # Tree
    out.append("<h2>Extraction tree</h2>")
    if tree:
        out.append(_render_tree_nodes(tree))
    else:
        out.append('<p class="empty">The tree is empty.</p>')

    # File path mapping
    out.append("<h2>Virtual → real path map</h2>")
    if files:
        out.append(
            "<table><thead><tr><th>Finding</th><th>Virtual path</th><th>Output path</th>"
            "<th class=\"num\">Size</th><th>SHA-256</th></tr></thead><tbody>"
        )
        for entry in files:
            out.append(
                "<tr><td>#%s</td><td class=\"mono\">%s</td><td class=\"mono\">%s</td>"
                "<td class=\"num\">%s</td><td class=\"mono small\">%s</td></tr>"
                % (
                    _esc(entry.get("finding")),
                    _esc(sanitize_text(entry.get("virtual_path"))),
                    _esc(sanitize_text(entry.get("output_path"))),
                    _esc(format_bytes(entry.get("size"))),
                    _esc(sanitize_text(entry.get("sha256"))),
                )
            )
        out.append("</tbody></table>")
    else:
        out.append('<p class="empty">No files were extracted.</p>')

    out.append(
        "<footer>Generated by fwx %s. All extracted files were written with "
        "path sanitisation, bounded decompression and atomic rename.</footer>"
        % _esc(rep.get("version", VERSION))
    )
    out.append("</main></body></html>\n")
    return "".join(out).replace("\x00", "")


# ---------------------------------------------------------------------------
# Console helpers
# ---------------------------------------------------------------------------


def render_findings_table(
    findings: Sequence[Dict[str, Any]], max_rows: int = 200
) -> str:
    """Plain-text table for the terminal (ASCII, sanitised, row-limited)."""

    if not findings:
        return "No embedded containers found."
    shown = list(findings[: max(0, max_rows)])
    header = "%-5s %-2s %-10s %-9s %-11s %-14s %-14s %s" % (
        "ID",
        "DP",
        "OFFSET",
        "TYPE",
        "STATUS",
        "COMPRESSED",
        "UNCOMPRESSED",
        "OUTPUT",
    )
    lines = [header, "-" * len(header)]
    for f in shown:
        offset = f.get("offset", 0)
        try:
            offset_text = "0x%08x" % int(offset)
        except (TypeError, ValueError):
            offset_text = str(offset)
        out_value = f.get("output_path") or f.get("output_dir") or "-"
        if f.get("output_dir") and not f.get("output_path"):
            out_text = sanitize_text(out_value, 60) + "/"
        else:
            out_text = sanitize_text(out_value, 60)
        row = "%-5s %-2s %-10s %-9s %-11s %-14s %-14s %s" % (
            "#%s" % sanitize_text(f.get("id")),
            sanitize_text(f.get("depth")),
            offset_text,
            sanitize_text(f.get("type"), 9),
            sanitize_text(f.get("status"), 11),
            format_bytes(f.get("compressed_size")),
            format_bytes(f.get("uncompressed_size")),
            out_text,
        )
        lines.append(row.rstrip())
    remaining = len(findings) - len(shown)
    if remaining > 0:
        lines.append(
            "... and %d more findings (see --json/--html report; raise --max-files only if needed)"
            % remaining
        )
    return "\n".join(lines)


def render_summary(report: Dict[str, Any]) -> str:
    summary = report.get("summary") or {}
    by_status = summary.get("by_status") or {}
    display_statuses = list(STATUS_ORDER)
    if summary.get("list_only") or by_status.get("detected"):
        display_statuses.append("detected")
    display_statuses.extend(sorted(s for s in by_status if s not in display_statuses))
    status_parts = ", ".join(
        "%s %s" % (status, by_status.get(status, 0)) for status in display_statuses
    )
    lines = [
        "Findings: %s (%s)" % (summary.get("total_findings", 0), status_parts),
        "Files written: %s (%s bytes / %s)"
        % (
            summary.get("files_written", 0),
            summary.get("bytes_written", 0),
            format_bytes(summary.get("bytes_written", 0)),
        ),
    ]
    if summary.get("limit_reached"):
        lines.append("Stopped by limit: %s" % sanitize_text(summary.get("limit_reached")))
    if summary.get("io_error"):
        lines.append("Write error: %s" % sanitize_text(summary.get("io_error")))
    return "\n".join(lines)


def list_report_dict(
    findings: Sequence[Any],
    outcome_warning: Optional[str],
    input_path: str,
    size: int,
    sha256: str,
    limits_dict: Dict[str, Any],
) -> Dict[str, Any]:
    """Build a minimal in-memory report for --list (never written to disk)."""

    rows: List[Dict[str, Any]] = []
    for finding in findings:
        rows.append(
            {
                "id": finding.id,
                "parent": None,
                "children": [],
                "depth": finding.depth,
                "offset": finding.offset,
                "type": finding.type,
                "label": finding.label,
                "status": finding.status,
                "reason": finding.reason,
                "error_code": finding.error_code,
                "compressed_size": finding.compressed_size,
                "uncompressed_size": None,
                "output_dir": None,
                "output_path": None,
                "virtual_path": finding.virtual_path,
                "files_written": 0,
                "skipped": 0,
                "warnings": [],
                "warnings_omitted": 0,
                "info": finding.info,
                "artifacts": [],
            }
        )
    counts: Dict[str, int] = {s: 0 for s in RESULT_STATUSES}
    counts["detected"] = 0
    for row in rows:
        counts[row["status"]] = counts.get(row["status"], 0) + 1
    return {
        "tool": "fwx",
        "version": VERSION,
        "file": input_path,
        "size": size,
        "sha256": sha256,
        "findings": rows,
        "tree": [],
        "files": [],
        "path_map": {},
        "limits": limits_dict,
        "summary": {
            "total_findings": len(rows),
            "by_status": counts,
            "files_written": 0,
            "bytes_written": 0,
            "limit_reached": None,
            "io_error": None,
            "list_only": True,
        },
        "warnings": [outcome_warning] if outcome_warning else [],
    }
