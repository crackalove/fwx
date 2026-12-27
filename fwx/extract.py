"""Recursive extraction orchestrator and report assembly."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Deque, Dict, List, Optional, Tuple

from . import cramfs as cramfs_mod
from . import squashfs as squashfs_mod
from . import streams
from .fileview import FileView
from .models import (
    RESULT_STATUSES,
    STATUS_DETECTED,
    STATUS_ERROR,
    STATUS_EXTRACTED,
    STATUS_SUSPECT,
    STATUS_TRUNCATED,
    STATUS_UNSUPPORTED,
    VERSION,
    Artifact,
    Candidate,
    ExtractionResult,
    Limits,
    ScanOutcome,
)
from .safety import (
    ExtractionError,
    FindingSink,
    LimitExceeded,
    OutputError,
    OutputWriter,
    TruncatedError,
    UnsupportedError,
    UsageError,
    check_limits,
    remove_empty_tree,
    sanitize_text,
)
from .scanner import MAX_SCAN_CANDIDATES, scan_view
from .signatures import SQUASHFS_COMPRESSION, SQUASHFS_UNSUPPORTED_COMPRESSION

STREAM_TYPES = frozenset({"gzip", "xz", "bzip2"})
ProgressFn = Optional[Callable[[str], None]]


@dataclass
class Finding:
    id: int
    parent: Optional[int]
    depth: int
    offset: int
    type: str
    label: str
    status: str
    reason: str = ""
    compressed_size: Optional[int] = None
    uncompressed_size: Optional[int] = None
    info: Dict[str, Any] = field(default_factory=dict)
    output_dir: Optional[str] = None
    output_path: Optional[str] = None
    virtual_path: str = ""
    children: List[int] = field(default_factory=list)
    artifacts: List[Artifact] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)
    warnings_omitted: int = 0
    skipped: int = 0
    error_code: str = ""
    # Extracted artifact this candidate was found in; None means the input.
    source_path: Optional[str] = None


def _candidate_initial_status(
    candidate: Candidate, list_only: bool
) -> Tuple[str, str, str]:
    """Map a validated candidate to (status, reason, error_code)."""

    if candidate.status == "truncated":
        return STATUS_TRUNCATED, candidate.reason or "container header is truncated", "truncated"
    if candidate.status == "suspect":
        return STATUS_SUSPECT, candidate.reason or "container header is suspect", "suspect"
    if not candidate.extractable:
        detail = candidate.label
        if candidate.reason:
            detail += ": " + candidate.reason
        detail += "; extraction is not supported"
        return STATUS_UNSUPPORTED, detail, "unsupported_format"
    if candidate.type == "squashfs":
        comp_id = candidate.fields.get("compression_id")
        if comp_id in SQUASHFS_UNSUPPORTED_COMPRESSION:
            name = SQUASHFS_COMPRESSION.get(comp_id, str(comp_id))
            return (
                STATUS_UNSUPPORTED,
                "SquashFS compression '%s' is not supported by Python stdlib" % name,
                "unsupported_compression",
            )
    if list_only:
        return STATUS_DETECTED, candidate.reason, ""
    return "pending", candidate.reason, ""


def _make_finding(
    finding_id: int,
    candidate: Candidate,
    depth: int,
    parent: Optional[int],
    virtual_path: str,
    list_only: bool,
) -> Finding:
    status, reason, error_code = _candidate_initial_status(candidate, list_only)
    finding = Finding(
        id=finding_id,
        parent=parent,
        depth=depth,
        offset=candidate.offset,
        type=candidate.type,
        label=candidate.label,
        status=status,
        reason=reason,
        compressed_size=candidate.container_size,
        info=dict(candidate.fields),
        virtual_path=virtual_path,
        error_code=error_code,
    )
    if list_only:
        finding.uncompressed_size = None
    return finding


def _emit(progress: ProgressFn, message: str) -> None:
    if progress is not None:
        try:
            progress(message)
        except Exception:
            pass


def probe_budget_for_limits(limits: Limits) -> int:
    """Output budget used while probing streams for candidate de-duplication.

    It never drops below the extraction per-file limit, so any stream that
    could actually be extracted completely is also measured completely during
    de-duplication (preventing duplicate findings on large concatenated
    streams). The default 128 MiB floor keeps --list bounded.
    """

    return max(streams.PROBE_MAX_OUTPUT, limits.max_file_bytes + 1)


def _filter_covered(
    view: FileView,
    candidates: List[Candidate],
    probe_max_output: Optional[int] = None,
) -> List[Candidate]:
    """Drop candidates that lie inside a sibling archive/filesystem range.

    A ZIP has one local header per entry and a TAR has one ``ustar`` header per
    member; scanning every offset finds all of them. Only the outermost
    container is a top-level finding here: its extracted files are scanned
    recursively, so a nested archive is reported as a child at the right depth
    instead of as a duplicate sibling.
    """

    if probe_max_output is None:
        probe_max_output = streams.PROBE_MAX_OUTPUT
    kept: List[Candidate] = []
    covered_until = 0
    for candidate in sorted(candidates, key=lambda c: (c.offset, c.magic_offset, c.type)):
        if candidate.offset < covered_until:
            continue
        kept.append(candidate)
        if candidate.status != "ok" or not candidate.extractable:
            continue
        size_end: Optional[int] = None
        cover_end: Optional[int] = None
        try:
            if candidate.type == "zip":
                bounds = streams.find_zip_bounds(view, candidate.offset)
                if bounds is not None:
                    size_end = bounds.end
                    cover_end = bounds.end
                else:
                    local_end = streams.zip_local_extent(view, candidate.offset)
                    if local_end is not None and local_end > candidate.offset:
                        cover_end = local_end
            elif candidate.type == "tar":
                tar_end, walk_status, _reason, tar_cover = streams._walk_tar(
                    view, candidate.offset
                )
                if walk_status == "" and tar_end > candidate.offset:
                    size_end = tar_end
                    cover_end = tar_end
                elif walk_status in ("truncated", "error") and tar_cover > candidate.offset:
                    # Cover only verified complete members, never the declared
                    # payload of an incomplete member.
                    cover_end = tar_cover
            elif candidate.type in ("gzip", "xz", "bzip2"):
                probed = streams.probe_stream_extent(
                    view,
                    candidate.offset,
                    candidate.type,
                    max_output=probe_max_output,
                )
                if probed is not None and probed > candidate.offset:
                    size_end = probed
                    cover_end = probed
            elif candidate.type in ("squashfs", "cramfs"):
                if candidate.type == "squashfs" and candidate.fields.get(
                    "compression_id"
                ) not in (1, 4):
                    continue
                if candidate.container_size is not None:
                    size_end = candidate.offset + candidate.container_size
                    cover_end = size_end
                elif candidate.type == "cramfs":
                    # Old CramFS without FSID v2 has no size field; its reader
                    # uses this same conservative limit.
                    limit_end = candidate.offset + min(
                        view.size - candidate.offset, 1 << 28
                    )
                    if limit_end > candidate.offset:
                        cover_end = limit_end
        except Exception:
            # Extent probing is only a de-duplication optimisation; a
            # malformed candidate must never break the scan.
            size_end = None
            cover_end = None
        if size_end is not None and size_end > candidate.offset:
            if candidate.container_size is None:
                # Useful for --list: compressed span is known even though no
                # extraction is performed. Extraction overrides this with the
                # exact consumed size reported by the extractor.
                candidate.container_size = size_end - candidate.offset
            if cover_end is None or size_end > cover_end:
                cover_end = size_end
        if cover_end is not None and cover_end > covered_until:
            covered_until = cover_end
    return kept


def scan_input(
    input_path: str,
    max_candidates: int = MAX_SCAN_CANDIDATES,
    probe_max_output: Optional[int] = None,
) -> Tuple[ScanOutcome, int, str]:
    """Scan a file without extracting anything; returns outcome, size, sha256."""

    try:
        with FileView(input_path) as view:
            size = view.size
            digest = view.sha256()
            outcome = scan_view(view, max_candidates=max_candidates)
            outcome.candidates = _filter_covered(
                view, outcome.candidates, probe_max_output=probe_max_output
            )
            return outcome, size, digest
    except OSError as exc:
        raise UsageError("cannot read input %s: %s" % (input_path, exc))


def scan_file(
    input_path: str,
    max_candidates: int = MAX_SCAN_CANDIDATES,
    probe_max_output: Optional[int] = None,
) -> ScanOutcome:
    """Public scan-only helper (de-duplicated candidates, no extraction)."""

    return scan_input(
        input_path,
        max_candidates=max_candidates,
        probe_max_output=probe_max_output,
    )[0]


def list_findings(
    input_path: str,
    max_candidates: int = MAX_SCAN_CANDIDATES,
    probe_max_output: Optional[int] = None,
) -> Tuple[List[Finding], ScanOutcome, int, str]:
    """Find containers and return flat depth-1 Finding records for --list."""

    outcome, size, digest = scan_input(
        input_path,
        max_candidates=max_candidates,
        probe_max_output=probe_max_output,
    )
    findings: List[Finding] = []
    for candidate in outcome.candidates:
        finding = _make_finding(
            len(findings) + 1,
            candidate,
            depth=1,
            parent=None,
            virtual_path="input@0x%x" % candidate.offset,
            list_only=True,
        )
        findings.append(finding)
    return findings, outcome, size, digest


def _dispatch_extractor(
    finding_type: str, view: FileView, offset: int, sink: FindingSink
) -> None:
    if finding_type in STREAM_TYPES:
        streams.extract_stream(view, offset, finding_type, sink)
    elif finding_type == "zip":
        streams.extract_zip(view, offset, sink)
    elif finding_type == "tar":
        streams.extract_tar(view, offset, sink)
    elif finding_type == "squashfs":
        squashfs_mod.extract_squashfs(view, offset, sink)
    elif finding_type == "cramfs":
        cramfs_mod.extract_cramfs(view, offset, sink)
    else:
        raise UnsupportedError("extraction for %s is not implemented" % finding_type)


def _preflight_output(output_dir: str, overwrite: bool) -> Path:
    out = Path(output_dir)
    try:
        if out.is_symlink() and not out.exists():
            raise UsageError("output path is a dangling symlink: %s" % output_dir)
        if out.exists():
            if not out.is_dir():
                raise UsageError("output path exists and is not a directory: %s" % output_dir)
            try:
                non_empty = any(out.iterdir())
            except OSError as exc:
                raise UsageError("cannot inspect output directory %s: %s" % (output_dir, exc))
            if non_empty and not overwrite:
                raise UsageError(
                    "output directory is not empty (use --overwrite to reuse it): %s"
                    % output_dir
                )
    except OSError as exc:
        raise UsageError("cannot access output path %s: %s" % (output_dir, exc))
    return out


def _apply_result(finding: Finding, res: ExtractionResult, slug: str) -> None:
    finding.status = res.status
    finding.reason = res.reason
    finding.error_code = res.error_code
    finding.compressed_size = res.compressed_size
    finding.uncompressed_size = res.uncompressed_size
    finding.artifacts = res.artifacts
    finding.warnings = res.warnings
    finding.warnings_omitted = res.warnings_omitted
    finding.skipped = res.skipped
    if res.touched:
        finding.output_dir = slug
        if finding.type in STREAM_TYPES and len(res.artifacts) == 1:
            finding.output_path = slug + "/" + res.artifacts[0].rel_path
        else:
            finding.output_path = None
    else:
        finding.output_dir = None
        finding.output_path = None


def extract_file(
    input_path: str,
    output_dir: str = "fw_extracted",
    limits: Optional[Limits] = None,
    overwrite: bool = False,
    max_candidates: int = MAX_SCAN_CANDIDATES,
    progress: ProgressFn = None,
) -> Dict[str, Any]:
    """Recursively extract embedded containers and return the report dict."""

    limits = limits or Limits()
    check_limits(limits)
    out_path = _preflight_output(output_dir, overwrite)

    try:
        view = FileView(input_path)
    except OSError as exc:
        raise UsageError("cannot read input %s: %s" % (input_path, exc))

    try:
        size = view.size
        digest = view.sha256()
        _emit(progress, "scan input %s (%d bytes)" % (input_path, size))
        probe_cap = probe_budget_for_limits(limits)
        outcome = scan_view(view, max_candidates=max_candidates)
        outcome.candidates = _filter_covered(
            view, outcome.candidates, probe_max_output=probe_cap
        )
        run_warnings: List[str] = []
        if outcome.warning:
            run_warnings.append(outcome.warning)

        try:
            writer = OutputWriter(out_path, limits, overwrite)
        except UsageError:
            raise
        except OSError as exc:
            raise UsageError("cannot prepare output directory %s: %s" % (output_dir, exc))

        findings: List[Finding] = []
        queue: Deque[int] = deque()
        for candidate in outcome.candidates:
            finding = _make_finding(
                len(findings) + 1,
                candidate,
                depth=1,
                parent=None,
                virtual_path="input@0x%x" % candidate.offset,
                list_only=False,
            )
            findings.append(finding)
            if finding.status == "pending":
                queue.append(finding.id)

        io_error: Optional[str] = None

        while queue:
            finding_id = queue.popleft()
            finding = findings[finding_id - 1]
            if finding.status != "pending":
                continue
            if writer.budget.stopped:
                finding.status = STATUS_ERROR
                finding.error_code = "limit_exceeded"
                finding.reason = sanitize_text(
                    "not processed: %s"
                    % (writer.budget.stop_reason or "extraction limit reached"),
                    400,
                )
                continue
            if io_error is not None:
                finding.status = STATUS_ERROR
                finding.error_code = "write_error"
                finding.reason = sanitize_text("not processed: %s" % io_error, 400)
                continue

            slug = "%04d_%s_%08x" % (finding.id, finding.type, finding.offset)
            sink = FindingSink(writer, slug)
            res = sink.result
            _emit(
                progress,
                "extract #%d depth=%d %s@0x%x"
                % (finding.id, finding.depth, finding.type, finding.offset),
            )
            source_view: Optional[FileView] = None
            try:
                if finding.source_path is not None:
                    source_view = FileView(finding.source_path)
                dispatch_view = source_view if source_view is not None else view
                _dispatch_extractor(finding.type, dispatch_view, finding.offset, sink)
            except LimitExceeded as exc:
                res.status = STATUS_ERROR
                res.error_code = "limit_exceeded"
                res.reason = sanitize_text(str(exc), 400)
            except OutputError as exc:
                res.status = STATUS_ERROR
                res.error_code = "write_error"
                res.reason = sanitize_text(str(exc), 400)
                if io_error is None:
                    io_error = sanitize_text(str(exc), 400)
            except UnsupportedError as exc:
                res.status = STATUS_UNSUPPORTED
                res.error_code = "unsupported"
                res.reason = sanitize_text(str(exc), 400)
            except TruncatedError as exc:
                res.status = STATUS_TRUNCATED
                res.error_code = "truncated"
                res.reason = sanitize_text(str(exc), 400)
            except ExtractionError as exc:
                res.status = STATUS_ERROR
                res.error_code = "corrupt"
                res.reason = sanitize_text(str(exc), 400)
            except OSError as exc:
                res.status = STATUS_ERROR
                res.error_code = "io_error"
                res.reason = sanitize_text(str(exc), 400)
                if io_error is None:
                    io_error = sanitize_text("%s: %s" % (type(exc).__name__, exc), 400)
            except Exception as exc:  # defensive: malformed input must not crash fwx
                res.status = STATUS_ERROR
                res.error_code = "internal"
                res.reason = sanitize_text(
                    "extraction failed: %s: %s" % (type(exc).__name__, exc), 400
                )
            finally:
                if source_view is not None:
                    source_view.close()
            res.refresh_size()
            if res.status not in RESULT_STATUSES:
                res.status = STATUS_ERROR
                res.error_code = res.error_code or "internal"
                res.reason = res.reason or "extractor returned an invalid status"
            _apply_result(finding, res, slug)
            if not res.touched:
                remove_empty_tree(Path(writer.root_real) / slug, writer.root_real)

            _emit(
                progress,
                "  #%d -> %s, files=%d, bytes=%d"
                % (finding.id, finding.status, len(res.artifacts), res.uncompressed_size),
            )

            # Recurse into every completely written artifact, up to max-depth.
            if writer.budget.stopped or io_error is not None:
                continue
            if finding.depth >= limits.max_depth:
                continue
            for artifact in res.artifacts:
                artifact_path = Path(writer.root_real) / slug
                for piece in artifact.rel_path.split("/"):
                    artifact_path = artifact_path / piece
                artifact_virtual = "%d:/%s" % (finding.id, artifact.rel_path)
                try:
                    child_view = FileView(str(artifact_path))
                except OSError as exc:
                    res.warn(
                        "cannot rescan extracted file %s: %s"
                        % (artifact.rel_path, sanitize_text(str(exc), 160))
                    )
                    finding.warnings = res.warnings
                    finding.warnings_omitted = res.warnings_omitted
                    continue
                try:
                    child_outcome = scan_view(child_view, max_candidates=max_candidates)
                    child_outcome.candidates = _filter_covered(
                        child_view,
                        child_outcome.candidates,
                        probe_max_output=probe_cap,
                    )
                except Exception as exc:
                    res.warn(
                        "cannot scan extracted file %s: %s"
                        % (artifact.rel_path, sanitize_text(str(exc), 160))
                    )
                    finding.warnings = res.warnings
                    finding.warnings_omitted = res.warnings_omitted
                    child_outcome = None
                finally:
                    child_view.close()
                if child_outcome is None:
                    continue
                if child_outcome.warning:
                    run_warnings.append(
                        "%s inside finding #%d: %s"
                        % (artifact.rel_path, finding.id, child_outcome.warning)
                    )
                for child_candidate in child_outcome.candidates:
                    child = _make_finding(
                        len(findings) + 1,
                        child_candidate,
                        depth=finding.depth + 1,
                        parent=finding.id,
                        virtual_path="%s@0x%x" % (artifact_virtual, child_candidate.offset),
                        list_only=False,
                    )
                    child.source_path = str(artifact_path)
                    findings.append(child)
                    finding.children.append(child.id)
                    if child.status == "pending":
                        queue.append(child.id)

        # ------------------------------------------------------------------
        # Assemble report
        # ------------------------------------------------------------------
        finding_dicts: List[Dict[str, Any]] = []
        files: List[Dict[str, Any]] = []
        path_map: Dict[str, str] = {}
        for finding in findings:
            artifacts_out: List[Dict[str, Any]] = []
            for artifact in finding.artifacts:
                virtual = "%d:/%s" % (finding.id, artifact.rel_path)
                real_rel = "%s/%s" % (finding.output_dir, artifact.rel_path)
                entry = {
                    "finding": finding.id,
                    "virtual_path": virtual,
                    "output_path": real_rel,
                    "size": artifact.size,
                    "sha256": artifact.sha256,
                }
                files.append(entry)
                path_map[virtual] = real_rel
                artifacts_out.append(
                    {
                        "virtual_path": virtual,
                        "output_path": real_rel,
                        "size": artifact.size,
                        "sha256": artifact.sha256,
                    }
                )
            finding_dicts.append(
                {
                    "id": finding.id,
                    "parent": finding.parent,
                    "children": list(finding.children),
                    "depth": finding.depth,
                    "offset": finding.offset,
                    "type": finding.type,
                    "label": finding.label,
                    "status": finding.status,
                    "reason": finding.reason,
                    "error_code": finding.error_code,
                    "compressed_size": finding.compressed_size,
                    "uncompressed_size": finding.uncompressed_size,
                    "output_dir": finding.output_dir,
                    "output_path": finding.output_path,
                    "virtual_path": finding.virtual_path,
                    "files_written": len(finding.artifacts),
                    "skipped": finding.skipped,
                    "warnings": list(finding.warnings),
                    "warnings_omitted": finding.warnings_omitted,
                    "info": finding.info,
                    "artifacts": artifacts_out,
                }
            )

        by_id = {f["id"]: f for f in finding_dicts}

        def build_tree(node_id: int) -> Dict[str, Any]:
            node = by_id[node_id]
            return {
                "id": node["id"],
                "parent": node["parent"],
                "type": node["type"],
                "label": node["label"],
                "status": node["status"],
                "offset": node["offset"],
                "depth": node["depth"],
                "virtual_path": node["virtual_path"],
                "output_dir": node["output_dir"],
                "output_path": node["output_path"],
                "children": [build_tree(child_id) for child_id in node["children"]],
            }

        roots = [f for f in finding_dicts if f["parent"] is None]
        tree = [build_tree(root["id"]) for root in roots]

        counts: Dict[str, int] = {status: 0 for status in RESULT_STATUSES}
        for finding in findings:
            counts[finding.status] = counts.get(finding.status, 0) + 1
        files_written = sum(len(f.artifacts) for f in findings)
        summary = {
            "total_findings": len(findings),
            "by_status": counts,
            "files_written": files_written,
            "bytes_written": writer.budget.bytes_written,
            "limit_reached": sanitize_text(writer.budget.stop_reason)
            if writer.budget.stop_reason
            else None,
            "io_error": io_error,
            "scan_warning": outcome.warning,
        }

        report: Dict[str, Any] = {
            "tool": "fwx",
            "version": VERSION,
            "file": str(input_path),
            "size": size,
            "sha256": digest,
            "findings": finding_dicts,
            "tree": tree,
            "files": files,
            "path_map": path_map,
            "limits": limits.as_dict(),
            "summary": summary,
            "warnings": run_warnings,
        }
        _emit(progress, "done: %d findings, %d files written" % (len(findings), files_written))
        return report
    finally:
        view.close()


def report_has_write_error(report: Dict[str, Any]) -> bool:
    summary = report.get("summary")
    return bool(isinstance(summary, dict) and summary.get("io_error"))
