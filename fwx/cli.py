"""Command-line interface for fwx."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, TextIO

from . import extract, report as report_mod
from .models import VERSION, Limits
from .safety import (
    FwxError,
    OutputError,
    UsageError,
    atomic_write_text,
    check_limits,
    is_within,
    parse_size,
    sanitize_text,
)

DEFAULT_MAX_DEPTH = 6
DEFAULT_MAX_FILES = 10000
DEFAULT_MAX_TOTAL = 512 * 1024 * 1024
DEFAULT_MAX_FILE = 64 * 1024 * 1024
CONSOLE_ROW_LIMIT = 200
CONSOLE_ROW_LIMIT_VERBOSE = 1000

EXIT_OK = 0
EXIT_USAGE = 2


def _positive_int(text: str) -> int:
    try:
        value = int(text, 10)
    except ValueError:
        raise argparse.ArgumentTypeError("expected an integer, got %r" % text)
    if value < 1:
        raise argparse.ArgumentTypeError("must be >= 1")
    return value


def _depth_int(text: str) -> int:
    value = _positive_int(text)
    if value > 64:
        raise argparse.ArgumentTypeError("must be between 1 and 64")
    return value


def _size_arg(text: str) -> int:
    try:
        value = parse_size(text)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc))
    if value < 1:
        raise argparse.ArgumentTypeError("must be positive")
    return value


class _SanitizingArgumentParser(argparse.ArgumentParser):
    """ArgumentParser whose error messages never echo raw control bytes."""

    def error(self, message: str) -> None:  # type: ignore[override]
        self.print_usage(sys.stderr)
        clean = sanitize_text(message, 1000)
        self.exit(2, "%s: error: %s\n" % (self.prog, clean))


def build_parser() -> argparse.ArgumentParser:
    parser = _SanitizingArgumentParser(
        prog="fwx",
        description=(
            "Recursive embedded-container finder and extractor for firmware "
            "images and raw dumps. Scans every offset, validates signatures "
            "structurally, extracts gzip/xz/bzip2/zip/tar/SquashFS/CramFS, "
            "recurses into extracted files and writes JSON/HTML reports."
        ),
        epilog=(
            "Exit codes: 0 = run completed (individual findings may be "
            "unsupported/truncated/error); 2 = argument, input, output or "
            "report write error. Size suffixes are binary: 512K, 100M, 2G."
        ),
    )
    parser.add_argument("input", help="firmware image or raw dump to scan")
    parser.add_argument(
        "-o",
        "--output",
        default="fw_extracted",
        metavar="OUTDIR",
        help="output directory (default: fw_extracted); not created by --list",
    )
    parser.add_argument(
        "--list",
        dest="list_only",
        action="store_true",
        help="only find and show candidates; write nothing (ignores --json/--html)",
    )
    parser.add_argument("--json", dest="json_path", metavar="PATH", help="write JSON report")
    parser.add_argument("--html", dest="html_path", metavar="PATH", help="write self-contained HTML report")
    parser.add_argument(
        "--max-depth",
        type=_depth_int,
        default=DEFAULT_MAX_DEPTH,
        metavar="N",
        help="maximum container nesting depth, 1..64 (default: 6)",
    )
    parser.add_argument(
        "--max-files",
        type=_positive_int,
        default=DEFAULT_MAX_FILES,
        metavar="N",
        help="maximum extracted files (default: 10000)",
    )
    parser.add_argument(
        "--max-total-bytes",
        type=_size_arg,
        default=DEFAULT_MAX_TOTAL,
        metavar="SIZE",
        help="maximum total extracted bytes (default: 512 MiB)",
    )
    parser.add_argument(
        "--max-file-bytes",
        type=_size_arg,
        default=DEFAULT_MAX_FILE,
        metavar="SIZE",
        help="maximum bytes per extracted file (default: 64 MiB)",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="allow reusing a non-empty output directory and overwriting report files",
    )
    verbosity = parser.add_mutually_exclusive_group()
    verbosity.add_argument("-q", "--quiet", action="store_true", help="suppress normal output")
    verbosity.add_argument(
        "-v",
        "--verbose",
        action="store_true",
        help="print progress and more findings to stderr/stdout",
    )
    parser.add_argument(
        "--version", action="version", version="fwx %s" % VERSION
    )
    return parser


def _configure_stdio() -> None:
    for stream in (sys.stdout, sys.stderr):
        try:
            reconfigure = getattr(stream, "reconfigure", None)
            if reconfigure is not None:
                reconfigure(errors="replace")
        except Exception:
            pass


def _write_text(stream: TextIO, text: str) -> None:
    """Write pre-sanitised text, with a final NUL guard."""

    try:
        stream.write(text.replace("\x00", "\\u0000"))
        if not text.endswith("\n"):
            stream.write("\n")
        stream.flush()
    except BrokenPipeError:
        pass


def _out(text: str) -> None:
    _write_text(sys.stdout, text)


def _err(text: str) -> None:
    _write_text(sys.stderr, text)


def _error(message: str) -> None:
    _err("fwx: error: " + sanitize_text(message, 1000))


def _warning(message: str) -> None:
    _err("fwx: warning: " + sanitize_text(message, 1000))


def _same_path(first: Path, second: Path) -> bool:
    try:
        a = os.path.normcase(os.path.realpath(os.path.abspath(str(first))))
        b = os.path.normcase(os.path.realpath(os.path.abspath(str(second))))
        return a == b
    except OSError:
        return False


def _check_input(path_text: str) -> Optional[str]:
    path = Path(path_text)
    try:
        if not path.exists():
            return "input file does not exist: %s" % path_text
        if not path.is_file():
            return "input is not a regular file: %s" % path_text
    except OSError as exc:
        return "cannot access input %s: %s" % (path_text, exc)
    return None


def _check_report_target(path_text: str, overwrite: bool, input_path: str, label: str) -> Optional[str]:
    target = Path(path_text)
    try:
        if target.exists():
            if target.is_dir():
                return "%s report path is a directory: %s" % (label, path_text)
            if not overwrite:
                return "%s report already exists (use --overwrite): %s" % (label, path_text)
        if _same_path(target, Path(input_path)):
            return "%s report path must not overwrite the input file" % label
        # Walk up to the nearest existing ancestor; it must be a directory.
        ancestor = target.parent
        while not ancestor.exists() and ancestor != ancestor.parent:
            ancestor = ancestor.parent
        if ancestor.exists() and not ancestor.is_dir():
            return "%s report parent is not a directory: %s" % (label, ancestor)
    except OSError as exc:
        return "cannot access %s report path %s: %s" % (label, path_text, exc)
    return None


def _print_header(input_path: str, size: int, sha256: Optional[str], mode_line: str) -> None:
    _out("fwx %s - embedded firmware/container extractor" % VERSION)
    line = "Input : %s (%d bytes)" % (sanitize_text(input_path, 300), size)
    _out(line)
    if sha256:
        _out("SHA256: %s" % sha256)
    _out("Mode  : %s" % sanitize_text(mode_line, 300))


def _collect_warnings(report: Dict[str, Any]) -> List[str]:
    warnings: List[str] = []
    summary = report.get("summary") or {}
    for item in report.get("warnings") or []:
        warnings.append(sanitize_text(item, 500))
    if summary.get("limit_reached"):
        warnings.append("extraction stopped: %s" % sanitize_text(summary.get("limit_reached"), 500))
    if summary.get("io_error"):
        warnings.append("output write error: %s" % sanitize_text(summary.get("io_error"), 500))
    return warnings


def _print_warnings(report: Dict[str, Any]) -> None:
    for warning in _collect_warnings(report):
        _warning(warning)


def _run_list(args: argparse.Namespace, limits: Limits) -> int:
    if (args.json_path or args.html_path) and not args.quiet:
        _warning("--json/--html are ignored with --list; nothing is written")
    try:
        findings, outcome, size, digest = extract.list_findings(
            args.input, probe_max_output=extract.probe_budget_for_limits(limits)
        )
    except UsageError as exc:
        _error(str(exc))
        return EXIT_USAGE
    except OSError as exc:
        _error("cannot read input %s: %s" % (args.input, exc))
        return EXIT_USAGE
    report = report_mod.list_report_dict(
        findings, outcome.warning, args.input, size, digest, limits.as_dict()
    )
    if not args.quiet:
        _print_header(args.input, size, digest, "list only (nothing written)")
        max_rows = CONSOLE_ROW_LIMIT_VERBOSE if args.verbose else CONSOLE_ROW_LIMIT
        _out(report_mod.render_findings_table(report["findings"], max_rows=max_rows))
        _out("")
        _out(report_mod.render_summary(report))
    _print_warnings(report)
    return EXIT_OK


def _write_reports(args: argparse.Namespace, report: Dict[str, Any]) -> bool:
    ok = True
    targets = []
    if args.json_path:
        targets.append(("JSON", Path(args.json_path), report_mod.build_json(report)))
    if args.html_path:
        targets.append(("HTML", Path(args.html_path), report_mod.build_html(report)))
    for label, target, text in targets:
        try:
            atomic_write_text(target, text, overwrite=args.overwrite)
        except (OutputError, OSError) as exc:
            _error("cannot write %s report %s: %s" % (label, target, exc))
            ok = False
    return ok


def _run_extract(args: argparse.Namespace, limits: Limits) -> int:
    try:
        check_limits(limits)
    except UsageError as exc:
        _error(str(exc))
        return EXIT_USAGE

    def progress(message: str) -> None:
        if args.verbose and not args.quiet:
            _err("fwx: " + sanitize_text(message, 400))

    try:
        report = extract.extract_file(
            args.input,
            output_dir=args.output,
            limits=limits,
            overwrite=args.overwrite,
            progress=progress,
        )
    except UsageError as exc:
        _error(str(exc))
        return EXIT_USAGE
    except OutputError as exc:
        _error(str(exc))
        return EXIT_USAGE
    except FwxError as exc:
        _error(str(exc))
        return EXIT_USAGE
    except OSError as exc:
        _error("I/O error: %s" % exc)
        return EXIT_USAGE

    if not args.quiet:
        _print_header(
            args.input,
            report["size"],
            report["sha256"],
            "extract -> %s" % sanitize_text(args.output, 240),
        )
        max_rows = CONSOLE_ROW_LIMIT_VERBOSE if args.verbose else CONSOLE_ROW_LIMIT
        _out(report_mod.render_findings_table(report["findings"], max_rows=max_rows))
        _out("")
        _out(report_mod.render_summary(report))

    reports_ok = _write_reports(args, report)
    _print_warnings(report)
    if not reports_ok:
        return EXIT_USAGE
    if extract.report_has_write_error(report):
        return EXIT_USAGE
    return EXIT_OK


def main(argv: Optional[Sequence[str]] = None) -> int:
    _configure_stdio()
    parser = build_parser()
    try:
        args = parser.parse_args(argv)
    except SystemExit as exc:
        # argparse already printed help/error and uses the right exit code.
        return int(exc.code) if isinstance(exc.code, int) else EXIT_USAGE

    input_error = _check_input(args.input)
    if input_error:
        _error(input_error)
        return EXIT_USAGE

    limits = Limits(
        max_depth=args.max_depth,
        max_files=args.max_files,
        max_total_bytes=args.max_total_bytes,
        max_file_bytes=args.max_file_bytes,
    )
    if args.list_only:
        return _run_list(args, limits)

    # Report targets are validated before any extraction starts, so a bad
    # report path cannot leave half an extraction behind.
    if args.json_path and args.html_path:
        if _same_path(Path(args.json_path), Path(args.html_path)):
            _error("--json and --html must point to different files")
            return EXIT_USAGE
    if args.json_path:
        err = _check_report_target(args.json_path, args.overwrite, args.input, "JSON")
        if err:
            _error(err)
            return EXIT_USAGE
        if is_within(Path(args.output), Path(args.json_path)):
            _error("JSON report path must be outside the output directory: %s" % args.json_path)
            return EXIT_USAGE
    if args.html_path:
        err = _check_report_target(args.html_path, args.overwrite, args.input, "HTML")
        if err:
            _error(err)
            return EXIT_USAGE
        if is_within(Path(args.output), Path(args.html_path)):
            _error("HTML report path must be outside the output directory: %s" % args.html_path)
            return EXIT_USAGE

    return _run_extract(args, limits)


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
