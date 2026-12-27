"""JSON/HTML report generation, escaping and NUL-free output tests."""

from __future__ import annotations

import json
import unittest
from pathlib import Path

from fwx.report import (
    build_html,
    build_json,
    render_findings_table,
    render_summary,
)
from tests import helpers as h
from tests.common import TempDirTestCase


def malicious_report() -> dict:
    return {
        "tool": "fwx",
        "version": "0.1.1",
        "file": "firmware\x00<script>alert(1)</script>.bin",
        "size": 1,
        "sha256": "00",
        "findings": [
            {
                "id": 1,
                "parent": None,
                "children": [],
                "depth": 1,
                "offset": 0,
                "type": "gzip\x00",
                "label": "x\x1b[31m",
                "status": "extracted",
                "reason": "bad\x00reason\nnext",
                "error_code": "",
                "compressed_size": 1,
                "uncompressed_size": 1,
                "output_dir": "d\x00",
                "output_path": "d/x\x00",
                "virtual_path": "1:/\x00",
                "files_written": 0,
                "skipped": 0,
                "warnings": ["warn\x00<script>"],
                "warnings_omitted": 0,
                "info": {"name": "a\x00b"},
                "artifacts": [],
            }
        ],
        "tree": [
            {
                "id": 1,
                "parent": None,
                "type": "gzip\x00",
                "label": "x",
                "status": "extracted",
                "offset": 0,
                "depth": 1,
                "virtual_path": "v\x00",
                "output_dir": None,
                "output_path": None,
                "children": [],
            }
        ],
        "files": [],
        "path_map": {},
        "limits": {
            "max_depth": 6,
            "max_files": 10000,
            "max_total_bytes": 100,
            "max_file_bytes": 50,
        },
        "summary": {
            "total_findings": 1,
            "by_status": {"extracted": 1},
            "files_written": 0,
            "bytes_written": 0,
            "limit_reached": None,
            "io_error": None,
        },
        "warnings": ["global\x00warn"],
    }


class ReportSanitizationTests(unittest.TestCase):
    def test_json_sanitizes_nul_controls_and_escaping(self) -> None:
        text = build_json(malicious_report())
        self.assertNotIn("\x00", text)
        parsed = json.loads(text)
        self.assertNotIn("\x00", parsed["file"])
        self.assertIn("\\u0000", parsed["file"])
        self.assertIn("<script>alert(1)</script>", parsed["file"])  # JSON is parsed, not HTML
        finding = parsed["findings"][0]
        self.assertIn("\\u0000", finding["type"])
        self.assertIn("\\x1b", finding["label"])
        self.assertIn("\\n", finding["reason"])
        self.assertIn("\\u0000", finding["warnings"][0])
        self.assertIn("\\u0000", parsed["warnings"][0])
        self.assertIn("\\u0000", parsed["tree"][0]["virtual_path"])
        self.assertEqual(json.loads(build_json(parsed)), parsed)

    def test_html_escapes_and_is_self_contained(self) -> None:
        page = build_html(malicious_report())
        self.assertNotIn("\x00", page)
        lowered = page.lower()
        self.assertNotIn("<script", lowered)
        self.assertNotIn("http://", lowered)
        self.assertNotIn("https://", lowered)
        self.assertNotIn("<link", lowered)
        self.assertNotIn("@import", lowered)
        self.assertNotIn("src=", lowered)
        self.assertIn("<style>", lowered)
        self.assertIn("&lt;script&gt;alert(1)&lt;/script&gt;", page)
        self.assertIn("&lt;script&gt;", page)  # warning escaped too
        self.assertIn("\\u0000", page)
        self.assertIn("Extraction tree", page)
        self.assertIn("Findings", page)
        self.assertIn("fwx extraction report", page)
        self.assertIn("</html>", page)
        # No unescaped raw HTML injection from dynamic values.
        self.assertNotIn("<script>", page)
        self.assertNotIn("</script>", page)

    def test_text_renderers_sanitize_and_limit_rows(self) -> None:
        private = malicious_report()
        table = render_findings_table(private["findings"])
        self.assertNotIn("\x00", table)
        self.assertIn("gzip\\u...", table)
        self.assertNotIn("\x1b", table)
        summary = render_summary(private)
        self.assertNotIn("\x00", summary)
        findings = []
        for index in range(250):
            findings.append(
                {
                    "id": index + 1,
                    "depth": 1,
                    "offset": index * 10,
                    "type": "gzip",
                    "status": "extracted",
                    "compressed_size": 100 + index,
                    "uncompressed_size": 1000 + index,
                    "output_dir": "d%04d" % index,
                    "output_path": "d%04d/payload.bin" % index,
                }
            )
        limited = render_findings_table(findings, max_rows=200)
        lines = limited.splitlines()
        self.assertEqual(len(lines), 2 + 200 + 1)
        self.assertIn("... and 50 more findings", lines[-1])
        self.assertNotIn("d0249", limited)
        self.assertIn("d0000", limited)

        list_summary = render_summary(
            {
                "summary": {
                    "total_findings": 3,
                    "by_status": {"extracted": 0, "truncated": 1, "detected": 2},
                    "files_written": 0,
                    "bytes_written": 0,
                    "list_only": True,
                }
            }
        )
        self.assertIn("detected 2", list_summary)
        self.assertIn("truncated 1", list_summary)


class ActualReportTests(TempDirTestCase):
    def test_extracted_report_json_html_are_nul_free_with_hostile_names(self) -> None:
        inner = h.make_tar(
            {
                "safe.txt": b"safe",
                "ctrl\x01name\x1b.txt": b"ctrl",
                "<script>alert(1)</script>.txt": b"xss",
                "CON": b"reserved",
            }
        )
        gz = h.make_gzip(inner, name="evil\x01name.bin")
        report = self.extract(b"JUNK" + gz + b"TAIL", name="hostile.bin")
        out = self.root / ("out_%d" % self._counter)
        finding = report["findings"][0]
        self.assertEqual(finding["status"], "extracted", finding["reason"])
        self.assertEqual([f["type"] for f in report["findings"]], ["gzip", "tar"])
        self.assertEqual(report["summary"]["files_written"], 5)

        json_text = build_json(report)
        html_text = build_html(report)
        self.assertNotIn("\x00", json_text)
        self.assertNotIn("\x00", html_text)
        self.assertNotIn("<script>alert", html_text)
        self.assertNotIn("<script", html_text.lower())
        self.assertIn("&lt;script&gt;alert", html_text)
        parsed = json.loads(json_text)
        gzip_finding, tar_finding = parsed["findings"]
        self.assertEqual((gzip_finding["type"], tar_finding["type"]), ("gzip", "tar"))
        self.assertEqual(tar_finding["parent"], gzip_finding["id"])
        gzip_file = next(e for e in parsed["files"] if e["finding"] == gzip_finding["id"])
        self.assertEqual(Path(gzip_file["output_path"]).name, "evil_name.bin")
        self.assertEqual((out / gzip_file["output_path"]).read_bytes(), inner)

        # Verify expected sanitized on-disk names and contents for the TAR child.
        actual_files = {}
        for e in parsed["files"]:
            if e["finding"] != tar_finding["id"]:
                continue
            rel = e["output_path"]
            self.assertTrue(rel.startswith(tar_finding["output_dir"] + "/"))
            actual_files[rel.split("/", 1)[1]] = (out / rel).read_bytes()
        self.assertEqual(
            actual_files,
            {
                # '/' in the hostile name is a path separator, so it becomes
                # a safe directory + filename instead of escaping.
                "_script_alert(1)_/script_.txt": b"xss",
                "ctrl_name_.txt": b"ctrl",
                "_CON": b"reserved",
                "safe.txt": b"safe",
            },
        )
        extracted_dir = out / tar_finding["output_dir"]
        self.assertFalse(any(p.name.startswith("<") for p in extracted_dir.iterdir()))
        # Warnings carry the original names through the sanitizer, so neither
        # report can contain raw control bytes or executable markup.
        warn_text = "\n".join(
            parsed["warnings"] + gzip_finding["warnings"] + tar_finding["warnings"]
        )
        self.assertIn("embedded name sanitized", warn_text)
        self.assertIn("unsafe entry path sanitized", warn_text)
        self.assertEqual(warn_text.count("\x00"), 0)
        self.assertEqual(warn_text.count("\x1b"), 0)
        self.assertIn("\\x01", warn_text)
        self.assertEqual(parsed["file"], str(self.root / "hostile.bin"))

    def test_html_contains_tree_badges_and_path_map_from_real_report(self) -> None:
        inner_tar = h.make_tar({"hello.txt": b"hello", "sub/x.bin": b"x"})
        dump = h.make_gzip(inner_tar) + h.make_png()
        report = self.extract(dump, name="tree.bin")
        page = build_html(report)
        self.assertNotIn("\x00", page)
        self.assertIn('class="tree"', page)
        self.assertIn('class="badge ok"', page)
        self.assertIn('class="badge muted"', page)
        self.assertIn("Extraction tree", page)
        self.assertIn("Virtual → real path map", page)
        self.assertIn("0001_gzip_00000000/payload.bin", page)
        self.assertIn("0003_tar_00000000/hello.txt", page)
        self.assertIn("1:/payload.bin", page)
        self.assertIn("3:/hello.txt", page)
        self.assertIn(f"fwx {report['version']}", page)
        self.assertIn(hashlib_sha(inner_tar), page)


def hashlib_sha(data: bytes) -> str:
    import hashlib

    return hashlib.sha256(data).hexdigest()


if __name__ == "__main__":
    unittest.main()
