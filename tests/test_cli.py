"""End-to-end CLI tests run through ``python -m fwx`` subprocesses."""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import unittest
from pathlib import Path

from tests import helpers as h
from tests.common import TempDirTestCase

PROJECT_ROOT = Path(__file__).resolve().parents[1]


class CliTestCase(TempDirTestCase):
    def run_cli(self, *args: str) -> subprocess.CompletedProcess:
        env = os.environ.copy()
        existing = env.get("PYTHONPATH", "")
        env["PYTHONPATH"] = str(PROJECT_ROOT) + (os.pathsep + existing if existing else "")
        env["PYTHONIOENCODING"] = "utf-8"
        proc = subprocess.run(
            [sys.executable, "-m", "fwx", *args],
            cwd=str(self.root),
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=90,
        )
        self.assertNotIn(b"\x00", proc.stdout, "NUL in stdout")
        self.assertNotIn(b"\x00", proc.stderr, "NUL in stderr")
        return proc

    @staticmethod
    def out(proc: subprocess.CompletedProcess) -> str:
        return proc.stdout.decode("utf-8", "replace")

    @staticmethod
    def err(proc: subprocess.CompletedProcess) -> str:
        return proc.stderr.decode("utf-8", "replace")

    def assert_clean_failure(self, proc: subprocess.CompletedProcess) -> None:
        self.assertEqual(proc.returncode, 2)
        combined = self.out(proc) + self.err(proc)
        self.assertNotIn("Traceback", combined)
        self.assertIn("fwx: error:", self.err(proc))

    def _nested_dump(self) -> bytes:
        deepest = b"cli deepest payload\n" * 10
        inner_zip = h.make_zip({"level3.xz": h.make_xz(deepest), "note.txt": b"note"})
        inner_tar = h.make_tar({"hello.txt": b"hello cli", "inner.zip": inner_zip})
        return b"JUNK" * 5 + h.make_gzip(inner_tar) + b"TAIL"


class CliBasicsTests(CliTestCase):
    def test_help_and_version(self) -> None:
        proc = self.run_cli("--help")
        self.assertEqual(proc.returncode, 0, self.err(proc))
        text = self.out(proc)
        self.assertIn("usage: fwx", text)
        for option in (
            "--list",
            "--json",
            "--html",
            "--max-depth",
            "--max-files",
            "--max-total-bytes",
            "--max-file-bytes",
            "--overwrite",
            "--quiet",
            "--verbose",
            "--version",
        ):
            self.assertIn(option, text)
        self.assertEqual(self.err(proc), "")
        self.assertEqual(list(self.root.iterdir()), [])

        proc2 = self.run_cli("--version")
        self.assertEqual(proc2.returncode, 0)
        self.assertEqual(self.out(proc2).strip(), "fwx 0.1.1")
        self.assertEqual(list(self.root.iterdir()), [])

        proc3 = self.run_cli()
        self.assert_clean_failure(proc3)
        self.assertIn("usage: fwx", self.err(proc3))

    def test_list_writes_nothing(self) -> None:
        gz = h.make_gzip(b"list payload")
        png = h.make_png()
        broken_zip = h.make_zip({"a.txt": b"A" * 500})[:20]
        inp = self.write_input(gz + b"---" + png + b"---" + broken_zip, "list_input.bin")

        proc = self.run_cli(
            str(inp),
            "--list",
            "-o",
            "should_not_exist",
            "--json",
            "should_not_exist.json",
            "--html",
            "should_not_exist.html",
        )
        self.assertEqual(proc.returncode, 0, self.err(proc))
        stdout = self.out(proc)
        stderr = self.err(proc)
        self.assertIn("Mode  : list only (nothing written)", stdout)
        self.assertIn("gzip", stdout)
        self.assertIn("detected", stdout)
        self.assertIn("png", stdout)
        self.assertIn("unsupported", stdout)
        self.assertIn("zip", stdout)
        self.assertIn("truncated", stdout)
        self.assertIn("Findings: 3", stdout)
        self.assertIn("detected 1", stdout)
        self.assertIn("--json/--html are ignored", stderr)
        self.assertNotIn("Traceback", stdout + stderr)
        self.assertFalse((self.root / "should_not_exist").exists())
        self.assertFalse((self.root / "should_not_exist.json").exists())
        self.assertFalse((self.root / "should_not_exist.html").exists())
        self.assertFalse((self.root / "fw_extracted").exists())
        self.assertEqual(sorted(p.name for p in self.root.iterdir()), ["list_input.bin"])

        quiet = self.run_cli(str(inp), "--list", "--quiet")
        self.assertEqual(quiet.returncode, 0)
        self.assertEqual(quiet.stdout, b"")
        self.assertEqual(quiet.stderr, b"")
        self.assertEqual(sorted(p.name for p in self.root.iterdir()), ["list_input.bin"])


class CliExtractionTests(CliTestCase):
    def test_extract_with_json_html_verbose(self) -> None:
        dump = self._nested_dump()
        inp = self.write_input(dump, "firmware dump.bin")
        proc = self.run_cli(
            str(inp),
            "-o",
            "out",
            "--json",
            "report.json",
            "--html",
            "report.html",
            "--verbose",
        )
        self.assertEqual(proc.returncode, 0, self.err(proc))
        stdout, stderr = self.out(proc), self.err(proc)
        self.assertNotIn("Traceback", stdout + stderr)
        self.assertIn("fwx 0.1.1", stdout)
        self.assertIn("Findings:", stdout)
        self.assertIn("Files written:", stdout)
        self.assertIn("extracted", stdout)
        self.assertIn("fwx: extract #1", stderr)
        self.assertIn("fwx: done:", stderr)

        json_path = self.root / "report.json"
        html_path = self.root / "report.html"
        self.assertTrue(json_path.is_file())
        self.assertTrue(html_path.is_file())
        json_bytes = json_path.read_bytes()
        html_bytes = html_path.read_bytes()
        self.assertNotIn(b"\x00", json_bytes)
        self.assertNotIn(b"\x00", html_bytes)
        report = json.loads(json_bytes.decode("utf-8"))
        self.assertEqual(report["tool"], "fwx")
        self.assertEqual(report["version"], "0.1.1")
        self.assertEqual(report["file"], str(inp))
        self.assertEqual(report["size"], len(dump))
        self.assertEqual(report["sha256"], hashlib.sha256(dump).hexdigest())
        for key in ("findings", "tree", "limits", "summary", "files", "path_map"):
            self.assertIn(key, report)
        self.assertEqual([f["type"] for f in report["findings"]], ["gzip", "tar", "zip", "xz"])
        self.assertEqual([f["status"] for f in report["findings"]], ["extracted"] * 4)
        self.assertEqual(report["summary"]["files_written"], 6)
        self.assertEqual(report["findings"][0]["files_written"], 1)
        self.assertEqual(report["findings"][1]["parent"], 1)
        self.assertEqual(report["findings"][2]["parent"], 2)
        self.assertEqual(report["findings"][3]["parent"], 3)
        self.assertEqual(len(report["files"]), 6)
        # Files exist under out/ and match report hashes.
        out_dir = self.root / "out"
        for entry in report["files"]:
            target = out_dir / entry["output_path"]
            self.assertTrue(target.is_file(), target)
            data = target.read_bytes()
            self.assertEqual(hashlib.sha256(data).hexdigest(), entry["sha256"])
        # The deepest payload is the bytes built by the test.
        deepest = next(e for e in report["files"] if e["virtual_path"].endswith(":/payload.bin") and e["finding"] == 4)
        self.assertEqual((out_dir / deepest["output_path"]).read_bytes(), b"cli deepest payload\n" * 10)

        html_text = html_bytes.decode("utf-8")
        self.assertIn("<!DOCTYPE html>", html_text)
        self.assertIn("Extraction tree", html_text)
        self.assertIn('class="tree"', html_text)
        self.assertIn("Virtual → real path map", html_text)
        self.assertNotIn("<script", html_text.lower())
        self.assertNotIn("http://", html_text.lower())
        self.assertNotIn("https://", html_text.lower())
        # No temporary files anywhere in the test root.
        self.assertEqual(list(self.root.rglob("*.part")), [])
        # Every regular file in out/ is tracked by the report.
        on_disk = sorted(p.relative_to(out_dir).as_posix() for p in out_dir.rglob("*") if p.is_file())
        self.assertEqual(on_disk, sorted(e["output_path"] for e in report["files"]))

    def test_quiet_suppresses_stdout_but_writes_everything(self) -> None:
        inp = self.write_input(h.make_gzip(b"quiet payload"), "quiet.bin")
        proc = self.run_cli(str(inp), "-o", "out_q", "--json", "q.json", "--html", "q.html", "--quiet")
        self.assertEqual(proc.returncode, 0, self.err(proc))
        self.assertEqual(proc.stdout, b"")
        self.assertEqual(proc.stderr, b"")
        self.assertTrue((self.root / "out_q" / "0001_gzip_00000000" / "payload.bin").is_file())
        self.assertTrue((self.root / "q.json").is_file())
        self.assertTrue((self.root / "q.html").is_file())
        self.assertEqual(json.loads((self.root / "q.json").read_text(encoding="utf-8"))["summary"]["files_written"], 1)

    def test_unsupported_and_truncated_still_exit_zero(self) -> None:
        png = h.make_png()
        valid_gz = h.make_gzip(b"valid payload")
        broken_zip = h.make_zip({"a.txt": b"A" * 1000})[:60]
        inp = self.write_input(png + b"---" + valid_gz + b"---" + broken_zip, "mixed.bin")
        proc = self.run_cli(str(inp), "-o", "out_mixed", "--json", "mixed.json")
        self.assertEqual(proc.returncode, 0, self.err(proc))
        report = json.loads((self.root / "mixed.json").read_text(encoding="utf-8"))
        statuses = {f["type"]: f["status"] for f in report["findings"]}
        self.assertEqual(statuses["png"], "unsupported")
        self.assertEqual(statuses["gzip"], "extracted")
        self.assertEqual(statuses["zip"], "truncated")
        self.assertEqual(report["summary"]["files_written"], 1)
        self.assertEqual(self.err(proc), "")
        self.assertIn("unsupported", self.out(proc))
        self.assertIn("truncated", self.out(proc))

    def test_limit_reached_exits_zero_with_warning(self) -> None:
        tar = h.make_tar({"one.txt": b"1", "two.txt": b"2", "three.txt": b"3"})
        inp = self.write_input(tar, "limited.tar.bin")
        proc = self.run_cli(str(inp), "-o", "out_lim", "--json", "lim.json", "--max-files", "2")
        self.assertEqual(proc.returncode, 0, self.err(proc))
        self.assertIn("Stopped by limit:", self.out(proc))
        self.assertIn("fwx: warning: extraction stopped: max-files", self.err(proc))
        report = json.loads((self.root / "lim.json").read_text(encoding="utf-8"))
        self.assertEqual(report["summary"]["files_written"], 2)
        self.assertIn("max-files", report["summary"]["limit_reached"])
        self.assertEqual(report["findings"][0]["error_code"], "limit_exceeded")
        self.assertFalse((self.root / "out_lim" / "0001_tar_00000000" / "three.txt").exists())
        self.assertEqual(list(self.root.rglob("*.part")), [])

        # Quiet still reports the limit warning on stderr.
        inp2 = self.write_input(tar, "limited2.tar.bin")
        quiet = self.run_cli(str(inp2), "-o", "out_lim2", "--max-files", "2", "--quiet")
        self.assertEqual(quiet.returncode, 0)
        self.assertEqual(quiet.stdout, b"")
        self.assertIn("fwx: warning: extraction stopped: max-files", self.err(quiet))

    def test_console_table_is_row_limited(self) -> None:
        pieces = []
        for index in range(220):
            pieces.append(h.make_gzip(("payload-%03d" % index).encode()))
            pieces.append(b"GAP!")
        inp = self.write_input(b"".join(pieces), "many.bin")
        proc = self.run_cli(str(inp), "-o", "out_many")
        self.assertEqual(proc.returncode, 0, self.err(proc))
        stdout = self.out(proc)
        self.assertIn("... and 20 more findings", stdout)
        self.assertIn("Findings: 220", stdout)
        self.assertLess(len(stdout.splitlines()), 230)
        self.assertNotIn("#220", stdout)
        self.assertEqual(len(list((self.root / "out_many").glob("0001_gzip_*"))), 1)
        self.assertEqual(json_count_files(self.root / "out_many"), 220)


def json_count_files(out_dir: Path) -> int:
    return sum(1 for p in out_dir.rglob("*") if p.is_file())


class CliErrorTests(CliTestCase):
    def _valid_input(self) -> Path:
        return self.write_input(h.make_gzip(b"some payload"), "valid.bin")

    def test_missing_and_bad_inputs(self) -> None:
        self.assert_clean_failure(self.run_cli("missing.bin"))
        directory = self.root / "a_directory"
        directory.mkdir()
        self.assert_clean_failure(self.run_cli(str(directory)))

    def test_bad_numeric_arguments(self) -> None:
        inp = str(self._valid_input())
        cases = [
            [inp, "--max-depth", "0"],
            [inp, "--max-depth", "65"],
            [inp, "--max-depth", "abc"],
            [inp, "--max-files", "0"],
            [inp, "--max-total-bytes", "10X"],
            [inp, "--max-total-bytes", "0"],
            [inp, "--max-file-bytes", "-5M"],
            [inp, "--json"],
            [inp, "--unknown-option"],
        ]
        for args in cases:
            with self.subTest(args=args):
                proc = self.run_cli(*args)
                self.assertEqual(proc.returncode, 2)
                combined = self.out(proc) + self.err(proc)
                self.assertNotIn("Traceback", combined)
                self.assertFalse((self.root / "fw_extracted").exists())
                self.assertFalse((self.root / "out").exists())

    def test_report_path_errors_do_not_extract(self) -> None:
        inp = self._valid_input()

        # --json and --html pointing to the same file.
        proc = self.run_cli(str(inp), "-o", "out1", "--json", "same.json", "--html", "same.json")
        self.assert_clean_failure(proc)
        self.assertIn("must point to different files", self.err(proc))
        self.assertFalse((self.root / "out1").exists())
        self.assertFalse((self.root / "same.json").exists())

        # Report target equals the input file.
        original = inp.read_bytes()
        proc2 = self.run_cli(str(inp), "-o", "out2", "--json", str(inp))
        self.assert_clean_failure(proc2)
        self.assertEqual(inp.read_bytes(), original)
        self.assertFalse((self.root / "out2").exists())

        # Existing report file without --overwrite: fail before extraction.
        existing = self.root / "existing.json"
        existing.write_text("OLD REPORT", encoding="utf-8")
        proc3 = self.run_cli(str(inp), "-o", "out3", "--json", str(existing))
        self.assert_clean_failure(proc3)
        self.assertIn("already exists", self.err(proc3))
        self.assertEqual(existing.read_text(encoding="utf-8"), "OLD REPORT")
        self.assertFalse((self.root / "out3").exists())

        # Report path is a directory.
        report_dir = self.root / "report_dir"
        report_dir.mkdir()
        proc4 = self.run_cli(str(inp), "-o", "out4", "--json", str(report_dir))
        self.assert_clean_failure(proc4)
        self.assertFalse((self.root / "out4").exists())

        # Report parent is a file, not a directory.
        parent_file = self.root / "parent_file"
        parent_file.write_bytes(b"file")
        proc5 = self.run_cli(str(inp), "-o", "out5", "--html", str(parent_file / "report.html"))
        self.assert_clean_failure(proc5)
        self.assertFalse((self.root / "out5").exists())

        # Reports inside OUTDIR could overwrite extracted artifacts (especially
        # with --overwrite), so such paths are rejected before extraction.
        for flag, target_name in (("--json", "out6/report.json"), ("--html", "out6/report.html")):
            with self.subTest(flag=flag):
                proc6 = self.run_cli(str(inp), "-o", "out6", flag, target_name, "--overwrite")
                self.assert_clean_failure(proc6)
                self.assertIn("outside the output directory", self.err(proc6))
                self.assertFalse((self.root / "out6").exists())

    def test_existing_output_or_file_errors(self) -> None:
        inp = self.write_input(h.make_gzip(b"version one"), "one.bin")

        out = self.root / "out_busy"
        out.mkdir()
        (out / "keep.txt").write_text("keep", encoding="utf-8")
        proc = self.run_cli(str(inp), "-o", str(out), "--json", "busy.json")
        self.assert_clean_failure(proc)
        self.assertIn("not empty", self.err(proc))
        self.assertEqual((out / "keep.txt").read_text(encoding="utf-8"), "keep")
        self.assertEqual([p.name for p in out.iterdir()], ["keep.txt"])
        self.assertFalse((self.root / "busy.json").exists())

        file_as_out = self.root / "file_as_out"
        file_as_out.write_bytes(b"old")
        proc2 = self.run_cli(str(inp), "-o", str(file_as_out))
        self.assert_clean_failure(proc2)
        self.assertEqual(file_as_out.read_bytes(), b"old")

        proc3 = self.run_cli(str(inp), "-o", "out_ok", "--json", str(self.root / "no_parent_file" / "r.json"))
        # no_parent_file doesn't exist -> created as directory, so this should succeed.
        self.assertEqual(proc3.returncode, 0, self.err(proc3))
        self.assertTrue((self.root / "no_parent_file" / "r.json").is_file())
        self.assertEqual(list(self.root.rglob("*.part")), [])

    def test_overwrite_allows_rerun_and_updates_outputs(self) -> None:
        inp = self.write_input(h.make_gzip(b"first payload"), "same.bin")
        first = self.run_cli(str(inp), "-o", "out_ow", "--json", "ow.json", "--html", "ow.html")
        self.assertEqual(first.returncode, 0, self.err(first))
        target = self.root / "out_ow" / "0001_gzip_00000000" / "payload.bin"
        self.assertEqual(target.read_bytes(), b"first payload")
        old_report = (self.root / "ow.json").stat().st_mtime_ns

        inp.write_bytes(h.make_gzip(b"second payload changed"))
        second = self.run_cli(str(inp), "-o", "out_ow", "--json", "ow.json", "--html", "ow.html")
        self.assert_clean_failure(second)
        self.assertEqual(target.read_bytes(), b"first payload")

        third = self.run_cli(str(inp), "-o", "out_ow", "--json", "ow.json", "--html", "ow.html", "--overwrite")
        self.assertEqual(third.returncode, 0, self.err(third))
        self.assertEqual(target.read_bytes(), b"second payload changed")
        report = json.loads((self.root / "ow.json").read_text(encoding="utf-8"))
        self.assertEqual(report["summary"]["files_written"], 1)
        self.assertEqual(report["files"][0]["size"], len(b"second payload changed"))
        self.assertEqual(
            report["files"][0]["sha256"],
            hashlib.sha256(b"second payload changed").hexdigest(),
        )
        self.assertEqual(list(self.root.rglob("*.part")), [])


if __name__ == "__main__":
    unittest.main()
