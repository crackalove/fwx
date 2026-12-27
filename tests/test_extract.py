"""Recursive extraction, tree/report schema, limits and overwrite tests."""

from __future__ import annotations

import hashlib
import json
import os
import struct
import unittest
import zipfile
from pathlib import Path
from unittest import mock

from fwx import streams
from fwx.extract import extract_file
from fwx.models import Limits
from fwx.safety import UsageError
from tests import helpers as h
from tests.common import TempDirTestCase


class RecursiveExtractionTests(TempDirTestCase):
    def _nested_dump(self):
        deepest = b"deepest payload\n" * 20
        deep_xz = h.make_xz(deepest)
        inner_zip = h.make_zip({"level4.xz": deep_xz, "note.txt": b"note"})
        inner_tar = h.make_tar(
            {"hello.txt": b"hello nested", "inner.zip": inner_zip, "sub/leaf.bin": b"\x00\x01\x02"}
        )
        gz = h.make_gzip(inner_tar)  # no FNAME -> payload.bin
        dump = b"JUNK" * 7 + gz + b"TAIL" * 3
        return dump, {
            "deepest": deepest,
            "deep_xz": deep_xz,
            "inner_zip": inner_zip,
            "inner_tar": inner_tar,
            "gz": gz,
        }

    def test_nested_gzip_tar_zip_xz_tree_and_mapping(self) -> None:
        dump, parts = self._nested_dump()
        input_path = self.write_input(dump, "dump.bin")
        out = self.root / "out_nested"
        report = extract_file(str(input_path), str(out), Limits())

        required = {"tool", "version", "file", "size", "sha256", "findings", "tree", "limits", "summary"}
        self.assertTrue(required.issubset(report.keys()), required - set(report.keys()))
        self.assertEqual(report["tool"], "fwx")
        self.assertEqual(report["version"], "0.1.1")
        self.assertEqual(report["file"], str(input_path))
        self.assertEqual(report["size"], len(dump))
        self.assertEqual(report["sha256"], hashlib.sha256(dump).hexdigest())
        self.assertEqual(
            report["limits"],
            {
                "max_depth": 6,
                "max_files": 10000,
                "max_total_bytes": 512 * 1024 * 1024,
                "max_file_bytes": 64 * 1024 * 1024,
            },
        )

        findings = report["findings"]
        self.assertEqual([f["id"] for f in findings], [1, 2, 3, 4])
        self.assertEqual([f["type"] for f in findings], ["gzip", "tar", "zip", "xz"])
        self.assertEqual([f["depth"] for f in findings], [1, 2, 3, 4])
        self.assertEqual([f["parent"] for f in findings], [None, 1, 2, 3])
        self.assertEqual([f["children"] for f in findings], [[2], [3], [4], []])
        self.assertEqual([f["status"] for f in findings], ["extracted"] * 4)
        for f in findings:
            self.assertEqual(f["files_written"], len(f["artifacts"]))
        self.assertEqual([f["virtual_path"] for f in findings], [
            "input@0x1c",
            "1:/payload.bin@0x0",
            "2:/inner.zip@0x0",
            "3:/level4.xz@0x0",
        ])
        self.assertEqual(findings[0]["offset"], 28)
        self.assertEqual(findings[0]["compressed_size"], len(parts["gz"]))
        self.assertEqual(findings[1]["offset"], 0)
        self.assertEqual(findings[1]["compressed_size"], len(parts["inner_tar"]))
        self.assertEqual(findings[2]["compressed_size"], len(parts["inner_zip"]))
        self.assertEqual(findings[3]["compressed_size"], len(parts["deep_xz"]))
        self.assertEqual(findings[0]["output_path"], findings[0]["output_dir"] + "/payload.bin")
        self.assertEqual(findings[1]["output_dir"], "0002_tar_00000000")
        self.assertEqual(findings[2]["output_dir"], "0003_zip_00000000")
        self.assertEqual(findings[3]["output_dir"], "0004_xz_00000000")

        # Nested tree shape.
        tree = report["tree"]
        self.assertEqual(len(tree), 1)
        self.assertEqual(tree[0]["id"], 1)
        self.assertEqual(tree[0]["children"][0]["id"], 2)
        self.assertEqual(tree[0]["children"][0]["children"][0]["id"], 3)
        self.assertEqual(
            tree[0]["children"][0]["children"][0]["children"][0]["id"], 4
        )
        self.assertEqual(tree[0]["children"][0]["children"][0]["children"][0]["children"], [])

        # Virtual -> real mapping and bytes.
        self.assertEqual(len(report["files"]), 7)
        self.assertEqual(len(report["path_map"]), 7)
        expected_virtual = {
            "1:/payload.bin": ("0001_gzip_0000001c/payload.bin", parts["inner_tar"]),
            "2:/hello.txt": ("0002_tar_00000000/hello.txt", b"hello nested"),
            "2:/inner.zip": ("0002_tar_00000000/inner.zip", parts["inner_zip"]),
            "2:/sub/leaf.bin": ("0002_tar_00000000/sub/leaf.bin", b"\x00\x01\x02"),
            "3:/level4.xz": ("0003_zip_00000000/level4.xz", parts["deep_xz"]),
            "3:/note.txt": ("0003_zip_00000000/note.txt", b"note"),
            "4:/payload.bin": ("0004_xz_00000000/payload.bin", parts["deepest"]),
        }
        by_virtual = {e["virtual_path"]: e for e in report["files"]}
        self.assertEqual(set(by_virtual), set(expected_virtual))
        for virtual, (real_rel, payload) in expected_virtual.items():
            entry = by_virtual[virtual]
            self.assertEqual(entry["output_path"], real_rel)
            self.assertEqual(report["path_map"][virtual], real_rel)
            self.assertEqual(entry["size"], len(payload))
            self.assertEqual(entry["sha256"], hashlib.sha256(payload).hexdigest())
            actual = self.assert_inside(out, real_rel).read_bytes()
            self.assertEqual(actual, payload)
            self.assertEqual(entry["finding"], int(virtual.split(":")[0]))

        # Every file under the output directory is tracked, and no temp files remain.
        on_disk = sorted(p.relative_to(out).as_posix() for p in out.rglob("*") if p.is_file())
        self.assertEqual(on_disk, sorted(e["output_path"] for e in report["files"]))
        summary = report["summary"]
        self.assertEqual(summary["total_findings"], 4)
        self.assertEqual(summary["by_status"], {
            "extracted": 4, "truncated": 0, "suspect": 0, "unsupported": 0, "error": 0
        })
        self.assertEqual(summary["files_written"], 7)
        total_bytes = sum(len(payload) for _rel, payload in expected_virtual.values())
        self.assertEqual(summary["bytes_written"], total_bytes)
        self.assertIsNone(summary["limit_reached"])
        self.assertIsNone(summary["io_error"])
        # JSON serialisation of this exact report stays NUL-free and valid.
        from fwx.report import build_json
        text = build_json(report)
        self.assertNotIn("\x00", text)
        self.assertEqual(json.loads(text)["summary"]["files_written"], 7)
        self.assert_no_temp_files()

    def test_max_depth_limits_recursion(self) -> None:
        dump, parts = self._nested_dump()
        expectations = {
            1: (["gzip"], 1, ["payload.bin"]),
            2: (["gzip", "tar"], 4, ["payload.bin", "hello.txt", "inner.zip", "sub/leaf.bin"]),
            3: (["gzip", "tar", "zip"], 6, None),
            4: (["gzip", "tar", "zip", "xz"], 7, None),
        }
        for depth, (types, file_count, basenames) in expectations.items():
            with self.subTest(depth=depth):
                report = self.extract(dump, limits=Limits(max_depth=depth), name="depth_%d.bin" % depth)
                self.assertEqual([f["type"] for f in report["findings"]], types)
                self.assertEqual(report["summary"]["files_written"], file_count)
                self.assertTrue(all(f["status"] == "extracted" for f in report["findings"]))
                if basenames is not None:
                    actual_names = [e["output_path"].split("/", 1)[1] for e in report["files"]]
                    self.assertEqual(actual_names, basenames)

    def test_default_depth_six_caps_long_gzip_chain(self) -> None:
        payload = b"core payload"
        for _ in range(8):
            payload = h.make_gzip(payload)
        report = self.extract(payload, name="chain8.bin")
        findings = report["findings"]
        self.assertEqual(len(findings), 6)  # depth 1..6
        self.assertEqual([f["depth"] for f in findings], [1, 2, 3, 4, 5, 6])
        self.assertEqual(report["summary"]["files_written"], 6)
        self.assertTrue(all(f["status"] == "extracted" for f in findings))
        # The deepest written artifact still contains the next gzip member.
        last = report["files"][-1]
        out = self.root / ("out_%d" % self._counter)
        deepest_file = (out / last["output_path"]).read_bytes()
        self.assertTrue(deepest_file.startswith(b"\x1f\x8b\x08"))

        report8 = self.extract(payload, limits=Limits(max_depth=8), name="chain8_full.bin")
        self.assertEqual(len(report8["findings"]), 8)
        out8 = self.root / ("out_%d" % self._counter)
        self.assertEqual((out8 / report8["files"][-1]["output_path"]).read_bytes(), b"core payload")

    def test_probe_budget_scales_with_max_file_bytes_for_large_streams(self) -> None:
        part1 = b"A" * (300 * 1024)
        part2 = b"B" * (300 * 1024)
        gz1 = h.make_gzip(part1)
        gz2 = h.make_gzip(part2)
        limits = Limits(
            max_file_bytes=1024 * 1024,
            max_total_bytes=4 * 1024 * 1024,
            max_files=10,
        )
        # Force the raw probe floor far below the stream size. The probe
        # budget used by extraction must be raised to at least max_file_bytes,
        # otherwise the concatenated gzip would be split into two findings.
        with mock.patch.object(streams, "PROBE_MAX_OUTPUT", 1024):
            report = self.extract(gz1 + gz2, limits=limits, name="probe_scaled.bin")
        self.assertEqual(len(report["findings"]), 1, report["findings"])
        f = report["findings"][0]
        self.assertEqual(f["type"], "gzip")
        self.assertEqual(f["status"], "extracted", f["reason"])
        self.assertEqual(f["compressed_size"], len(gz1) + len(gz2))
        self.assertEqual(f["uncompressed_size"], len(part1) + len(part2))
        self.assertEqual(report["summary"]["files_written"], 1)
        out = self.root / ("out_%d" % self._counter)
        self.assertEqual((out / report["files"][0]["output_path"]).read_bytes(), part1 + part2)

    def test_identical_copies_at_different_offsets_are_both_extracted(self) -> None:
        gz = h.make_gzip(b"copy payload")
        report = self.extract(gz + b"SPLIT" + gz, name="copies.bin")
        self.assertEqual(len(report["findings"]), 2)
        self.assertEqual([f["status"] for f in report["findings"]], ["extracted", "extracted"])
        self.assertEqual([f["offset"] for f in report["findings"]], [0, len(gz) + 5])
        out = self.root / ("out_%d" % self._counter)
        for entry in report["files"]:
            self.assertEqual((out / entry["output_path"]).read_bytes(), b"copy payload")
        self.assertEqual(report["findings"][0]["output_dir"] != report["findings"][1]["output_dir"], True)
        self.assert_no_temp_files()


class LimitTests(TempDirTestCase):
    def test_max_files_stops_archive_and_marks_remaining_findings(self) -> None:
        tar = h.make_tar({"one.txt": b"1", "two.txt": b"2", "three.txt": b"3"})
        xz = h.make_xz(b"second root container")
        report = self.extract(tar + xz, limits=Limits(max_files=2), name="files_limit.bin")
        findings = report["findings"]
        self.assertEqual([f["type"] for f in findings], ["tar", "xz"])
        self.assertEqual(findings[0]["status"], "error")
        self.assertEqual(findings[0]["error_code"], "limit_exceeded")
        self.assertEqual(findings[0]["files_written"], 2)
        self.assertEqual(findings[1]["status"], "error")
        self.assertEqual(findings[1]["error_code"], "limit_exceeded")
        self.assertIn("not processed", findings[1]["reason"])
        self.assertEqual([Path(e["output_path"]).name for e in report["files"]], ["one.txt", "two.txt"])
        self.assertEqual(report["summary"]["files_written"], 2)
        self.assertIn("max-files", report["summary"]["limit_reached"])
        out = self.root / ("out_%d" % self._counter)
        self.assertEqual(
            sorted(p.relative_to(out).as_posix() for p in out.rglob("*") if p.is_file()),
            ["0001_tar_00000000/one.txt", "0001_tar_00000000/two.txt"],
        )
        self.assert_no_temp_files()

    def test_max_total_bytes_and_exact_limit(self) -> None:
        p1 = b"A" * 600
        p2 = b"B" * 400
        g1, g2 = h.make_gzip(p1), h.make_gzip(p2)
        limit = 1000
        # Put a non-gzip separator between the streams: adjacent gzip members
        # would correctly be treated as one concatenated gzip stream.
        gap = b"GAP!"
        # Exact total is allowed.
        ok = self.extract(g1 + gap + g2, limits=Limits(max_total_bytes=limit, max_files=2), name="exact.bin")
        self.assertEqual([f["status"] for f in ok["findings"]], ["extracted", "extracted"])
        self.assertEqual(ok["summary"]["bytes_written"], 1000)
        self.assertIsNone(ok["summary"]["limit_reached"])

        # One byte less fails on the second file and leaves the first intact.
        report = self.extract(g1 + gap + g2, limits=Limits(max_total_bytes=limit - 1, max_files=2), name="over.bin")
        self.assertEqual([f["status"] for f in report["findings"]], ["extracted", "error"])
        self.assertEqual(report["findings"][1]["error_code"], "limit_exceeded")
        self.assertEqual(report["summary"]["files_written"], 1)
        self.assertEqual(report["summary"]["bytes_written"], 600)
        self.assertIn("max-total-bytes", report["summary"]["limit_reached"])
        out = self.root / ("out_%d" % self._counter)
        self.assertEqual(
            sorted(p.relative_to(out).as_posix() for p in out.rglob("*") if p.is_file()),
            ["0001_gzip_00000000/payload.bin"],
        )
        self.assert_no_temp_files()

    def test_fake_declared_zip_size_does_not_stop_later_findings(self) -> None:
        archive = bytearray(
            h.make_zip({"a.bin": b"A" * 100}, compression=zipfile.ZIP_STORED)
        )
        local = archive.find(b"PK\x03\x04")
        struct.pack_into("<I", archive, local + 22, 0xFFFFFFF0)  # local uncompressed size
        eocd = archive.rfind(b"PK\x05\x06")
        central = struct.unpack_from("<I", archive, eocd + 16)[0]
        struct.pack_into("<I", archive, central + 24, 0xFFFFFFF0)  # central uncompressed size
        following = b"valid gzip after a ZIP with a fake declared size"
        dump = bytes(archive) + b"---GAP---" + h.make_gzip(following)
        report = self.extract(dump, name="fake_zip_size.bin")
        out = self.root / ("out_%d" % self._counter)
        self.assertEqual([f["type"] for f in report["findings"]], ["zip", "gzip"])
        zip_f, gzip_f = report["findings"]
        self.assertIn(zip_f["status"], ("error", "truncated"), zip_f["reason"])
        self.assertNotEqual(zip_f["error_code"], "limit_exceeded")
        self.assertEqual(zip_f["files_written"], 0)
        self.assertEqual(gzip_f["status"], "extracted", gzip_f["reason"])
        self.assertEqual(gzip_f["files_written"], 1)
        self.assertIsNone(report["summary"]["limit_reached"])
        self.assertEqual(report["summary"]["files_written"], 1)
        self.assertEqual((out / report["files"][0]["output_path"]).read_bytes(), following)
        self.assert_no_temp_files()

    def test_max_file_bytes_with_archive_entry(self) -> None:
        tar = h.make_tar({"small.txt": b"small", "large.bin": b"L" * 50000})
        report = self.extract(tar, limits=Limits(max_file_bytes=10000), name="per_file.bin")
        f = report["findings"][0]
        self.assertEqual(f["status"], "error")
        self.assertEqual(f["error_code"], "limit_exceeded")
        self.assertEqual(f["files_written"], 1)
        self.assertEqual([Path(e["output_path"]).name for e in report["files"]], ["small.txt"])
        self.assertIn("max-file-bytes", report["summary"]["limit_reached"])
        out = self.root / ("out_%d" % self._counter)
        self.assertFalse((out / f["output_dir"] / "large.bin").exists())
        self.assert_no_temp_files()


class OverwriteAndPreflightTests(TempDirTestCase):
    def test_nonempty_output_directory_requires_overwrite(self) -> None:
        inp = self.write_input(h.make_gzip(b"payload"), "in.bin")
        out = self.root / "out"
        out.mkdir()
        (out / "manual.txt").write_text("keep me", encoding="utf-8")
        with self.assertRaises(UsageError):
            extract_file(str(inp), str(out), Limits(), overwrite=False)
        self.assertEqual((out / "manual.txt").read_text(encoding="utf-8"), "keep me")
        self.assertEqual([p.name for p in out.iterdir()], ["manual.txt"])

        report = extract_file(str(inp), str(out), Limits(), overwrite=True)
        self.assertEqual(report["summary"]["files_written"], 1)
        self.assertEqual((out / "manual.txt").read_text(encoding="utf-8"), "keep me")
        self.assertEqual((out / report["files"][0]["output_path"]).read_bytes(), b"payload")
        self.assert_no_temp_files()

    def test_empty_existing_output_directory_is_allowed(self) -> None:
        inp = self.write_input(h.make_gzip(b"payload"), "in.bin")
        out = self.root / "empty_out"
        out.mkdir()
        report = extract_file(str(inp), str(out), Limits(), overwrite=False)
        self.assertEqual(report["summary"]["files_written"], 1)
        self.assertTrue((out / report["files"][0]["output_path"]).is_file())

    def test_overwrite_replaces_previous_outputs(self) -> None:
        inp1 = self.write_input(h.make_gzip(b"first version"), "v1.bin")
        out = self.root / "out_mod"
        first = extract_file(str(inp1), str(out), Limits(), overwrite=False)
        target = out / first["files"][0]["output_path"]
        self.assertEqual(target.read_bytes(), b"first version")

        inp2 = self.write_input(h.make_gzip(b"second version is longer"), "v2.bin")
        with self.assertRaises(UsageError):
            extract_file(str(inp2), str(out), Limits(), overwrite=False)
        self.assertEqual(target.read_bytes(), b"first version")

        second = extract_file(str(inp2), str(out), Limits(), overwrite=True)
        target2 = out / second["files"][0]["output_path"]
        self.assertEqual(target2.read_bytes(), b"second version is longer")
        self.assert_no_temp_files()

    def test_output_path_validation(self) -> None:
        inp = self.write_input(h.make_gzip(b"payload"), "in.bin")
        file_as_dir = self.root / "not_a_dir"
        file_as_dir.write_bytes(b"x")
        with self.assertRaises(UsageError):
            extract_file(str(inp), str(file_as_dir), Limits())
        missing = self.root / "does_not_exist.bin"
        with self.assertRaises(UsageError):
            extract_file(str(missing), str(self.root / "out_missing"), Limits())


class MixedOutcomeTests(TempDirTestCase):
    def test_unsupported_truncated_and_valid_candidates_together(self) -> None:
        png = h.make_png()
        valid_gz = h.make_gzip(b"valid payload")
        zip_data = h.make_zip({"a.txt": b"A" * 1000})
        broken_zip = zip_data[: len(zip_data) // 2]
        valid_tar = h.make_tar({"t.txt": b"tar payload"})
        dump = png + b"---" + valid_gz + b"---" + broken_zip + b"---" + valid_tar + b"END"
        report = self.extract(dump, name="mixed.bin")
        by_type = {}
        for f in report["findings"]:
            by_type.setdefault(f["type"], []).append(f)
        self.assertEqual(by_type["png"][0]["status"], "unsupported")
        self.assertEqual(by_type["png"][0]["files_written"], 0)
        self.assertEqual(by_type["gzip"][0]["status"], "extracted")
        self.assertEqual(len(by_type["zip"]), 1)
        self.assertEqual(by_type["zip"][0]["status"], "truncated")
        self.assertEqual(by_type["zip"][0]["files_written"], 0)
        self.assertEqual(by_type["tar"][0]["status"], "extracted")
        counts = report["summary"]["by_status"]
        self.assertEqual(counts["extracted"], 2)
        self.assertEqual(counts["unsupported"], 1)
        self.assertEqual(counts["truncated"], 1)
        self.assertEqual(counts["error"], 0)
        self.assertEqual(report["summary"]["files_written"], 2)
        out = self.root / ("out_%d" % self._counter)
        files = sorted(p.relative_to(out).as_posix() for p in out.rglob("*") if p.is_file())
        self.assertEqual(len(files), 2)
        self.assertFalse(any("_zip_" in f for f in files))
        self.assert_no_temp_files()


if __name__ == "__main__":
    unittest.main()
