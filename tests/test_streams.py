"""Real extraction tests for gzip, xz and bzip2 streams."""

from __future__ import annotations

import gzip
import unittest
import zlib
from pathlib import Path

from fwx.models import Limits
from tests import helpers as h
from tests.common import TempDirTestCase


class StreamExtractionTests(TempDirTestCase):
    def _single(self, data: bytes, name: str = "input.bin"):
        report = self.extract(data, name=name)
        out = self.root / ("out_%d" % self._counter)
        return report, out

    def test_real_stdlib_gzip(self) -> None:
        payload = b"stdlib gzip payload\n" * 100
        packed = gzip.compress(payload, mtime=0)
        report, out = self._single(b"HEAD" + packed + b"TAIL")
        self.assertEqual(len(report["findings"]), 1)
        finding = report["findings"][0]
        self.assertEqual(finding["status"], "extracted")
        self.assertEqual(finding["offset"], 4)
        self.assertEqual(finding["compressed_size"], len(packed))
        self.assertEqual(finding["uncompressed_size"], len(payload))
        self.assertEqual(self.artifact_bytes(report, out), payload)
        self.assertEqual(report["files"][0]["output_path"], finding["output_dir"] + "/payload.bin")
        self.assert_no_temp_files()

    def test_gzip_header_fields_and_embedded_name(self) -> None:
        payload = b"named gzip payload" * 50
        packed = h.make_gzip(
            payload, name="hello.txt", comment="a comment", extra=b"\x01\x02\x03", hcrc=True
        )
        report, out = self._single(packed + b"trailing")
        finding = report["findings"][0]
        self.assertEqual(finding["status"], "extracted")
        self.assertEqual(finding["compressed_size"], len(packed))
        self.assertEqual(self.artifact_bytes(report, out), payload)
        self.assertTrue(report["files"][0]["output_path"].endswith("/hello.txt"))
        self.assertEqual(finding["info"]["name"], "hello.txt")
        self.assertEqual(finding["info"]["comment"], "a comment")

    def test_gzip_embedded_name_is_sanitised(self) -> None:
        packed = h.make_gzip(b"evil name payload", name="../../CON.txt")
        report, out = self._single(packed)
        finding = report["findings"][0]
        self.assertEqual(finding["status"], "extracted")
        rel = report["files"][0]["output_path"]
        self.assertTrue(rel.endswith("/_CON.txt"), rel)
        self.assertNotIn("..", Path(rel).parts)
        self.assertEqual((out / rel).read_bytes(), b"evil name payload")
        self.assertTrue(any("sanitized" in w for w in finding["warnings"]))
        self.assertFalse((self.root / "CON.txt").exists())

    def test_gzip_concatenated_members_are_one_stream(self) -> None:
        part1 = b"first-member-" * 100
        part2 = b"second-member-" * 100
        m1 = h.make_gzip(part1, name="first.bin")
        m2 = h.make_gzip(part2, name="second.bin")
        data = m1 + m2 + b"OUTER-TRAILING-DATA"
        report, out = self._single(data)
        self.assertEqual(len(report["findings"]), 1)
        finding = report["findings"][0]
        self.assertEqual(finding["status"], "extracted")
        self.assertEqual(finding["compressed_size"], len(m1) + len(m2))
        self.assertEqual(finding["uncompressed_size"], len(part1) + len(part2))
        self.assertEqual(self.artifact_bytes(report, out), part1 + part2)
        self.assertTrue(report["files"][0]["output_path"].endswith("/first.bin"))

    def test_gzip_followed_by_xz_does_not_eat_next_container(self) -> None:
        payload_gz = b"gzip payload" * 40
        payload_xz = b"xz payload" * 40
        gz = h.make_gzip(payload_gz)
        xz = h.make_xz(payload_xz)
        report, out = self._single(gz + xz + b"END")
        findings = report["findings"]
        self.assertEqual([f["type"] for f in findings], ["gzip", "xz"])
        self.assertEqual([f["status"] for f in findings], ["extracted", "extracted"])
        self.assertEqual(findings[0]["offset"], 0)
        self.assertEqual(findings[1]["offset"], len(gz))
        self.assertEqual(findings[0]["compressed_size"], len(gz))
        self.assertEqual(findings[1]["compressed_size"], len(xz))
        self.assertEqual(len(report["files"]), 2)
        outputs = {Path(e["output_path"]).name: (out / e["output_path"]).read_bytes() for e in report["files"]}
        self.assertEqual(outputs["payload.bin"], payload_xz)
        # The first stream's output contains only gzip bytes.
        gz_out = (out / report["files"][0]["output_path"]).read_bytes()
        self.assertEqual(gz_out, payload_gz)

    def test_xz_single_and_concatenated_with_padding(self) -> None:
        payload = b"xz payload " * 200
        xz = h.make_xz(payload)
        report, out = self._single(xz + b"TAIL")
        self.assertEqual(report["findings"][0]["compressed_size"], len(xz))
        self.assertEqual(self.artifact_bytes(report, out), payload)

        p1, p2, p3 = b"one" * 100, b"two" * 100, b"three" * 100
        x1, x2, x3 = h.make_xz(p1), h.make_xz(p2), h.make_xz(p3)
        # Stream padding between streams is four zero bytes per group.
        data = x1 + b"\x00\x00\x00\x00" + x2 + b"\x00" * 8 + x3 + b"TAIL"
        report2, out2 = self._single(data)
        self.assertEqual(len(report2["findings"]), 1)
        f = report2["findings"][0]
        self.assertEqual(f["status"], "extracted")
        self.assertEqual(f["compressed_size"], len(x1) + 4 + len(x2) + 8 + len(x3))
        self.assertEqual(self.artifact_bytes(report2, out2), p1 + p2 + p3)
        # Trailing zeros that are not followed by another stream are not eaten.
        report3, out3 = self._single(x1 + b"\x00\x00\x00\x00")
        self.assertEqual(report3["findings"][0]["compressed_size"], len(x1))
        self.assertEqual(self.artifact_bytes(report3, out3), p1)

    def test_xz_followed_by_other_data_is_extracted_without_internal_error(self) -> None:
        payload = b"xz payload with trailing data " * 100
        xz = h.make_xz(payload)
        long_junk = b"TRAILING-NON-XZ-DATA-" * 4  # >= 12 bytes, invalid XZ header

        report, out = self._single(xz + long_junk, name="xz_junk.bin")
        self.assertEqual(len(report["findings"]), 1)
        f = report["findings"][0]
        self.assertEqual(f["status"], "extracted", f["reason"])
        self.assertEqual(f["error_code"], "")
        self.assertEqual(f["compressed_size"], len(xz))
        self.assertEqual(self.artifact_bytes(report, out), payload)

        second_payload = b"second xz stream in a separate candidate"
        second = h.make_xz(second_payload)
        mixed = xz + h.make_gzip(b"gzip after xz")
        report2, out2 = self._single(mixed, name="xz_gzip.bin")
        self.assertEqual([f["type"] for f in report2["findings"]], ["xz", "gzip"])
        self.assertEqual([f["status"] for f in report2["findings"]], ["extracted", "extracted"])
        self.assertEqual(report2["findings"][0]["compressed_size"], len(xz))
        self.assertEqual((out2 / report2["files"][0]["output_path"]).read_bytes(), payload)
        self.assertEqual((out2 / report2["files"][1]["output_path"]).read_bytes(), b"gzip after xz")

        # Misaligned zero padding is not XZ stream padding: the first stream
        # must still extract, and the following valid XZ stream is its own finding.
        report3, out3 = self._single(xz + b"\x00\x00" + second, name="xz_misaligned.bin")
        self.assertEqual([f["type"] for f in report3["findings"]], ["xz", "xz"])
        self.assertEqual([f["status"] for f in report3["findings"]], ["extracted", "extracted"])
        self.assertEqual(report3["findings"][0]["compressed_size"], len(xz))
        self.assertEqual(report3["findings"][1]["offset"], len(xz) + 2)
        self.assertEqual(report3["findings"][1]["compressed_size"], len(second))
        outputs = sorted((out3 / e["output_path"]).read_bytes() for e in report3["files"])
        self.assertEqual(outputs, sorted([payload, second_payload]))

    def test_bzip2_data_empty_and_concatenated(self) -> None:
        payload = b"bzip2 payload " * 200
        bz = h.make_bzip2(payload)
        report, out = self._single(b"xx" + bz + b"yy")
        self.assertEqual(report["findings"][0]["offset"], 2)
        self.assertEqual(report["findings"][0]["compressed_size"], len(bz))
        self.assertEqual(self.artifact_bytes(report, out), payload)

        empty = h.make_bzip2(b"")
        self.assertEqual(len(empty), 14)
        report2, out2 = self._single(empty + b"trailing")
        self.assertEqual(report2["findings"][0]["status"], "extracted")
        self.assertEqual(report2["findings"][0]["compressed_size"], 14)
        self.assertEqual(report2["files"][0]["size"], 0)
        self.assertEqual(self.artifact_bytes(report2, out2), b"")

        data = empty + bz + empty
        report3, out3 = self._single(data)
        self.assertEqual(len(report3["findings"]), 1)
        self.assertEqual(report3["findings"][0]["compressed_size"], len(data))
        self.assertEqual(self.artifact_bytes(report3, out3), payload)

    def test_truncated_streams_leave_no_partial_files(self) -> None:
        payload = b"truncation test payload " * 500
        gz = h.make_gzip(payload)
        xz = h.make_xz(payload)
        bz = h.make_bzip2(payload)
        cases = [
            ("gzip_body", gz[: len(gz) // 2]),
            ("gzip_trailer", gz[:-1]),
            ("xz_body", xz[: len(xz) // 2]),
            ("xz_footer", xz[:-1]),
            ("bzip2_body", bz[: len(bz) // 2]),
            ("bzip2_tail", bz[:-1]),
        ]
        for label, data in cases:
            with self.subTest(label=label):
                report, out = self._single(data, name=label + ".bin")
                self.assertGreaterEqual(len(report["findings"]), 1)
                finding = report["findings"][0]
                self.assertEqual(finding["status"], "truncated", finding["reason"])
                self.assertEqual(report["summary"]["files_written"], 0)
                self.assertEqual(report["files"], [])
                self.assertFalse(any(p.is_file() for p in out.rglob("*")))
                self.assert_no_temp_files()

    def test_corrupt_streams_report_error_not_crash(self) -> None:
        payload = b"corruption test payload " * 500
        for kind, packed in (
            ("gzip", bytearray(h.make_gzip(payload))),
            ("xz", bytearray(h.make_xz(payload))),
            ("bzip2", bytearray(h.make_bzip2(payload))),
        ):
            with self.subTest(kind=kind):
                packed[-5] ^= 0xFF  # inside the stream checksum
                report, out = self._single(bytes(packed), name="corrupt_" + kind + ".bin")
                finding = report["findings"][0]
                self.assertEqual(finding["status"], "error", finding["reason"])
                self.assertIn(finding["error_code"], ("corrupt", "truncated"))
                self.assertEqual(report["files"], [])
                self.assertFalse(any(p.is_file() for p in out.rglob("*")))
                self.assert_no_temp_files()

    def test_gzip_bomb_is_stopped_by_really_written_bytes(self) -> None:
        bomb = gzip.compress(b"\x00" * (8 * 1024 * 1024), mtime=0)
        self.assertLess(len(bomb), 32 * 1024)
        limits = Limits(max_file_bytes=128 * 1024, max_total_bytes=4 * 1024 * 1024, max_files=100)
        report = self.extract(bomb, limits=limits)
        out = self.root / ("out_%d" % self._counter)
        finding = report["findings"][0]
        self.assertEqual(finding["status"], "error")
        self.assertEqual(finding["error_code"], "limit_exceeded")
        self.assertIn("max-file-bytes", finding["reason"])
        self.assertIsNone(finding["output_dir"])
        self.assertEqual(report["summary"]["files_written"], 0)
        self.assertEqual(report["summary"]["bytes_written"], 0)
        self.assertIsNotNone(report["summary"]["limit_reached"])
        self.assertFalse(any(p.is_file() for p in out.rglob("*")))
        self.assertFalse(any(p.is_dir() for p in out.iterdir()))
        self.assert_no_temp_files()


if __name__ == "__main__":
    unittest.main()
