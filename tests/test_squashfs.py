"""SquashFS v4 reader tests using synthetic spec-built images."""

from __future__ import annotations

import hashlib
import struct
import unittest
from pathlib import Path
from typing import Any, Dict

from fwx.models import Limits
from tests import helpers as h
from tests.common import TempDirTestCase


class SquashFSTests(TempDirTestCase):
    def _extract_map(self, data: bytes, *, limits: Limits = None, name: str = "sf.bin"):
        report = self.extract(data, limits=limits, name=name)
        out = self.root / ("out_%d" % self._counter)
        return report, out

    def _artifact_map(self, finding: Dict[str, Any], out: Path) -> Dict[str, bytes]:
        result: Dict[str, bytes] = {}
        for entry in finding["artifacts"]:
            rel = entry["output_path"]
            payload = self.assert_inside(out, rel).read_bytes()
            self.assertEqual(hashlib.sha256(payload).hexdigest(), entry["sha256"])
            self.assertEqual(len(payload), entry["size"])
            prefix = finding["output_dir"] + "/"
            self.assertTrue(rel.startswith(prefix))
            result[rel[len(prefix) :]] = payload
        return result

    def test_little_endian_gzip_tree_and_bytes(self) -> None:
        file_a = b"hello squashfs " * 400  # 6000 bytes: full block + fragment tail
        file_big = h.pseudo_random(9000, seed=b"sf-big")  # extended inode, stored blocks + fragment
        file_tail = b"short tail data"
        file_conf = b"x=1\n"
        node = h.sf_node(
            files=[
                {"name": "a.txt", "data": file_a},
                {"name": "empty", "data": b""},
                {"name": "small.bin", "data": file_tail},
                {"name": "big.bin", "data": file_big, "extended": True},
            ],
            dirs=[
                ("etc", h.sf_node(files=[{"name": "conf", "data": file_conf}])),
                ("var", h.sf_node(dirs=[("log", h.sf_node(files=[("app.log", b"log line\n" * 50)]))])),
                ("emptydir", h.sf_node()),
            ],
            symlinks=[("link-to-a", "a.txt")],
            fifos=["fifo0"],
        )
        image = h.build_squashfs(node, endian="<", compression="gzip", block_size=4096)
        report, out = self._extract_map(b"JUNK" * 10 + image + b"TAIL" * 4, name="sf_le_gzip.bin")
        self.assertEqual(len(report["findings"]), 1)
        f = report["findings"][0]
        self.assertEqual(f["status"], "extracted", f["reason"])
        self.assertEqual(f["type"], "squashfs")
        self.assertEqual(f["offset"], 40)
        self.assertEqual(f["compressed_size"], len(image))
        expected = {
            "a.txt": file_a,
            "empty": b"",
            "small.bin": file_tail,
            "big.bin": file_big,
            "etc/conf": file_conf,
            "var/log/app.log": b"log line\n" * 50,
        }
        actual = self._artifact_map(f, out)
        self.assertEqual(actual, expected)
        self.assertEqual(f["uncompressed_size"], sum(len(v) for v in expected.values()))
        self.assertEqual(f["files_written"], len(expected))
        self.assertEqual(f["skipped"], 2)
        warnings = "\n".join(f["warnings"])
        self.assertIn("symlink skipped: link-to-a", warnings)
        self.assertIn("fifo skipped: fifo0", warnings)
        self.assertTrue((out / f["output_dir"] / "emptydir").is_dir())
        self.assertFalse((out / f["output_dir"] / "link-to-a").exists())
        self.assertFalse((out / f["output_dir"] / "fifo0").exists())
        self.assertEqual(report["summary"]["by_status"]["extracted"], 1)
        self.assert_no_temp_files()

    def test_big_endian_xz_extended_and_no_fragment(self) -> None:
        payload = h.pseudo_random(10000, seed=b"sf-be")  # partial tail stored as a real block
        text = b"big endian xz payload " * 300
        node = h.sf_node(
            files=[
                {"name": "raw.bin", "data": payload, "extended": True, "no_fragment": True},
                {"name": "text.txt", "data": text, "extended": True},
                {"name": "exact.bin", "data": b"Z" * 4096},
            ],
            dirs=[("sub", h.sf_node(files=[("x", b"x" * 100)]))],
        )
        image = h.build_squashfs(node, endian=">", compression="xz", block_size=4096)
        self.assertEqual(image[:4], b"sqsh")
        report, out = self._extract_map(image, name="sf_be_xz.bin")
        f = report["findings"][0]
        self.assertEqual(f["status"], "extracted", f["reason"])
        self.assertEqual(f["info"]["endian"], "big")
        self.assertEqual(f["info"]["compression"], "xz")
        self.assertEqual(f["compressed_size"], len(image))
        actual = self._artifact_map(f, out)
        self.assertEqual(
            actual,
            {"raw.bin": payload, "text.txt": text, "exact.bin": b"Z" * 4096, "sub/x": b"x" * 100},
        )
        self.assert_no_temp_files()

    def test_multiblock_metadata_and_multiple_fragment_blocks(self) -> None:
        expected: Dict[str, bytes] = {}
        files = []
        for index in range(300):
            data = (("file-%03d-" % index).encode() * (4 + index % 7))
            name = "f_%03d.bin" % index
            expected[name] = data
            files.append({"name": name, "data": data})
        tail = h.pseudo_random(6000, seed=b"sf-multi-tail")
        expected["sub/tail.bin"] = tail
        node = h.sf_node(files=files, dirs=[("sub", h.sf_node(files=[("tail.bin", tail)]))])
        image = h.build_squashfs(node, endian="<", compression="gzip", block_size=4096)
        # Sanity: the builder really produced multi-block metadata and >1 fragment.
        self.assertGreater(struct.unpack_from("<I", image, 16)[0], 1)
        report, out = self._extract_map(image, name="sf_multi.bin")
        self.assertEqual(len(report["findings"]), 1)
        f = report["findings"][0]
        self.assertEqual(f["status"], "extracted", f["reason"])
        self.assertEqual(f["files_written"], 301)
        actual = self._artifact_map(f, out)
        self.assertEqual(len(actual), 301)
        self.assertEqual(actual["f_000.bin"], expected["f_000.bin"])
        self.assertEqual(actual["f_299.bin"], expected["f_299.bin"])
        self.assertEqual(actual["sub/tail.bin"], tail)
        for name, data in expected.items():
            self.assertEqual(actual.get(name), data, name)
        self.assertEqual(f["uncompressed_size"], sum(len(v) for v in expected.values()))
        self.assert_no_temp_files()

    def test_unsupported_compression_ids_report_unsupported(self) -> None:
        base = h.build_squashfs(h.sf_node(files=[("a.txt", b"A" * 1000)]))
        for comp_id, comp_name in ((2, "lzma"), (3, "lzo"), (5, "lz4"), (6, "zstd")):
            with self.subTest(comp=comp_name):
                patched = bytearray(base)
                struct.pack_into("<H", patched, 20, comp_id)
                report, out = self._extract_map(bytes(patched), name="sf_%s.bin" % comp_name)
                f = report["findings"][0]
                self.assertEqual(f["status"], "unsupported", f)
                self.assertEqual(f["error_code"], "unsupported_compression")
                self.assertIn(comp_name, f["reason"])
                self.assertEqual(f["files_written"], 0)
                self.assertEqual(report["files"], [])
                self.assertFalse(any(p.is_file() for p in out.rglob("*")))
                self.assert_no_temp_files()

    def test_truncated_images_are_rejected_without_extraction(self) -> None:
        image = h.build_squashfs(
            h.sf_node(files=[("a.txt", b"payload " * 300), ("b.bin", b"B" * 100)])
        )
        for cut in (60, len(image) // 2, len(image) - 1):
            with self.subTest(cut=cut):
                report, out = self._extract_map(image[:cut], name="sf_cut_%d.bin" % cut)
                f = report["findings"][0]
                self.assertEqual(f["status"], "truncated", f["reason"])
                self.assertEqual(report["files"], [])
                self.assertEqual(report["summary"]["files_written"], 0)
                self.assertFalse(any(p.is_file() for p in out.rglob("*")))
                self.assert_no_temp_files()

    def test_corrupt_data_block_marks_finding_error_and_keeps_other_files(self) -> None:
        node = h.sf_node(
            files=[("broken.bin", b"A" * 9000), ("good.txt", b"good content")]
        )
        image = bytearray(h.build_squashfs(node, compression="gzip"))
        image[96 + 10] ^= 0xFF  # inside the first compressed data block of broken.bin
        report, out = self._extract_map(bytes(image), name="sf_bad_data.bin")
        f = report["findings"][0]
        self.assertEqual(f["status"], "error", f["reason"])
        self.assertEqual(f["error_code"], "entry_errors")
        self.assertEqual(f["files_written"], 1)
        actual = self._artifact_map(f, out)
        self.assertEqual(actual, {"good.txt": b"good content"})
        self.assertTrue(any("broken.bin failed" in w for w in f["warnings"]))
        self.assertFalse((out / f["output_dir"] / "broken.bin").exists())
        self.assert_no_temp_files()

    def test_corrupt_inode_metadata_reports_error_without_crash(self) -> None:
        image = bytearray(h.build_squashfs(h.sf_node(files=[("a.txt", b"A" * 1000)])))
        inode_table_start = struct.unpack_from("<Q", image, 64)[0]
        image[inode_table_start + 8] ^= 0xFF  # compressed inode metadata payload
        report, out = self._extract_map(bytes(image), name="sf_bad_meta.bin")
        f = report["findings"][0]
        self.assertEqual(f["status"], "error", f["reason"])
        self.assertEqual(report["files"], [])
        self.assertFalse(any(p.is_file() for p in out.rglob("*")))
        self.assertFalse(any(p.is_dir() for p in out.iterdir()))
        self.assert_no_temp_files()

    def test_unsafe_names_and_empty_filesystem(self) -> None:
        node = h.sf_node(
            files=[("..", b"dotdot"), ("CON", b"reserved"), ("bad\x01name", b"ctrl")],
            dirs=[("CON", h.sf_node(files=[("inner.txt", b"inner")]))],
        )
        image = h.build_squashfs(node)
        report, out = self._extract_map(image, name="sf_names.bin")
        f = report["findings"][0]
        self.assertEqual(f["status"], "extracted", f["reason"])
        actual = self._artifact_map(f, out)
        self.assertEqual(
            actual,
            {"_": b"dotdot", "_CON": b"reserved", "bad_name": b"ctrl", "_CON_2/inner.txt": b"inner"},
        )
        warnings = "\n".join(f["warnings"])
        self.assertIn("unsafe name sanitized", warnings)
        for entry in report["files"]:
            self.assertNotIn("..", Path(entry["output_path"]).parts)

        empty_image = h.build_squashfs(h.sf_node())
        report2, out2 = self._extract_map(empty_image, name="sf_empty.bin")
        f2 = report2["findings"][0]
        self.assertEqual(f2["status"], "extracted", f2["reason"])
        self.assertEqual(f2["files_written"], 0)
        self.assertIsNone(f2["output_dir"])
        self.assertFalse(any(p.is_dir() for p in out2.iterdir()))

    def test_data_limit_on_squashfs_stops_extraction(self) -> None:
        node = h.sf_node(files=[("ok.txt", b"small"), ("huge.bin", b"H" * (2 * 1024 * 1024))])
        image = h.build_squashfs(node)
        limits = Limits(max_file_bytes=256 * 1024, max_total_bytes=8 * 1024 * 1024, max_files=100)
        report, out = self._extract_map(image, limits=limits, name="sf_limit.bin")
        f = report["findings"][0]
        self.assertEqual(f["status"], "error")
        self.assertEqual(f["error_code"], "limit_exceeded")
        self.assertEqual(f["files_written"], 1)
        self.assertEqual([Path(e["output_path"]).name for e in report["files"]], ["ok.txt"])
        self.assertIsNotNone(report["summary"]["limit_reached"])
        self.assertFalse((out / f["output_dir"] / "huge.bin").exists())
        self.assert_no_temp_files()


if __name__ == "__main__":
    unittest.main()
