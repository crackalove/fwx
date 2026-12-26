"""CramFS reader tests using synthetic spec-built images."""

from __future__ import annotations

import hashlib
import struct
import unittest
from pathlib import Path
from typing import Any, Dict

from tests import helpers as h
from tests.common import TempDirTestCase


class CramFSTests(TempDirTestCase):
    def _artifact_map(self, finding: Dict[str, Any], out: Path) -> Dict[str, bytes]:
        result: Dict[str, bytes] = {}
        for entry in finding["artifacts"]:
            payload = self.assert_inside(out, entry["output_path"]).read_bytes()
            self.assertEqual(hashlib.sha256(payload).hexdigest(), entry["sha256"])
            self.assertEqual(len(payload), entry["size"])
            prefix = finding["output_dir"] + "/"
            self.assertTrue(entry["output_path"].startswith(prefix))
            result[entry["output_path"][len(prefix) :]] = payload
        return result

    def test_cramfs_tree_blocks_and_direct_pointers(self) -> None:
        text = b"hello cramfs " * 540  # 7020 bytes: compressed pages
        raw_big = h.pseudo_random(9000, seed=b"cram-raw")  # stored uncompressed pages
        exact = h.pseudo_random(4096, seed=b"cram-exact")
        small = h.pseudo_random(100, seed=b"cram-small")
        direct_u = b"direct uncompressed block"
        direct_c = b"direct compressed payload " * 100
        conf = b"y=2\n"
        node = h.cf_node(
            files=[
                {"name": "a.txt", "data": text},
                {"name": "empty", "data": b""},
                {"name": "small.bin", "data": small},
                {"name": "raw_big.bin", "data": raw_big},
                {"name": "exact.bin", "data": exact},
                {"name": "direct_u.bin", "data": direct_u, "direct": "uncompressed"},
                {"name": "direct_c.bin", "data": direct_c, "direct": "compressed"},
            ],
            dirs=[
                ("etc", h.cf_node(files=[{"name": "conf", "data": conf}])),
                ("emptydir", h.cf_node()),
            ],
            symlinks=[("link", "a.txt")],
            fifos=["fifo0"],
        )
        image, stats = h.build_cramfs(node)
        self.assertTrue(stats["ext"])
        report = self.extract(b"JUNK" * 5 + image + b"TAIL" * 3, name="cramfs.bin")
        out = self.root / ("out_%d" % self._counter)
        self.assertEqual(len(report["findings"]), 1)
        f = report["findings"][0]
        self.assertEqual(f["status"], "extracted", f["reason"])
        self.assertEqual(f["type"], "cramfs")
        self.assertEqual(f["offset"], 20)
        self.assertEqual(f["compressed_size"], len(image))
        expected = {
            "a.txt": text,
            "empty": b"",
            "small.bin": small,
            "raw_big.bin": raw_big,
            "exact.bin": exact,
            "direct_u.bin": direct_u,
            "direct_c.bin": direct_c,
            "etc/conf": conf,
        }
        actual = self._artifact_map(f, out)
        self.assertEqual(actual, expected)
        self.assertEqual(f["uncompressed_size"], sum(len(v) for v in expected.values()))
        self.assertEqual(f["files_written"], len(expected))
        self.assertEqual(f["skipped"], 2)
        warnings = "\n".join(f["warnings"])
        self.assertIn("symlink skipped: link", warnings)
        self.assertIn("special entry skipped: fifo0", warnings)
        self.assertTrue((out / f["output_dir"] / "emptydir").is_dir())
        self.assertFalse((out / f["output_dir"] / "link").exists())
        self.assertFalse((out / f["output_dir"] / "fifo0").exists())
        self.assert_no_temp_files()

    def test_cramfs_truncation_and_bad_headers(self) -> None:
        image = h.build_cramfs(h.cf_node(files=[("a.txt", b"payload " * 300)]))[0]
        for cut in (40, len(image) // 2, len(image) - 1):
            with self.subTest(cut=cut):
                report = self.extract(image[:cut], name="cram_cut_%d.bin" % cut)
                out = self.root / ("out_%d" % self._counter)
                f = report["findings"][0]
                self.assertEqual(f["status"], "truncated", f["reason"])
                self.assertEqual(report["files"], [])
                self.assertFalse(any(p.is_file() for p in out.rglob("*")))
                self.assert_no_temp_files()

        # Unknown feature flags -> suspect superblock, no extraction.
        bad_flags = bytearray(image)
        struct.pack_into("<I", bad_flags, 8, 0x00010001)
        report2 = self.extract(bytes(bad_flags), name="cram_bad_flags.bin")
        out2 = self.root / ("out_%d" % self._counter)
        f2 = report2["findings"][0]
        self.assertEqual(f2["status"], "suspect", f2["reason"])
        self.assertEqual(report2["files"], [])
        self.assertFalse(any(p.is_file() for p in out2.rglob("*")))

        # Root inode is not a directory -> suspect, no extraction.
        bad_root = bytearray(image)
        root_mode = struct.unpack_from("<I", bad_root, 64)[0]
        struct.pack_into("<I", bad_root, 64, (root_mode & 0xFFFF0000) | 0x8000)
        report3 = self.extract(bytes(bad_root), name="cram_bad_root.bin")
        f3 = report3["findings"][0]
        self.assertEqual(f3["status"], "suspect", f3["reason"])
        self.assertEqual(report3["files"], [])

    def test_cramfs_corrupt_data_block_keeps_other_files(self) -> None:
        broken = b"B" * 9000
        good = b"good cramfs file"
        image, _stats = h.build_cramfs(
            h.cf_node(files=[{"name": "broken.bin", "data": broken}, {"name": "good.txt", "data": good}])
        )
        raw = bytearray(image)
        # Layout for two root files: superblock(76) + directory listing
        # (2 * (12 + 8)) = 116, then broken.bin table (3 pointers = 12 bytes)
        # and compressed data at 128.
        self.assertEqual(len(raw[76:116]) > 0, True)
        raw[128 + 5] ^= 0xFF
        report = self.extract(bytes(raw), name="cram_bad_block.bin")
        out = self.root / ("out_%d" % self._counter)
        f = report["findings"][0]
        self.assertEqual(f["status"], "error", f["reason"])
        self.assertEqual(f["error_code"], "entry_errors")
        self.assertEqual(f["files_written"], 1)
        actual = self._artifact_map(f, out)
        self.assertEqual(actual, {"good.txt": good})
        self.assertTrue(any("broken.bin failed" in w for w in f["warnings"]))
        self.assertFalse((out / f["output_dir"] / "broken.bin").exists())
        self.assert_no_temp_files()

    def test_cramfs_unsafe_names(self) -> None:
        node = h.cf_node(
            files=[("CON", b"reserved"), ("bad<name>.txt", b"bad"), ("..", b"dotdot")],
            dirs=[("emptydir", h.cf_node())],
        )
        image, _ = h.build_cramfs(node)
        report = self.extract(image, name="cram_names.bin")
        out = self.root / ("out_%d" % self._counter)
        f = report["findings"][0]
        self.assertEqual(f["status"], "extracted", f["reason"])
        actual = self._artifact_map(f, out)
        self.assertEqual(actual, {"_CON": b"reserved", "bad_name_.txt": b"bad", "_": b"dotdot"})
        self.assertTrue(any("unsafe name sanitized" in w for w in f["warnings"]))
        self.assertTrue((out / f["output_dir"] / "emptydir").is_dir())
        for entry in report["files"]:
            self.assertNotIn("..", Path(entry["output_path"]).parts)

    def test_cramfs_empty_filesystem(self) -> None:
        image, stats = h.build_cramfs(h.cf_node())
        self.assertEqual(stats["files"], 0)
        report = self.extract(image, name="cram_empty.bin")
        out = self.root / ("out_%d" % self._counter)
        f = report["findings"][0]
        self.assertEqual(f["status"], "extracted", f["reason"])
        self.assertEqual(f["files_written"], 0)
        self.assertIsNone(f["output_dir"])
        self.assertTrue(any("empty filesystem" in w for w in f["warnings"]))
        self.assertFalse(any(p.is_dir() for p in out.iterdir()))


if __name__ == "__main__":
    unittest.main()
