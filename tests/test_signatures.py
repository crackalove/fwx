"""Signature validation, false-positive and unsupported-format tests."""

from __future__ import annotations

import hashlib
import io
import os
import struct
import tempfile
import unittest
import zlib
from pathlib import Path

from fwx.extract import extract_file, list_findings
from fwx.fileview import FileView
from fwx.models import Limits
from fwx.scanner import scan_view
from tests import helpers as h


def make_7z() -> bytes:
    next_header = b"next-hdr"
    next_crc = zlib.crc32(next_header) & 0xFFFFFFFF
    header_tail = struct.pack("<QQI", 0, len(next_header), next_crc)
    start_crc = zlib.crc32(header_tail) & 0xFFFFFFFF
    return b"7z\xbc\xaf\x27\x1c" + bytes((0, 4)) + struct.pack("<I", start_crc) + header_tail + next_header


def make_rar4() -> bytes:
    body = struct.pack("<BHH", 0x73, 0, 13) + b"\x00" * 6
    crc = zlib.crc32(body) & 0xFFFF
    return b"Rar!\x1a\x07\x00" + struct.pack("<H", crc) + body


def make_png() -> bytes:
    return h.make_png()


def make_jpeg() -> bytes:
    # marker(2) + SOI/marker(2) + length(2) + payload(length-2) + next marker
    return b"\xff\xd8\xff\xe0" + struct.pack(">H", 16) + b"\x00" * 14 + b"\xff\xdb"


def make_pdf() -> bytes:
    return b"%PDF-1.7\n1 0 obj\n<< /Type /Catalog >>\nendobj\n%%EOF\n"


def make_sqlite() -> bytes:
    header = bytearray(4096)
    header[0:16] = b"SQLite format 3\x00"
    struct.pack_into(">H", header, 16, 4096)
    header[18] = 1
    header[19] = 1
    header[21:24] = bytes((64, 32, 32))
    struct.pack_into(">I", header, 28, 1)
    struct.pack_into(">I", header, 44, 1)
    struct.pack_into(">I", header, 56, 1)
    return bytes(header)


def make_android() -> bytes:
    header = bytearray(64)
    header[:8] = b"ANDROID!"
    struct.pack_into("<I", header, 8, 4096)  # kernel_size
    struct.pack_into("<I", header, 36, 2048)  # page_size
    return bytes(header)


def make_iso9660() -> bytes:
    pvd = bytearray(2048)
    pvd[0] = 1
    pvd[1:6] = b"CD001"
    pvd[6] = 1
    pvd[40:48] = b"FWX_TEST"
    struct.pack_into("<I", pvd, 80, 10)
    struct.pack_into(">I", pvd, 84, 10)
    struct.pack_into("<I", pvd, 128, 2048)
    struct.pack_into(">I", pvd, 132, 2048)
    return b"\x00" * 0x8000 + bytes(pvd)


def make_zstd() -> bytes:
    return b"\x28\xb5\x2f\xfd" + b"\x00" + bytes((10 << 3,)) + b"\x21\x00\x00" + b"abcd"


def make_lz4() -> bytes:
    return b"\x04\x22\x4d\x18" + b"\x60\x40\x00"


UNSUPPORTED_BUILDERS = [
    ("zstd", make_zstd),
    ("lz4", make_lz4),
    ("7z", make_7z),
    ("rar", make_rar4),
    ("ubi", h.make_ubi_ec_header),
    ("ubifs", h.make_ubifs_header),
    ("jffs2", h.make_jffs2_node),
    ("android-boot", make_android),
    ("uimage", h.make_uimage),
    ("dtb", h.make_dtb),
    ("trx", lambda: h.make_trx(b"payload")),
    ("iso9660", make_iso9660),
    ("png", make_png),
    ("jpeg", make_jpeg),
    ("pdf", make_pdf),
    ("sqlite", make_sqlite),
]


class SignatureTestCase(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory(prefix="fwx-test-sig-")
        self.root = Path(self._tmp.name)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def _find(self, data: bytes, name: str = "input.bin"):
        path = self.root / name
        path.write_bytes(data)
        findings, outcome, size, digest = list_findings(str(path))
        return findings, outcome

    def test_extractable_formats_detected_with_fields(self) -> None:
        gz = h.make_gzip(b"hello", name="hello.txt", comment="note", extra=b"ab", hcrc=True)
        findings, _ = self._find(gz, "gzip.bin")
        self.assertEqual(len(findings), 1)
        self.assertEqual(findings[0].type, "gzip")
        self.assertEqual(findings[0].status, "detected")
        self.assertEqual(findings[0].info["name"], "hello.txt")
        self.assertEqual(findings[0].info["comment"], "note")

        samples = [
            ("xz.bin", h.make_xz(b"hello xz"), "xz"),
            ("bz2.bin", h.make_bzip2(b"hello bz2"), "bzip2"),
            ("bz2empty.bin", h.make_bzip2(b""), "bzip2"),
            ("zip.bin", h.make_zip({"a": b"1"}), "zip"),
            ("tar.bin", h.make_tar({"a": b"1"}), "tar"),
            (
                "sf.bin",
                h.build_squashfs(h.sf_node(files=[{"name": "a", "data": b"data"}])),
                "squashfs",
            ),
            ("cf.bin", h.build_cramfs(h.cf_node(files=[("a", b"data")]))[0], "cramfs"),
        ]
        for filename, data, expected in samples:
            with self.subTest(filename=filename):
                found, _ = self._find(b"JUNK" * 7 + data + b"END", filename)
                self.assertEqual([f.type for f in found], [expected])
                self.assertEqual(found[0].status, "detected")

    def test_unsupported_formats_detected(self) -> None:
        for expected, builder in UNSUPPORTED_BUILDERS:
            with self.subTest(expected=expected):
                data = b"\x00" * 13 + builder() + b"\x00" * 13
                found, _ = self._find(data, expected + ".bin")
                types = [f.type for f in found]
                self.assertIn(expected, types, found)
                target = next(f for f in found if f.type == expected)
                self.assertEqual(target.status, "unsupported")

    def test_gzip_nonstandard_xfl_and_os_values_are_accepted(self) -> None:
        # XFL and OS are informational; non-standard values must not hide a
        # structurally valid, decompressible gzip stream.
        for index, (xfl, os_id) in enumerate(((1, 255), (0, 30), (5, 3))):
            with self.subTest(xfl=xfl, os=os_id):
                payload = b"nonstandard gzip header payload %d" % index
                raw = bytearray(h.make_gzip(payload))
                raw[8] = xfl
                raw[9] = os_id
                found, _ = self._find(bytes(raw), "gzip_%d.bin" % index)
                self.assertEqual([f.type for f in found], ["gzip"])
                self.assertEqual(found[0].status, "detected")
                report = extract_file(
                    str(self.root / ("gzip_%d.bin" % index)),
                    str(self.root / ("out_gzip_%d" % index)),
                    Limits(),
                )
                f = report["findings"][0]
                self.assertEqual(f["status"], "extracted", f["reason"])
                self.assertEqual(
                    (
                        self.root
                        / ("out_gzip_%d" % index)
                        / report["files"][0]["output_path"]
                    ).read_bytes(),
                    payload,
                )

    def test_squashfs_validator_endianness_compression_and_corruption(self) -> None:
        node = h.sf_node(files=[{"name": "a.txt", "data": b"A" * 500}])
        for endian, magic in (("<", b"hsqs"), (">", b"sqsh")):
            for comp, comp_id in (("gzip", 1), ("xz", 4)):
                image = h.build_squashfs(node, endian=endian, compression=comp)
                self.assertEqual(image[:4], magic)
                found, _ = self._find(image, "sf.bin")
                self.assertEqual(len(found), 1, found)
                self.assertEqual(found[0].status, "detected")
                self.assertEqual(found[0].info["compression_id"], comp_id)
                if comp_id in (1, 4):
                    self.assertEqual(found[0].status, "detected")
                else:
                    self.assertEqual(found[0].status, "unsupported")
                self.assertEqual(found[0].info["endian"], "little" if endian == "<" else "big")
                self.assertEqual(found[0].compressed_size, len(image))

        # Major != 4 is not SquashFS v4.
        bad = bytearray(h.build_squashfs(node, endian=">"))
        struct.pack_into(">H", bad, 28, 3)
        self.assertEqual(self._find(bytes(bad), "bad_major.bin")[0], [])
        # block_size must equal 1 << block_log.
        bad2 = bytearray(h.build_squashfs(node))
        struct.pack_into("<I", bad2, 12, 8192)
        self.assertEqual(self._find(bytes(bad2), "bad_block.bin")[0], [])
        # Unsupported compression ids are still detected as SquashFS.
        for comp_id in (2, 3, 5, 6):
            patched = bytearray(h.build_squashfs(node))
            struct.pack_into("<H", patched, 20, comp_id)
            found, _ = self._find(bytes(patched), "comp_%d.bin" % comp_id)
            self.assertEqual(len(found), 1)
            if comp_id in (1, 4):
                self.assertEqual(found[0].status, "detected")
            else:
                self.assertEqual(found[0].status, "unsupported")
            self.assertEqual(found[0].info["compression_id"], comp_id)

    def test_truncated_headers_are_not_ok(self) -> None:
        samples = {
            "gzip": h.make_gzip(b"payload" * 20)[:8],
            "xz": h.make_xz(b"payload" * 20)[:10],
            "bzip2": h.make_bzip2(b"payload" * 20)[:8],
            "zip": h.make_zip({"a.txt": b"payload"})[:20],
            "tar": b"\x00" * 257 + b"ustar\x0000" + b"\x00" * 20,
            "squashfs": h.build_squashfs(h.sf_node(files=[("a", b"x")]))[:40],
            "cramfs": h.build_cramfs(h.cf_node(files=[("a", b"x")]))[0][:32],
        }
        for kind, raw in samples.items():
            with self.subTest(kind=kind):
                found_raw = self._raw_candidates(raw)
                self.assertTrue(found_raw, kind)
                self.assertTrue(all(c.status != "ok" for c in found_raw), found_raw)
                out = self.root / ("out_" + kind)
                path = self.root / (kind + "_trunc.bin")
                path.write_bytes(raw)
                report = extract_file(str(path), str(out), Limits())
                self.assertEqual(report["summary"]["files_written"], 0, report["summary"])
                self.assertFalse(any(p.is_file() for p in out.rglob("*")))

    def _raw_candidates(self, data: bytes):
        path = self.root / "rawprobe.bin"
        path.write_bytes(data)
        with FileView(str(path)) as view:
            return scan_view(view).candidates

    def test_invalid_fields_rejected_as_noise(self) -> None:
        cases = [
            # gzip: reserved flags, reserved deflate block type
            b"\x1f\x8b\x08\x20" + b"\x00" * 20,
            b"\x1f\x8b\x08\x00" + b"\x00" * 4 + b"\x00\x03" + b"\x07" + b"\x00" * 20,
            # xz: bad flags and bad header CRC
            b"\xfd7zXZ\x00\x01\x00\x00\x00\x00\x00" + b"\x00" * 20,
            b"\xfd7zXZ\x00\x00\x00\x00\x00\x00\x00" + b"\x00" * 20,
            # bzip2: bad level and bad marker
            b"BZh0" + b"1AY&SY" + b"\x00" * 20,
            b"BZh9" + b"nope!!" + b"\x00" * 20,
            # zip: invalid version needed
            b"PK\x03\x04" + struct.pack("<HHHHHIIIHH", 99, 0, 8, 0, 0, 0, 0, 0, 4, 0) + b"name",
            # tar: ustar magic with wrong checksum
            b"\x00" * 257 + b"ustar\x0000" + b"\x00" * 300,
            # 7z: bad start CRC
            b"7z\xbc\xaf\x27\x1c\x00\x04" + b"\x00" * 30,
            # uImage: bad header CRC
            b"\x27\x05\x19\x56" + b"\x00" * 60,
        ]
        for index, data in enumerate(cases):
            with self.subTest(index=index):
                self.assertEqual(self._raw_candidates(data), [])

    def test_truncated_stream_headers_flagged_not_ok(self) -> None:
        # Header-only/partial magic situations that still yield a non-ok hit.
        gz = self._raw_candidates(b"\x1f\x8b\x08\x00\x00\x00")
        self.assertEqual(len(gz), 1)
        self.assertEqual(gz[0].status, "truncated")
        self.assertEqual(self._raw_candidates(b"\xfd7zXZ\x00\x00")[0].status, "truncated")
        self.assertEqual(self._raw_candidates(b"BZh9")[0].status, "truncated")

    def test_random_data_has_zero_candidates(self) -> None:
        data = h.pseudo_random(4 * 1024 * 1024, seed=b"sig-random")
        self.assertEqual(self._raw_candidates(data), [])
        path = self.root / "random.bin"
        path.write_bytes(data)
        report = extract_file(str(path), str(self.root / "out_random"), Limits())
        self.assertEqual(report["findings"], [])
        self.assertEqual(report["files"], [])
        self.assertEqual(report["summary"]["files_written"], 0)

    def test_plain_text_without_magic_is_silent(self) -> None:
        text = (b"The quick brown fox jumps over the lazy dog. Firmware dump notes.\n" * 2000)
        self.assertEqual(self._raw_candidates(text), [])
        path = self.root / "plain.txt"
        path.write_bytes(text)
        report = extract_file(str(path), str(self.root / "out_text"), Limits())
        self.assertEqual(report["findings"], [])

    def test_text_with_magic_strings_extracts_nothing(self) -> None:
        lines = [
            b"PK\x03\x04 not really a zip local header",
            b"hsqs sqsh are SquashFS magics in prose",
            b"BZh9 but no bzip2 marker follows here",
            b"\x1f\x8b\x08 not a gzip header",
            b"ustar is the tar magic at offset 257, this line is not a header",
            b"7z\xbc\xaf\x27\x1c fake 7z bytes",
            b"UBI# ANDROID! HDR0 CD001 SDT",
            b"%PDF-1.7 is only mentioned in documentation text, no object follows",
            b"Rar!\x1a\x07 not a rar archive",
        ]
        text = b"\n".join(lines * 50) + b"\n" + b"Z" * 1024  # pad so near-EOF magic noise is not truncated headers
        path = self.root / "magic_text.bin"
        path.write_bytes(text)
        report = extract_file(str(path), str(self.root / "out_magic_text"), Limits())
        self.assertEqual(report["summary"]["files_written"], 0)
        self.assertEqual(report["files"], [])
        self.assertEqual(report["summary"]["by_status"].get("extracted", 0), 0)
        self.assertFalse(any(p.is_file() for p in (self.root / "out_magic_text").rglob("*")))

    def test_unsupported_candidates_reported_not_extracted(self) -> None:
        data = b""
        for _name, builder in UNSUPPORTED_BUILDERS:
            data += b"PAD!" + builder()
        path = self.root / "unsupported.bin"
        path.write_bytes(data)
        out = self.root / "out_unsupported"
        report = extract_file(str(path), str(out), Limits())
        types = {f["type"] for f in report["findings"]}
        for expected, _builder in UNSUPPORTED_BUILDERS:
            self.assertIn(expected, types)
        self.assertEqual(report["summary"]["files_written"], 0)
        self.assertFalse(any(p.is_file() for p in out.rglob("*")))
        for f in report["findings"]:
            self.assertEqual(f["status"], "unsupported", f)


if __name__ == "__main__":
    unittest.main()
