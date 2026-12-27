"""ZIP and TAR extraction, safety and corruption tests."""

from __future__ import annotations

import io
import os
import stat
import struct
import tarfile
import unittest
import warnings
import zipfile
from pathlib import Path

from fwx.models import Limits
from tests import helpers as h
from tests.common import TempDirTestCase


def make_custom_zip(entries, *, compression: int = zipfile.ZIP_DEFLATED) -> bytes:
    """entries: (name, data) or ("dir", name) or ("symlink", name, target) or ("special", name, mode)."""

    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=compression) as zf:
        for entry in entries:
            kind = entry[0]
            if kind == "dir":
                zi = zipfile.ZipInfo(entry[1], date_time=(2020, 1, 1, 0, 0, 0))
                zi.external_attr = (stat.S_IFDIR | 0o755) << 16
                zi.compress_type = zipfile.ZIP_STORED
                zf.writestr(zi, b"")
            elif kind == "symlink":
                zi = zipfile.ZipInfo(entry[1], date_time=(2020, 1, 1, 0, 0, 0))
                zi.create_system = 3
                zi.external_attr = (stat.S_IFLNK | 0o777) << 16
                zi.compress_type = zipfile.ZIP_STORED
                zf.writestr(zi, entry[2].encode())
            elif kind == "special":
                zi = zipfile.ZipInfo(entry[1], date_time=(2020, 1, 1, 0, 0, 0))
                zi.create_system = 3
                zi.external_attr = (entry[2] | 0o600) << 16
                zi.compress_type = zipfile.ZIP_STORED
                zf.writestr(zi, b"")
            else:
                zi = zipfile.ZipInfo(entry[1], date_time=(2020, 1, 1, 0, 0, 0))
                zi.create_system = 3
                zi.external_attr = (stat.S_IFREG | 0o644) << 16
                zi.compress_type = compression
                zf.writestr(zi, entry[2])
    return buf.getvalue()


def patch_zip_method(data: bytes, target_name: str, new_method: int) -> bytes:
    raw = bytearray(data)
    name_b = target_name.encode("utf-8")
    # Local headers.
    pos = 0
    while True:
        pos = raw.find(b"PK\x03\x04", pos)
        if pos < 0:
            break
        fname_len, extra_len = struct.unpack_from("<HH", raw, pos + 26)
        if bytes(raw[pos + 30 : pos + 30 + fname_len]) == name_b:
            struct.pack_into("<H", raw, pos + 8, new_method)
        csize = struct.unpack_from("<I", raw, pos + 18)[0]
        pos += 30 + fname_len + extra_len + csize
    # Central directory.
    eocd = raw.rfind(b"PK\x05\x06")
    cd_offset = struct.unpack_from("<I", raw, eocd + 16)[0]
    pos = cd_offset
    while pos < eocd and raw[pos : pos + 4] == b"PK\x01\x02":
        fname_len, extra_len, comment_len = struct.unpack_from("<HHH", raw, pos + 28)
        if bytes(raw[pos + 46 : pos + 46 + fname_len]) == name_b:
            struct.pack_into("<H", raw, pos + 10, new_method)
        pos += 46 + fname_len + extra_len + comment_len
    return bytes(raw)


def zip_entry_data_offset(data: bytes, target_name: str) -> int:
    """Return the file offset of the compressed payload of a ZIP entry."""

    name_b = target_name.encode("utf-8")
    pos = 0
    while True:
        pos = data.find(b"PK\x03\x04", pos)
        if pos < 0:
            raise ValueError("ZIP entry not found: %s" % target_name)
        fname_len, extra_len = struct.unpack_from("<HH", data, pos + 26)
        if data[pos + 30 : pos + 30 + fname_len] == name_b:
            return pos + 30 + fname_len + extra_len
        csize = struct.unpack_from("<I", data, pos + 18)[0]
        pos += 30 + fname_len + extra_len + csize


def patch_zip_encrypted(data: bytes, target_name: str) -> bytes:
    raw = bytearray(data)
    name_b = target_name.encode("utf-8")
    pos = 0
    while True:
        pos = raw.find(b"PK\x03\x04", pos)
        if pos < 0:
            break
        fname_len, extra_len = struct.unpack_from("<HH", raw, pos + 26)
        if bytes(raw[pos + 30 : pos + 30 + fname_len]) == name_b:
            flags = struct.unpack_from("<H", raw, pos + 6)[0]
            struct.pack_into("<H", raw, pos + 6, flags | 1)
        csize = struct.unpack_from("<I", raw, pos + 18)[0]
        pos += 30 + fname_len + extra_len + csize
    eocd = raw.rfind(b"PK\x05\x06")
    cd_offset = struct.unpack_from("<I", raw, eocd + 16)[0]
    pos = cd_offset
    while pos < eocd and raw[pos : pos + 4] == b"PK\x01\x02":
        fname_len, extra_len, comment_len = struct.unpack_from("<HHH", raw, pos + 28)
        if bytes(raw[pos + 46 : pos + 46 + fname_len]) == name_b:
            flags = struct.unpack_from("<H", raw, pos + 8)[0]
            struct.pack_into("<H", raw, pos + 8, flags | 1)
        pos += 46 + fname_len + extra_len + comment_len
    return bytes(raw)


def make_custom_tar(entries, fmt: int = tarfile.USTAR_FORMAT) -> bytes:
    """entries: tuple(kind, name, ...). kinds: file, symlink, hardlink, fifo, chr, dir."""

    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w", format=fmt) as tf:
        for entry in entries:
            kind, name = entry[0], entry[1]
            info = tarfile.TarInfo(name)
            info.mtime = 0
            info.uid = 0
            info.gid = 0
            info.uname = ""
            info.gname = ""
            payload = None
            if kind == "file":
                payload = entry[2]
                info.type = tarfile.REGTYPE
                info.mode = 0o644
                info.size = len(payload)
            elif kind == "symlink":
                info.type = tarfile.SYMTYPE
                info.linkname = entry[2]
                info.mode = 0o777
            elif kind == "hardlink":
                info.type = tarfile.LNKTYPE
                info.linkname = entry[2]
                info.mode = 0o644
            elif kind == "fifo":
                info.type = tarfile.FIFOTYPE
                info.mode = 0o644
            elif kind == "chr":
                info.type = tarfile.CHRTYPE
                info.devmajor = 1
                info.devminor = 3
                info.mode = 0o600
            elif kind == "dir":
                info.type = tarfile.DIRTYPE
                info.mode = 0o755
            else:
                raise ValueError(kind)
            tf.addfile(info, io.BytesIO(payload) if payload is not None else None)
    return buf.getvalue()


class ZipExtractionTests(TempDirTestCase):
    def test_zip_methods_dirs_and_empty_files(self) -> None:
        payload = b"zip payload data " * 100
        for method in (
            zipfile.ZIP_STORED,
            zipfile.ZIP_DEFLATED,
            zipfile.ZIP_BZIP2,
            zipfile.ZIP_LZMA,
        ):
            with self.subTest(method=method):
                data = h.make_zip(
                    {"dir/file.bin": payload, "empty.txt": b""},
                    compression=method,
                    dirs=["emptydir/"],
                )
                report = self.extract(b"PRE" + data + b"POST", name="z%d.bin" % method)
                out = self.root / ("out_%d" % self._counter)
                finding = report["findings"][0]
                self.assertEqual(finding["status"], "extracted", finding["reason"])
                self.assertEqual(finding["offset"], 3)
                self.assertEqual(finding["compressed_size"], len(data))
                self.assertEqual(finding["uncompressed_size"], len(payload))
                self.assertEqual(len(report["files"]), 2)
                self.assertEqual((out / report["files"][0]["output_path"]).read_bytes(), payload)
                self.assertEqual((out / report["files"][1]["output_path"]).read_bytes(), b"")
                self.assertTrue((out / finding["output_dir"] / "emptydir").is_dir())
                self.assertEqual(report["summary"]["by_status"]["extracted"], 1)
                self.assert_no_temp_files()

    def test_zip_comment_and_trailing_garbage(self) -> None:
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            zf.writestr("a.txt", b"with comment")
            zf.comment = b"archive comment here"
        data = buf.getvalue()
        report = self.extract(b"JUNK" + data + b"TRAILING" * 10)
        out = self.root / ("out_%d" % self._counter)
        f = report["findings"][0]
        self.assertEqual(f["status"], "extracted")
        self.assertEqual(f["compressed_size"], len(data))
        self.assertEqual(self.artifact_bytes(report, out), b"with comment")

    def test_zip_slip_and_windows_names(self) -> None:
        entries = [
            ("file", "../../evil.txt", b"A"),
            ("file", "/abs.txt", b"B"),
            ("file", "C:\\evil.txt", b"C"),
            ("file", "C:drive.txt", b"D"),
            ("file", "a/../../b.txt", b"E"),
            ("file", "..\\..\\win.txt", b"F"),
            ("file", "CON", b"G"),
            ("file", "con.txt", b"H"),
            ("file", "NUL.txt", b"I"),
            ("file", "LPT1", b"J"),
            ("file", "COM9.bin", b"K"),
            ("file", "trail. ", b"L"),
            ("file", "trail...", b"M"),
            ("file", "bad<name>:?.txt", b"N"),
            ("file", "sub/ok.txt", b"O"),
            ("file", "ctrl\x01name.txt", b"P"),
            ("file", "...", b"Q"),
        ]
        data = make_custom_zip(entries)
        report = self.extract(data)
        out = self.root / ("out_%d" % self._counter)
        finding = report["findings"][0]
        self.assertEqual(finding["status"], "extracted", finding["reason"])
        self.assertEqual(finding["files_written"], len(entries))
        base = out / finding["output_dir"]
        expected = {
            "evil.txt": b"A",
            "abs.txt": b"B",
            "evil_2.txt": b"C",
            "drive.txt": b"D",
            "a/b.txt": b"E",
            "win.txt": b"F",
            "_CON": b"G",
            "_con.txt": b"H",
            "_NUL.txt": b"I",
            "_LPT1": b"J",
            "_COM9.bin": b"K",
            "trail": b"L",
            "trail_2": b"M",
            "bad_name___.txt": b"N",
            "sub/ok.txt": b"O",
            "ctrl_name.txt": b"P",
            "_": b"Q",
        }
        actual = {}
        for entry in report["files"]:
            rel = entry["output_path"]
            self.assertTrue(rel.startswith(finding["output_dir"] + "/"))
            inside = self.assert_inside(out, rel)
            actual[rel[len(finding["output_dir"]) + 1 :]] = inside.read_bytes()
        self.assertEqual(actual, expected)
        # Nothing escaped the output directory or the finding directory.
        for parent in (self.root, out, self.root.parent):
            self.assertFalse((parent / "evil.txt").exists())
            self.assertFalse((parent / "abs.txt").exists())
            self.assertFalse((parent / "win.txt").exists())
        self.assertFalse((out / "evil.txt").exists())
        self.assertFalse((out / "abs.txt").exists())
        warnings = finding["warnings"]
        self.assertGreaterEqual(sum("unsafe entry path sanitized" in w for w in warnings), 8)
        self.assert_no_temp_files()

    def test_zip_collisions_and_file_directory_conflicts(self) -> None:
        entries = [
            ("file", "same.txt", b"first"),
            ("file", "same.txt", b"second"),
            ("file", "Case.txt", b"upper"),
            ("file", "case.txt", b"lower"),
            ("file", "a", b"file-a"),
            ("file", "a/b.txt", b"in-a"),
            ("dir", "a/"),
        ]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)  # deliberate duplicate names
            archive = make_custom_zip(entries, compression=zipfile.ZIP_STORED)
        report = self.extract(archive)
        out = self.root / ("out_%d" % self._counter)
        finding = report["findings"][0]
        self.assertEqual(finding["status"], "extracted", finding["reason"])
        base = out / finding["output_dir"]
        self.assertEqual((base / "same.txt").read_bytes(), b"first")
        self.assertEqual((base / "same_2.txt").read_bytes(), b"second")
        self.assertEqual((base / "Case.txt").read_bytes(), b"upper")
        self.assertEqual((base / "case_2.txt").read_bytes(), b"lower")
        self.assertEqual((base / "a").read_bytes(), b"file-a")
        self.assertEqual((base / "a_2" / "b.txt").read_bytes(), b"in-a")
        self.assertTrue((base / "a_2").is_dir())
        self.assertEqual(len(report["files"]), 6)

    def test_zip_skips_symlinks_and_special_entries(self) -> None:
        entries = [
            ("file", "real.txt", b"real"),
            ("symlink", "link", "../../outside"),
            ("special", "fifo", stat.S_IFIFO),
            ("special", "blockdev", stat.S_IFBLK),
        ]
        report = self.extract(make_custom_zip(entries))
        out = self.root / ("out_%d" % self._counter)
        finding = report["findings"][0]
        self.assertEqual(finding["status"], "extracted", finding["reason"])
        self.assertEqual(finding["files_written"], 1)
        self.assertEqual(finding["skipped"], 3)
        base = out / finding["output_dir"]
        self.assertEqual(sorted(p.name for p in base.rglob("*") if p.is_file()), ["real.txt"])
        for skipped in ("link", "fifo", "blockdev"):
            self.assertFalse(os.path.lexists(str(base / skipped)))
            self.assertFalse(os.path.lexists(str(out / skipped)))
        self.assertEqual(sum("symlink skipped" in w for w in finding["warnings"]), 1)
        self.assertEqual(sum("special ZIP entry skipped" in w for w in finding["warnings"]), 2)

    def test_zip_unsupported_method_and_encryption(self) -> None:
        deflated = patch_zip_method(
            h.make_zip({"bad.bin": b"unsupported method payload" * 20}, compression=zipfile.ZIP_DEFLATED),
            "bad.bin",
            9,  # Deflate64: recognised by the validator, not supported by zipfile
        )
        report = self.extract(deflated)
        finding = report["findings"][0]
        self.assertEqual(finding["status"], "unsupported")
        self.assertEqual(finding["error_code"], "unsupported_entries")
        self.assertEqual(finding["files_written"], 0)
        self.assertEqual(report["files"], [])
        self.assertTrue(any("unsupported ZIP compression method 9" in w for w in finding["warnings"]))
        self.assertTrue(all(p.name != "0001_zip_00000000" for p in (self.root / ("out_%d" % self._counter)).iterdir()))

        # Mixed archive: supported entry extracted, unsupported entry skipped,
        # status honestly says unsupported.
        mixed = h.make_zip({"ok.txt": b"OK", "bad.bin": b"bad payload" * 100})
        mixed = patch_zip_method(mixed, "bad.bin", 9)
        report2 = self.extract(mixed)
        out2 = self.root / ("out_%d" % self._counter)
        f2 = report2["findings"][0]
        self.assertEqual(f2["status"], "unsupported")
        self.assertEqual(f2["files_written"], 1)
        self.assertEqual(f2["skipped"], 1)
        self.assertEqual([Path(e["output_path"]).name for e in report2["files"]], ["ok.txt"])
        self.assertEqual((out2 / report2["files"][0]["output_path"]).read_bytes(), b"OK")

        encrypted = patch_zip_encrypted(h.make_zip({"secret.txt": b"secret"}), "secret.txt")
        report3 = self.extract(encrypted)
        f3 = report3["findings"][0]
        self.assertEqual(f3["status"], "unsupported")
        self.assertEqual(f3["files_written"], 0)
        self.assertEqual(report3["files"], [])
        self.assertTrue(any("encrypted" in w for w in f3["warnings"]))

    def test_zip_codec_corruption_is_classified_and_does_not_poison_later_findings(self) -> None:
        cases = [
            # (label, method, payload multiplier, flip offsets inside compressed data)
            ("bzip2", zipfile.ZIP_BZIP2, 200, (1, 2, 3)),
            ("lzma", zipfile.ZIP_LZMA, 300, (4,)),
        ]
        for label, method, repeat, flips in cases:
            with self.subTest(codec=label):
                payload = b"compressible payload for codec corruption " * repeat
                archive = bytearray(h.make_zip({"bad.bin": payload}, compression=method))
                data_offset = zip_entry_data_offset(bytes(archive), "bad.bin")
                for flip in flips:
                    archive[data_offset + flip] ^= 0xFF
                following = b"valid gzip after corrupt ZIP"
                dump = bytes(archive) + b"---SEPARATOR---" + h.make_gzip(following)
                report = self.extract(dump, name="corrupt_%s_plus_gzip.bin" % label)
                out = self.root / ("out_%d" % self._counter)
                self.assertEqual([f["type"] for f in report["findings"]], ["zip", "gzip"])
                zip_f, gzip_f = report["findings"]
                self.assertEqual(zip_f["status"], "error", zip_f["reason"])
                self.assertEqual(zip_f["error_code"], "corrupt", zip_f["reason"])
                self.assertNotIn("internal", zip_f["reason"].lower())
                self.assertEqual(zip_f["files_written"], 0)
                self.assertEqual(gzip_f["status"], "extracted", gzip_f["reason"])
                self.assertEqual(gzip_f["error_code"], "")
                self.assertEqual(gzip_f["files_written"], 1)
                self.assertIsNone(report["summary"]["io_error"])
                self.assertEqual(report["summary"]["files_written"], 1)
                self.assertEqual((out / report["files"][0]["output_path"]).read_bytes(), following)
                self.assertFalse(any("_zip_" in e["output_path"] for e in report["files"]))
                self.assert_no_temp_files()

    def test_zip_truncated_and_bad_crc(self) -> None:
        payload = b"ZIP payload that is long enough to cut " * 200
        archive = h.make_zip({"data.bin": payload})
        for cut in (len(archive) // 2, 40):
            with self.subTest(cut=cut):
                report = self.extract(archive[:cut], name="cut_%d.bin" % cut)
                out = self.root / ("out_%d" % self._counter)
                self.assertEqual(len(report["findings"]), 1)
                finding = report["findings"][0]
                self.assertEqual(finding["status"], "truncated", finding["reason"])
                self.assertEqual(report["files"], [])
                self.assertFalse(any(p.is_file() for p in out.rglob("*")))
                self.assert_no_temp_files()

        # A truncated multi-entry archive must not produce one sibling finding
        # per local header; all interior local headers belong to the first ZIP.
        multi = h.make_zip(
            {"a.bin": b"A" * 4000, "b.bin": b"B" * 4000, "c.bin": b"C" * 4000}
        )
        for cut in (len(multi) // 2, int(len(multi) * 0.8)):
            with self.subTest(multi_cut=cut):
                report_m = self.extract(multi[:cut], name="multi_cut_%d.bin" % cut)
                self.assertGreater(multi[:cut].count(b"PK\x03\x04"), 1)
                self.assertEqual(len(report_m["findings"]), 1, report_m["findings"])
                fm = report_m["findings"][0]
                self.assertEqual(fm["type"], "zip")
                self.assertEqual(fm["offset"], 0)
                self.assertEqual(fm["status"], "truncated", fm["reason"])
                self.assertEqual(report_m["files"], [])
                self.assert_no_temp_files()

        stored = bytearray(h.make_zip({"data.bin": b"CRC-sensitive payload bytes"}, compression=zipfile.ZIP_STORED))
        name_len, extra_len = struct.unpack_from("<HH", stored, 26)
        data_offset = 30 + name_len + extra_len
        stored[data_offset + 3] ^= 0xFF
        report2 = self.extract(bytes(stored), name="bad_crc.bin")
        out2 = self.root / ("out_%d" % self._counter)
        f2 = report2["findings"][0]
        self.assertEqual(f2["status"], "error", f2["reason"])
        self.assertEqual(report2["files"], [])
        self.assertFalse(any(p.is_file() for p in out2.rglob("*")))
        self.assertFalse(any(p.is_dir() for p in out2.iterdir()))
        self.assert_no_temp_files()


class TarExtractionTests(TempDirTestCase):
    def test_tar_files_dirs_and_empty(self) -> None:
        payload = h.pseudo_random(9000, seed=b"tar-file")
        raw = h.make_tar({"a.txt": b"AAA", "dir/b.bin": payload, "empty": b""}, dirs=["emptydir/"])
        report = self.extract(b"pre" + raw + b"post")
        out = self.root / ("out_%d" % self._counter)
        finding = report["findings"][0]
        self.assertEqual(finding["status"], "extracted", finding["reason"])
        self.assertEqual(finding["offset"], 3)
        self.assertEqual(finding["compressed_size"], len(raw))
        self.assertEqual(finding["uncompressed_size"], 3 + len(payload))
        files = {Path(e["output_path"]).parent.name + "/" + Path(e["output_path"]).name: e for e in report["files"]}
        by_rel = {e["output_path"].split("/", 1)[1]: e for e in report["files"]}
        self.assertEqual((out / by_rel["a.txt"]["output_path"]).read_bytes(), b"AAA")
        self.assertEqual((out / by_rel["dir/b.bin"]["output_path"]).read_bytes(), payload)
        self.assertEqual((out / by_rel["empty"]["output_path"]).read_bytes(), b"")
        self.assertTrue((out / finding["output_dir"] / "emptydir").is_dir())
        self.assertEqual(len(report["files"]), 3)
        self.assert_no_temp_files()

    def test_tar_gnu_and_pax_long_names(self) -> None:
        long_name = "long/" + "d" * 60 + "/" + "f" * 80 + ".txt"
        payload = b"long name payload"
        for fmt, label in ((tarfile.GNU_FORMAT, "gnu"), (tarfile.PAX_FORMAT, "pax")):
            with self.subTest(fmt=label):
                raw = make_custom_tar([("file", long_name, payload)], fmt=fmt)
                report = self.extract(raw, name="long_%s.tar" % label)
                out = self.root / ("out_%d" % self._counter)
                finding = report["findings"][0]
                self.assertEqual(finding["status"], "extracted", finding["reason"])
                self.assertEqual(report["files"][0]["output_path"], finding["output_dir"] + "/" + long_name)
                self.assertEqual((out / report["files"][0]["output_path"]).read_bytes(), payload)

    def test_tar_skips_symlinks_hardlinks_and_devices(self) -> None:
        entries = [
            ("file", "real.txt", b"real"),
            ("symlink", "sym", "../../outside"),
            ("hardlink", "hard", "real.txt"),
            ("fifo", "pipe"),
            ("chr", "dev",),
            ("dir", "sub/"),
        ]
        report = self.extract(make_custom_tar(entries))
        out = self.root / ("out_%d" % self._counter)
        finding = report["findings"][0]
        self.assertEqual(finding["status"], "extracted", finding["reason"])
        self.assertEqual(finding["files_written"], 1)
        self.assertEqual(finding["skipped"], 4)
        base = out / finding["output_dir"]
        self.assertEqual((base / "real.txt").read_bytes(), b"real")
        self.assertTrue((base / "sub").is_dir())
        for skipped in ("sym", "hard", "pipe", "dev"):
            self.assertFalse(os.path.lexists(str(base / skipped)))
            self.assertFalse(os.path.lexists(str(out / skipped)))
        text = "\n".join(finding["warnings"])
        self.assertIn("symlink skipped", text)
        self.assertIn("hardlink skipped", text)
        self.assertIn("special tar entry skipped", text)
        self.assertFalse((self.root / "outside").exists())

    def test_tar_slip_and_windows_names(self) -> None:
        entries = [
            ("file", "../../evil.txt", b"A"),
            ("file", "/abs.txt", b"B"),
            ("file", "C:\\evil.txt", b"C"),
            ("file", "C:drive.txt", b"D"),
            ("file", "a/../../b.txt", b"E"),
            ("file", "..\\..\\win.txt", b"F"),
            ("file", "CON", b"G"),
            ("file", "con.txt", b"H"),
            ("file", "NUL.txt", b"I"),
            ("file", "LPT1", b"J"),
            ("file", "COM9.bin", b"K"),
            ("file", "trail...", b"M"),
            ("file", "bad<name>:?.txt", b"N"),
            ("file", "sub/ok.txt", b"O"),
            ("file", "ctrl\x01name.txt", b"P"),
        ]
        raw = make_custom_tar(entries)
        report = self.extract(raw)
        out = self.root / ("out_%d" % self._counter)
        finding = report["findings"][0]
        self.assertEqual(finding["status"], "extracted", finding["reason"])
        base = out / finding["output_dir"]
        self.assertEqual(finding["files_written"], len(entries))
        expected = {
            "evil.txt": b"A",
            "abs.txt": b"B",
            "evil_2.txt": b"C",
            "drive.txt": b"D",
            "a/b.txt": b"E",
            "win.txt": b"F",
            "_CON": b"G",
            "_con.txt": b"H",
            "_NUL.txt": b"I",
            "_LPT1": b"J",
            "_COM9.bin": b"K",
            "trail": b"M",
            "bad_name___.txt": b"N",
            "sub/ok.txt": b"O",
            "ctrl_name.txt": b"P",
        }
        actual = {}
        for entry in report["files"]:
            rel = entry["output_path"]
            inside = self.assert_inside(out, rel)
            actual[rel[len(finding["output_dir"]) + 1 :]] = inside.read_bytes()
        self.assertEqual(actual, expected)
        for parent in (self.root, out, self.root.parent):
            self.assertFalse((parent / "evil.txt").exists())
            self.assertFalse((parent / "abs.txt").exists())
            self.assertFalse((parent / "win.txt").exists())
        self.assertGreaterEqual(
            sum("unsafe entry path sanitized" in w for w in finding["warnings"]), 8
        )
        self.assert_no_temp_files()

    def test_tar_duplicate_collisions(self) -> None:
        raw = make_custom_tar(
            [
                ("file", "same.txt", b"first"),
                ("file", "same.txt", b"second"),
                ("file", "Case.txt", b"upper"),
                ("file", "case.txt", b"lower"),
                ("file", "a", b"file-a"),
                ("file", "a/b.txt", b"in-a"),
            ]
        )
        report = self.extract(raw)
        out = self.root / ("out_%d" % self._counter)
        finding = report["findings"][0]
        self.assertEqual(finding["status"], "extracted", finding["reason"])
        base = out / finding["output_dir"]
        self.assertEqual((base / "same.txt").read_bytes(), b"first")
        self.assertEqual((base / "same_2.txt").read_bytes(), b"second")
        self.assertEqual((base / "Case.txt").read_bytes(), b"upper")
        self.assertEqual((base / "case_2.txt").read_bytes(), b"lower")
        self.assertEqual((base / "a").read_bytes(), b"file-a")
        self.assertEqual((base / "a_2" / "b.txt").read_bytes(), b"in-a")

    def test_tar_truncated_inside_second_file_keeps_first(self) -> None:
        first = b"F" * 1000
        second = b"S" * 10000
        raw = h.make_tar({"first.bin": first, "second.bin": second})
        # Layout: header(512)+first data(1024) + header(512)+second data; cut inside second.
        cut = 512 + 1024 + 512 + 5000
        report = self.extract(raw[:cut], name="trunc_second.tar")
        out = self.root / ("out_%d" % self._counter)
        finding = report["findings"][0]
        self.assertEqual(finding["status"], "truncated", finding["reason"])
        self.assertEqual(finding["files_written"], 1)
        self.assertEqual([Path(e["output_path"]).name for e in report["files"]], ["first.bin"])
        self.assertEqual((out / report["files"][0]["output_path"]).read_bytes(), first)
        self.assertFalse((out / finding["output_dir"] / "second.bin").exists())
        self.assert_no_temp_files()

    def test_tar_truncated_inside_first_file_keeps_nothing(self) -> None:
        raw = h.make_tar({"first.bin": b"F" * 10000})
        report = self.extract(raw[:600], name="trunc_first.tar")
        out = self.root / ("out_%d" % self._counter)
        finding = report["findings"][0]
        self.assertEqual(finding["status"], "truncated", finding["reason"])
        self.assertEqual(report["files"], [])
        self.assertFalse(any(p.is_file() for p in out.rglob("*")))
        self.assertFalse(any(p.is_dir() for p in out.iterdir()))
        self.assert_no_temp_files()

    def test_tar_without_end_markers_reports_truncated_but_keeps_complete_member(self) -> None:
        raw = h.make_tar({"a.txt": b"hello world"})
        no_end = raw[:1024]  # header + one data block, no zero end blocks
        report = self.extract(no_end, name="no_end.tar")
        out = self.root / ("out_%d" % self._counter)
        finding = report["findings"][0]
        self.assertEqual(finding["status"], "truncated", finding["reason"])
        self.assertEqual(finding["files_written"], 1)
        self.assertEqual((out / report["files"][0]["output_path"]).read_bytes(), b"hello world")
        self.assert_no_temp_files()

    def test_tar_without_end_markers_followed_by_junk_and_gzip(self) -> None:
        raw = h.make_tar({"first.bin": b"F" * 1000, "second.bin": b"S" * 2000})
        members_end = 512 + 1024 + 512 + 2048  # headers + padded data, no zero blocks
        self.assertTrue(raw[members_end : members_end + 1024] == b"\x00" * 1024)
        following = b"gzip after a tar without end markers"
        dump = raw[:members_end] + b"XYZ" * 400 + h.make_gzip(following)
        report = self.extract(dump, name="tar_no_end_tail_gzip.bin")
        out = self.root / ("out_%d" % self._counter)
        self.assertEqual([f["type"] for f in report["findings"]], ["tar", "gzip"])
        tar_f, gzip_f = report["findings"]
        self.assertEqual(tar_f["status"], "truncated", tar_f["reason"])
        self.assertEqual(tar_f["error_code"], "truncated")
        self.assertEqual(tar_f["compressed_size"], members_end)
        self.assertEqual(tar_f["files_written"], 2)
        self.assertEqual(gzip_f["status"], "extracted", gzip_f["reason"])
        self.assertEqual(gzip_f["offset"], members_end + 1200)
        self.assertEqual(gzip_f["files_written"], 1)
        self.assertEqual(report["summary"]["files_written"], 3)
        tar_files = {
            e["output_path"].split("/", 1)[1]: (out / e["output_path"]).read_bytes()
            for e in report["files"]
            if e["finding"] == tar_f["id"]
        }
        self.assertEqual(tar_files, {"first.bin": b"F" * 1000, "second.bin": b"S" * 2000})
        gzip_entry = next(e for e in report["files"] if e["finding"] == gzip_f["id"])
        self.assertEqual((out / gzip_entry["output_path"]).read_bytes(), following)
        self.assert_no_temp_files()

    def test_tar_corrupt_header_mid_archive_is_error(self) -> None:
        raw = bytearray(h.make_tar({"first.bin": b"one" * 100, "second.bin": b"two" * 100}))
        # Second header starts at 512 + 512(padded first data) = 1024; flip name byte.
        raw[1024 + 5] ^= 0xFF
        report = self.extract(bytes(raw), name="corrupt_mid.tar")
        out = self.root / ("out_%d" % self._counter)
        finding = report["findings"][0]
        self.assertEqual(finding["status"], "error", finding["reason"])
        self.assertEqual(report["files"], [])
        self.assertFalse(any(p.is_file() for p in out.rglob("*")))
        self.assert_no_temp_files()

    def test_interior_zip_and_tar_headers_do_not_create_sibling_findings(self) -> None:
        zip_data = h.make_zip({"one.txt": b"1", "two.txt": b"2", "three.txt": b"3"})
        report = self.extract(zip_data, name="single.zip")
        self.assertEqual(len(report["findings"]), 1)
        self.assertEqual(report["findings"][0]["type"], "zip")
        self.assertEqual(report["findings"][0]["files_written"], 3)

        tar_data = h.make_tar({"one.txt": b"1", "two.txt": b"2", "three.txt": b"3"})
        report2 = self.extract(tar_data, name="single.tar")
        self.assertEqual(len(report2["findings"]), 1)
        self.assertEqual(report2["findings"][0]["type"], "tar")
        self.assertEqual(report2["findings"][0]["files_written"], 3)


if __name__ == "__main__":
    unittest.main()
