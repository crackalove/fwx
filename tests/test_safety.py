"""Safety layer tests: sanitisation, limits, atomic writes and collisions."""

from __future__ import annotations

import errno
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from fwx.safety import (
    LimitExceeded,
    Limits,
    OutputAllocator,
    OutputError,
    OutputExists,
    OutputWriter,
    UnsafePathError,
    atomic_write_chunks,
    atomic_write_text,
    format_bytes,
    parse_size,
    sanitize_archive_path,
    sanitize_component,
    sanitize_data,
    sanitize_text,
)


class SanitizeTextTests(unittest.TestCase):
    def test_nul_and_controls_are_escaped(self) -> None:
        raw = "a\x00b\x01c\nd\te\r\x7f\x85f"
        clean = sanitize_text(raw)
        self.assertNotIn("\x00", clean)
        self.assertIn("\\u0000", clean)
        self.assertIn("\\x01", clean)
        self.assertIn("\\n", clean)
        self.assertIn("\\t", clean)
        self.assertIn("\\r", clean)
        self.assertIn("\\x7f", clean)
        self.assertIn("\\u0085", clean)
        self.assertEqual(clean, "a\\u0000b\\x01c\\nd\\te\\r\\x7f\\u0085f")

    def test_surrogates_and_limits(self) -> None:
        clean = sanitize_text("ok\ud800bad")
        self.assertIn("ok", clean)
        self.assertNotIn("\ud800", clean)
        self.assertEqual(sanitize_text("abcdef", max_length=5), "ab...")
        self.assertEqual(sanitize_text(None), "")
        self.assertEqual(sanitize_text(123), "123")

    def test_sanitize_data_recursive(self) -> None:
        dirty = {"k\x00": ["v\x00", {"x": 1}], "n": None}
        clean = sanitize_data(dirty)
        self.assertNotIn("\x00", repr(clean))
        self.assertIn("k\\u0000", clean)
        self.assertEqual(clean["k\\u0000"][1], {"x": 1})


class SanitizeNameTests(unittest.TestCase):
    def test_windows_reserved_names(self) -> None:
        for reserved in (
            "CON",
            "con",
            "PrN.txt",
            "aux.tar.gz",
            "NUL",
            "COM1",
            "com9.log",
            "LPT1",
            "lpt9.bin",
            "CON .txt",
            "con..txt",
        ):
            clean = sanitize_component(reserved)
            self.assertTrue(clean.startswith("_"), (reserved, clean))
        self.assertEqual(sanitize_component("COM0"), "COM0")
        self.assertEqual(sanitize_component("console.txt"), "console.txt")

    def test_bad_characters_and_trailing_dots_spaces(self) -> None:
        self.assertEqual(sanitize_component("a<b>c:d\"e|f?g*h"), "a_b_c_d_e_f_g_h")
        self.assertEqual(sanitize_component("trail. . ."), "trail")
        self.assertEqual(sanitize_component("  spaced  "), "spaced")
        self.assertEqual(sanitize_component("ctrl\x00\x01\x1fname"), "ctrl___name")
        self.assertEqual(sanitize_component(".."), "_")
        self.assertEqual(sanitize_component("."), "_")
        self.assertEqual(sanitize_component(""), "_")
        self.assertEqual(sanitize_component("C:"), "C_")

    def test_length_limits(self) -> None:
        long_name = "a" * 500 + ".txt"
        clean = sanitize_component(long_name)
        self.assertLessEqual(len(clean), 120)
        self.assertLessEqual(len(clean.encode("utf-8")), 180)
        cyr = "ж" * 300
        clean_cyr = sanitize_component(cyr)
        self.assertLessEqual(len(clean_cyr.encode("utf-8")), 180)
        self.assertTrue(clean_cyr.startswith("ж"))

    def test_archive_path_traversal_and_absolute(self) -> None:
        self.assertEqual(sanitize_archive_path("../../evil"), ["evil"])
        self.assertEqual(sanitize_archive_path("/etc/passwd"), ["etc", "passwd"])
        self.assertEqual(
            sanitize_archive_path("C:\\Windows\\System32\\evil.dll"),
            ["Windows", "System32", "evil.dll"],
        )
        self.assertEqual(sanitize_archive_path("C:evil.txt"), ["evil.txt"])
        self.assertEqual(
            sanitize_archive_path("\\\\server\\share\\x"), ["server", "share", "x"]
        )
        self.assertEqual(sanitize_archive_path("a/../../b"), ["a", "b"])
        self.assertEqual(sanitize_archive_path("..\\..\\..\\"), [])
        self.assertEqual(sanitize_archive_path("."), [])
        self.assertEqual(sanitize_archive_path("dir/CON/file.txt"), ["dir", "_CON", "file.txt"])
        self.assertEqual(
            sanitize_archive_path("a/b/" + "x" * 500 + "/c.txt")[0:2], ["a", "b"]
        )
        long_path = sanitize_archive_path("/".join(["segment"] * 60))
        self.assertLessEqual(len("/".join(long_path)), 220)
        self.assertNotIn("..", long_path)


class SizeAndBudgetTests(unittest.TestCase):
    def test_parse_size(self) -> None:
        self.assertEqual(parse_size("100M"), 100 * 1024 * 1024)
        self.assertEqual(parse_size("64MiB"), 64 * 1024 * 1024)
        self.assertEqual(parse_size("512K"), 512 * 1024)
        self.assertEqual(parse_size("2G"), 2 * 1024 ** 3)
        self.assertEqual(parse_size("12345"), 12345)
        self.assertEqual(parse_size(" 10 mb "), 10 * 1024 * 1024)
        self.assertEqual(parse_size("1T"), 1024 ** 4)
        for bad in ("", "abc", "-5M", "10X", "1.5M"):
            with self.assertRaises(ValueError):
                parse_size(bad)

    def test_format_bytes(self) -> None:
        self.assertEqual(format_bytes(None), "-")
        self.assertEqual(format_bytes(0), "0 B")
        self.assertEqual(format_bytes(1023), "1023 B")
        self.assertEqual(format_bytes(1024), "1.0 KiB")
        self.assertEqual(format_bytes(1024 * 1024), "1.0 MiB")


class OutputAllocatorTests(unittest.TestCase):
    def test_collisions_case_insensitive_and_suffixes(self) -> None:
        alloc = OutputAllocator()
        self.assertEqual(alloc.allocate_file(["a.txt"]), ["a.txt"])
        self.assertEqual(alloc.allocate_file(["a.txt"]), ["a_2.txt"])
        self.assertEqual(alloc.allocate_file(["a.txt"]), ["a_3.txt"])
        self.assertEqual(alloc.allocate_file(["A.TXT"]), ["A_4.TXT"])
        self.assertEqual(alloc.allocate_file(["archive.tar.gz"]), ["archive.tar.gz"])
        self.assertEqual(alloc.allocate_file(["archive.tar.gz"]), ["archive.tar_2.gz"])

    def test_file_directory_collisions(self) -> None:
        alloc = OutputAllocator()
        self.assertEqual(alloc.allocate_file(["a"]), ["a"])
        self.assertEqual(alloc.allocate_file(["a", "b.txt"]), ["a_2", "b.txt"])
        self.assertEqual(alloc.allocate_dir(["a"]), ["a_2"])  # reused dir
        self.assertEqual(alloc.allocate_file(["a"]), ["a_3"])
        self.assertEqual(alloc.allocate_file(["a_2"]), ["a_2_2"])

    def test_reserved_names_and_long_names(self) -> None:
        alloc = OutputAllocator()
        self.assertEqual(alloc.allocate_file(["CON"]), ["_CON"])
        truncated = alloc.allocate_file(["x" * 200 + ".txt"])[0]
        self.assertLessEqual(len(truncated), 120)
        first = alloc.allocate_file(["y" * 200 + ".bin"])[0]
        second = alloc.allocate_file(["y" * 200 + ".bin"])[0]
        self.assertNotEqual(first, second)
        self.assertLessEqual(len(first), 120)
        self.assertLessEqual(len(second), 120)
        self.assertNotEqual(first, second[:-2])


class AtomicWriteTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory(prefix="fwx-test-safety-")
        self.root = Path(self._tmp.name)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def _temps(self, directory: Path) -> list:
        return [p.name for p in directory.rglob("*.part")]

    def test_atomic_write_no_overwrite_and_cleanup(self) -> None:
        target = self.root / "out" / "file.bin"
        atomic_write_chunks(target, [b"abc", b"def"], overwrite=False)
        self.assertEqual(target.read_bytes(), b"abcdef")
        self.assertEqual(self._temps(self.root), [])
        with self.assertRaises(OutputExists):
            atomic_write_chunks(target, [b"NEW"], overwrite=False)
        self.assertEqual(target.read_bytes(), b"abcdef")
        self.assertEqual(self._temps(self.root), [])
        atomic_write_chunks(target, [b"NEW"], overwrite=True)
        self.assertEqual(target.read_bytes(), b"NEW")
        self.assertEqual(self._temps(self.root), [])

    def test_no_overwrite_fallback_without_hardlinks_never_clobbers(self) -> None:
        target = self.root / "fallback.bin"

        def deny_link(*args, **kwargs):
            raise OSError(errno.EPERM, "hardlinks unsupported")

        def forbidden_replace(*args, **kwargs):
            raise AssertionError("os.replace must not be used without --overwrite")

        with mock.patch("fwx.safety.os.link", side_effect=deny_link), mock.patch(
            "fwx.safety.os.replace", side_effect=forbidden_replace
        ):
            atomic_write_chunks(target, [b"first", b"-file"], overwrite=False)
            self.assertEqual(target.read_bytes(), b"first-file")
            with self.assertRaises(OutputExists):
                atomic_write_chunks(target, [b"overwrite"], overwrite=False)
            self.assertEqual(target.read_bytes(), b"first-file")
        self.assertEqual(self._temps(self.root), [])

    def test_atomic_write_error_removes_temp(self) -> None:
        target = self.root / "file.bin"

        def broken():
            yield b"partial"
            raise RuntimeError("boom")

        with self.assertRaises(RuntimeError):
            atomic_write_chunks(target, broken(), overwrite=True)
        self.assertFalse(target.exists())
        self.assertEqual(self._temps(self.root), [])

    def test_budget_limit_removes_temp(self) -> None:
        writer = OutputWriter(self.root / "out", Limits(max_file_bytes=10), overwrite=False)
        with self.assertRaises(LimitExceeded):
            writer.write_file(["big.bin"], [b"1234567890", b"X"])
        self.assertEqual(writer.budget.files_written, 0)
        self.assertFalse((self.root / "out" / "big.bin").exists())
        self.assertEqual(self._temps(self.root), [])
        # Once tripped, further writes are refused.
        with self.assertRaises(LimitExceeded):
            writer.write_file(["small.bin"], [b"ok"])

    def test_budget_total_and_count_limits(self) -> None:
        writer = OutputWriter(
            self.root / "out",
            Limits(max_files=2, max_total_bytes=8, max_file_bytes=100),
            overwrite=False,
        )
        writer.write_file(["a.bin"], [b"1234"])
        writer.write_file(["b.bin"], [b"1234"])
        with self.assertRaises(LimitExceeded):
            writer.write_file(["c.bin"], [b"1"])
        self.assertEqual(writer.budget.files_written, 2)
        self.assertEqual(writer.budget.bytes_written, 8)
        self.assertEqual(self._temps(self.root), [])

    def test_writer_rejects_unsafe_components(self) -> None:
        writer = OutputWriter(self.root / "out", Limits(), overwrite=True)
        with self.assertRaises(UnsafePathError):
            writer.write_file(["..", "evil.txt"], [b"x"])
        with self.assertRaises(UnsafePathError):
            writer.write_file(["sub/evil.txt"], [b"x"])
        self.assertEqual(self._temps(self.root), [])

    def test_writer_rejects_symlink_component_if_supported(self) -> None:
        out = self.root / "out"
        outside = self.root / "outside"
        out.mkdir()
        outside.mkdir()
        try:
            os.symlink(str(outside), str(out / "link"), target_is_directory=True)
        except (OSError, NotImplementedError):
            self.skipTest("symlinks are not available on this machine")
        writer = OutputWriter(out, Limits(), overwrite=True)
        with self.assertRaises(OutputError):
            writer.write_file(["link", "escape.txt"], [b"x"])
        self.assertFalse((outside / "escape.txt").exists())
        self.assertEqual(self._temps(self.root), [])

    def test_atomic_text_report(self) -> None:
        target = self.root / "r" / "report.json"
        atomic_write_text(target, '{"a": 1}\n', overwrite=False)
        self.assertEqual(target.read_text(encoding="utf-8"), '{"a": 1}\n')
        with self.assertRaises(OutputExists):
            atomic_write_text(target, "new", overwrite=False)
        atomic_write_text(target, "new", overwrite=True)
        self.assertEqual(target.read_text(encoding="utf-8"), "new")


if __name__ == "__main__":
    unittest.main()
