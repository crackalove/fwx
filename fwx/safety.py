"""Path sanitisation, limits, atomic output and output-name allocation.

Everything that touches the filesystem goes through this module. Archive and
filesystem names are untrusted input: they are cleaned of traversal,
Windows-reserved names, control characters and overlong components before any
path is built.
"""

from __future__ import annotations

import errno
import hashlib
import os
import re
import shutil
import tempfile
import unicodedata
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

from .models import Artifact, ExtractionResult, Limits

# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------


class FwxError(Exception):
    """Base class for errors that are safe to show to the user."""


class UsageError(FwxError):
    """Bad arguments, unreadable input or unusable output location."""


class OutputError(FwxError):
    """Filesystem write failure / unsafe output path."""


class OutputExists(OutputError):
    """Target exists and --overwrite was not given."""


class LimitExceeded(FwxError):
    """A configured extraction limit was hit."""


class ExtractionError(FwxError):
    """Malformed or unsupported container contents."""


class TruncatedError(ExtractionError):
    """Container ends before its declared data does."""


class UnsupportedError(FwxError):
    """Well-formed feature that the Python standard library cannot decode."""


class UnsafePathError(OutputError):
    """An output path escaped the output directory."""


# ---------------------------------------------------------------------------
# Text / filename sanitisation
# ---------------------------------------------------------------------------

_CONTROL_NAMES = {"\n": "\\n", "\r": "\\r", "\t": "\\t", "\b": "\\b", "\f": "\\f"}


def _clean_unicode(text: str) -> str:
    # Invalid lone surrogates cannot be encoded to UTF-8 or written to disk.
    return text.encode("utf-8", "replace").decode("utf-8")


def sanitize_text(value: Any, max_length: Optional[int] = None) -> str:
    """Make arbitrary text single-line and free of NUL/control characters.

    NUL becomes the literal six-character escape ``\\u0000`` so no raw NUL
    can ever reach stdout, a log, HTML or JSON. Other C0/C1 controls and DEL
    are escaped as well.
    """

    if value is None:
        return ""
    text = _clean_unicode(value if isinstance(value, str) else str(value))
    out: List[str] = []
    for ch in text:
        code = ord(ch)
        if code == 0:
            out.append("\\u0000")
        elif ch in _CONTROL_NAMES:
            out.append(_CONTROL_NAMES[ch])
        elif code < 0x20 or code == 0x7F:
            out.append("\\x%02x" % code)
        elif 0x80 <= code <= 0x9F:
            out.append("\\u%04x" % code)
        else:
            out.append(ch)
    result = "".join(out)
    if max_length is not None and max_length >= 0 and len(result) > max_length:
        if max_length <= 3:
            result = result[:max_length]
        else:
            result = result[: max_length - 3] + "..."
    return result


_WINDOWS_RESERVED = frozenset(
    {"CON", "PRN", "AUX", "NUL"}
    | {"COM%d" % i for i in range(1, 10)}
    | {"LPT%d" % i for i in range(1, 10)}
)
_WINDOWS_BAD_CHARS = set('<>:"|?*/\\')
MAX_COMPONENT_CHARS = 120
MAX_COMPONENT_BYTES = 180
MAX_PATH_CHARS = 220
_DRIVE_PREFIX = re.compile(r"^[A-Za-z]:")


def _truncate_component(text: str) -> str:
    if len(text) > MAX_COMPONENT_CHARS:
        text = text[:MAX_COMPONENT_CHARS]
    text = text.rstrip(". ")
    while len(text.encode("utf-8")) > MAX_COMPONENT_BYTES:
        text = text[:-1]
    text = text.rstrip(". ")
    return text


def sanitize_component(raw: Any) -> str:
    """Turn one untrusted path component into a safe filename component."""

    text = _clean_unicode(raw if isinstance(raw, str) else str(raw))
    out: List[str] = []
    for ch in text:
        code = ord(ch)
        if code == 0 or code < 0x20 or code == 0x7F or 0x80 <= code <= 0x9F:
            out.append("_")
        elif ch in _WINDOWS_BAD_CHARS:
            out.append("_")
        else:
            out.append(ch)
    name = "".join(out).strip()
    name = name.rstrip(". ")
    # Windows normalises Unicode; normalise as well so collision handling and
    # reserved-name checks see the same spelling the filesystem will use.
    name = unicodedata.normalize("NFC", name)
    name = _truncate_component(name)
    if not name:
        name = "_"
    # Windows also treats "CON .txt" / "CON..txt" as device names.
    if name.split(".", 1)[0].rstrip(" ").upper() in _WINDOWS_RESERVED:
        name = "_" + name
    return _truncate_component(name)


def sanitize_archive_path(raw: Any, max_total: int = MAX_PATH_CHARS) -> List[str]:
    """Split an untrusted archive path into safe relative components.

    Absolute paths, drive prefixes, UNC prefixes and every ``..`` component
    are removed. Backslashes are treated as separators on every platform.
    """

    text = _clean_unicode(raw if isinstance(raw, str) else str(raw))
    text = text.replace("\\", "/")
    text = _DRIVE_PREFIX.sub("", text)
    parts: List[str] = []
    for piece in text.split("/"):
        if piece in ("", ".", ".."):
            continue
        comp = sanitize_component(piece)
        parts.append(comp)
    if not parts:
        return []
    # Bound the total path length by shortening the final components first.
    while len(parts) > 1 and sum(len(p) for p in parts) + len(parts) - 1 > max_total:
        budget = max_total - (sum(len(p) for p in parts[:-1]) + len(parts) - 1)
        if budget < 1:
            parts.pop()
            continue
        if len(parts[-1]) > budget:
            trimmed = parts[-1][:budget].rstrip(". ")
            if trimmed:
                parts[-1] = trimmed
            else:
                parts.pop()
        break
    if not parts:
        return []
    if sum(len(p) for p in parts) + len(parts) - 1 > max_total:
        only = parts[0][:max_total].rstrip(". ")
        parts = [only or "_"]
    return parts


def path_needs_sanitizing(raw: str, sanitized: Sequence[str]) -> bool:
    """True when the original entry path was absolute/traversal/drive-ish."""

    text = raw.replace("\\", "/")
    if text.startswith("/") or _DRIVE_PREFIX.match(text) or "\\" in raw:
        return True
    if any(piece == ".." for piece in text.split("/")):
        return True
    joined = "/".join(sanitized)
    cleaned = "/".join(p for p in text.split("/") if p not in ("", "."))
    if cleaned.endswith("/"):
        cleaned = cleaned[:-1]
    return joined != cleaned


def sanitize_data(value: Any) -> Any:
    """Recursively sanitise all strings (and dict keys) for JSON/HTML output."""

    if isinstance(value, str):
        return sanitize_text(value)
    if isinstance(value, dict):
        return {sanitize_text(str(k)): sanitize_data(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [sanitize_data(v) for v in value]
    if isinstance(value, (bytes, bytearray)):
        return sanitize_text(bytes(value).decode("utf-8", "replace"))
    if isinstance(value, (int, float, bool)) or value is None:
        return value
    return sanitize_text(str(value))


# ---------------------------------------------------------------------------
# Human sizes and limits
# ---------------------------------------------------------------------------

_SIZE_RE = re.compile(r"^\s*(\d+)\s*([kmgt]?)(i?b?)?\s*$", re.IGNORECASE)
_SIZE_MULT = {"": 1, "k": 1024, "m": 1024 ** 2, "g": 1024 ** 3, "t": 1024 ** 4}


def parse_size(text: Any) -> int:
    """Parse ``123`` or ``100M``/``64MiB`` style limits (binary multiples)."""

    raw = str(text)
    match = _SIZE_RE.match(raw)
    if not match:
        raise ValueError("invalid size %r (use e.g. 1048576, 512K, 100M, 2G)" % raw)
    number, prefix, _b = match.groups()
    return int(number) * _SIZE_MULT[prefix.lower()]


def format_bytes(value: Optional[int]) -> str:
    if value is None:
        return "-"
    if value < 1024:
        return "%d B" % value
    units = ("KiB", "MiB", "GiB", "TiB")
    amount = float(value)
    for unit in units:
        amount /= 1024.0
        if amount < 1024.0 or unit == units[-1]:
            return "%.1f %s" % (amount, unit)
    return "%d B" % value


def check_limits(limits: Limits) -> None:
    if limits.max_depth < 1 or limits.max_depth > 64:
        raise UsageError("max-depth must be between 1 and 64")
    for name in ("max_files", "max_total_bytes", "max_file_bytes"):
        if getattr(limits, name) < 1:
            raise UsageError("%s must be positive" % name.replace("_", "-"))


# ---------------------------------------------------------------------------
# Budget
# ---------------------------------------------------------------------------


class Budget:
    """Tracks committed output and enforces file/byte/count limits."""

    def __init__(self, limits: Limits) -> None:
        self.limits = limits
        self.files_written = 0
        self.bytes_written = 0
        self.stop_reason: Optional[str] = None

    def _trip(self, reason: str) -> None:
        if self.stop_reason is None:
            self.stop_reason = reason

    def check_file_start(self) -> None:
        if self.stop_reason is not None:
            raise LimitExceeded(self.stop_reason)
        if self.files_written + 1 > self.limits.max_files:
            self._trip("max-files limit exceeded (%d files)" % self.limits.max_files)
            raise LimitExceeded(self.stop_reason or "max-files limit exceeded")

    def note_progress(self, file_size: int) -> None:
        """Called by the writer for every chunk with the current file size."""

        if file_size > self.limits.max_file_bytes:
            self._trip(
                "max-file-bytes limit exceeded (%d > %d)"
                % (file_size, self.limits.max_file_bytes)
            )
            raise LimitExceeded(self.stop_reason or "max-file-bytes limit exceeded")
        if self.bytes_written + file_size > self.limits.max_total_bytes:
            self._trip(
                "max-total-bytes limit exceeded (%d + %d > %d)"
                % (self.bytes_written, file_size, self.limits.max_total_bytes)
            )
            raise LimitExceeded(self.stop_reason or "max-total-bytes limit exceeded")

    def commit_file(self, size: int) -> None:
        self.files_written += 1
        self.bytes_written += size

    @property
    def stopped(self) -> bool:
        return self.stop_reason is not None


# ---------------------------------------------------------------------------
# Path containment / atomic filesystem operations
# ---------------------------------------------------------------------------


def _norm(path: Path) -> str:
    return os.path.normcase(os.path.realpath(str(path)))


def is_within(root: Path, candidate: Path) -> bool:
    root_real = _norm(root)
    cand_real = _norm(candidate)
    try:
        return os.path.commonpath([root_real, cand_real]) == root_real
    except ValueError:  # different drives on Windows
        return False


def _validate_components(parts: Sequence[str]) -> None:
    for comp in parts:
        if (
            not isinstance(comp, str)
            or comp in ("", ".", "..")
            or "/" in comp
            or "\\" in comp
            or "\x00" in comp
        ):
            raise UnsafePathError("unsafe output path component: %r" % comp)


def _ensure_dirs(root_real: Path, parts: Sequence[str]) -> Path:
    _validate_components(parts)
    cur = root_real
    for comp in parts:
        cur = cur / comp
        if cur.exists() or cur.is_symlink():
            if cur.is_symlink() or not cur.is_dir():
                raise OutputError("output path component is not a directory: %s" % cur)
        else:
            try:
                cur.mkdir()
            except FileExistsError:
                if cur.is_symlink() or not cur.is_dir():
                    raise OutputError("output path component is not a directory: %s" % cur)
            except OSError as exc:
                raise OutputError("cannot create directory %s: %s" % (cur, exc))
        if not is_within(root_real, cur):
            raise UnsafePathError("output path escapes output directory")
    return cur


def _copy_exclusive(temp_path: Path, target: Path) -> None:
    """No-clobber publish fallback for filesystems without hard links.

    The target is created with O_CREAT|O_EXCL, so a concurrent process cannot
    be overwritten. If copying fails the partially created target is removed.
    """

    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_BINARY", 0)
    try:
        fd = os.open(str(target), flags, 0o644)
    except FileExistsError:
        raise OutputExists("output file already exists: %s" % target)
    except OSError as exc:
        if exc.errno == errno.EEXIST:
            raise OutputExists("output file already exists: %s" % target)
        raise OutputError("cannot publish %s: %s" % (target, exc))
    try:
        with open(str(temp_path), "rb") as src:
            with os.fdopen(fd, "wb") as dst:
                fd = -1
                shutil.copyfileobj(src, dst, 1024 * 1024)
                dst.flush()
        os.unlink(str(temp_path))
    except BaseException:
        if fd >= 0:
            try:
                os.close(fd)
            except OSError:
                pass
        try:
            os.unlink(str(target))
        except OSError:
            pass
        raise


def _publish(temp_path: Path, target: Path, overwrite: bool) -> None:
    """Publish temp_path at target without partial files.

    Without --overwrite the existence check and publish are combined through
    os.link (atomic no-clobber); a portable O_EXCL copy fallback is used on
    filesystems without hard links. An existing target is never replaced in
    no-overwrite mode.
    """

    if overwrite:
        os.replace(str(temp_path), str(target))
        return
    try:
        os.link(str(temp_path), str(target))
    except FileExistsError:
        raise OutputExists("output file already exists: %s" % target)
    except OSError as exc:
        if exc.errno == errno.EEXIST:
            raise OutputExists("output file already exists: %s" % target)
        # FAT/exFAT and some network shares have no hard links.
        if target.exists() or target.is_symlink():
            raise OutputExists("output file already exists: %s" % target)
        _copy_exclusive(temp_path, target)
        return
    try:
        os.unlink(str(temp_path))
    except OSError:
        pass


def atomic_write_chunks(
    target: Path,
    chunks: Iterable[bytes],
    overwrite: bool,
    budget: Optional[Budget] = None,
    on_progress: Optional[Any] = None,
) -> Tuple[int, str]:
    """Write chunks to a temp file in the target directory, then rename."""

    parent = target.parent
    try:
        parent.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        raise OutputError("cannot create directory %s: %s" % (parent, exc))
    if not parent.is_dir():
        raise OutputError("output parent is not a directory: %s" % parent)
    if target.is_dir():
        raise OutputError("output target is a directory: %s" % target)
    if not overwrite and (target.exists() or target.is_symlink()):
        raise OutputExists("output file already exists: %s" % target)

    fd, temp_name = tempfile.mkstemp(prefix=".fwx-", suffix=".part", dir=str(parent))
    temp_path = Path(temp_name)
    size = 0
    digest = hashlib.sha256()
    try:
        with os.fdopen(fd, "wb") as handle:
            for chunk in chunks:
                if not chunk:
                    continue
                if not isinstance(chunk, (bytes, bytearray, memoryview)):
                    raise OutputError("internal error: output chunk is not bytes")
                data = bytes(chunk)
                size += len(data)
                if budget is not None:
                    budget.note_progress(size)
                handle.write(data)
                digest.update(data)
                if on_progress is not None:
                    on_progress(size)
            handle.flush()
        try:
            os.chmod(str(temp_path), 0o644)
        except OSError:
            pass
        _publish(temp_path, target, overwrite)
        if budget is not None:
            budget.commit_file(size)
        return size, digest.hexdigest()
    except BaseException:
        # Includes KeyboardInterrupt and writer errors: never leave a temp file.
        try:
            if temp_path.exists():
                temp_path.unlink()
        except OSError:
            pass
        raise


def atomic_write_bytes(path: Path, data: bytes, overwrite: bool = False) -> None:
    """Atomically write one blob (used for JSON/HTML reports)."""

    atomic_write_chunks(path, [data], overwrite=overwrite)
    # Hard-link publishing leaves temp removed; if replace was used it is gone.


def atomic_write_text(path: Path, text: str, overwrite: bool = False) -> None:
    atomic_write_bytes(path, text.encode("utf-8"), overwrite=overwrite)


def remove_empty_tree(path: Path, stop_at: Path) -> None:
    """Remove empty directories from path upward, stopping at stop_at."""

    try:
        stop_real = Path(os.path.realpath(str(stop_at)))
        cur = Path(os.path.realpath(str(path)))
        if not is_within(stop_real, cur):
            return
        while cur != stop_real:
            try:
                cur.rmdir()
            except OSError:
                break
            cur = cur.parent
    except OSError:
        return


# ---------------------------------------------------------------------------
# Output writer and deterministic name allocator
# ---------------------------------------------------------------------------


class OutputWriter:
    """Writes files below a single root, enforcing containment and limits."""

    def __init__(self, root: Path, limits: Limits, overwrite: bool) -> None:
        self.root = Path(root)
        try:
            self.root.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            raise UsageError("cannot create output directory %s: %s" % (self.root, exc))
        if not self.root.is_dir():
            raise UsageError("output path is not a directory: %s" % self.root)
        self.root_real = Path(os.path.realpath(str(self.root)))
        self.budget = Budget(limits)
        self.overwrite = overwrite

    def ensure_dir(self, rel_parts: Sequence[str]) -> Path:
        if not rel_parts:
            return self.root_real
        directory = _ensure_dirs(self.root_real, rel_parts)
        if not is_within(self.root_real, directory):
            raise UnsafePathError("output directory escapes output root")
        return directory

    def write_file(
        self, rel_parts: Sequence[str], chunks: Iterable[bytes]
    ) -> Tuple[Path, int, str]:
        if not rel_parts:
            raise UnsafePathError("empty output file path")
        _validate_components(rel_parts)
        parent = self.ensure_dir(rel_parts[:-1])
        target = parent / rel_parts[-1]
        if not is_within(self.root_real, target):
            raise UnsafePathError("output file escapes output root")
        self.budget.check_file_start()
        size, digest = atomic_write_chunks(
            target,
            chunks,
            overwrite=self.overwrite,
            budget=self.budget,
            on_progress=None,
        )
        return target, size, digest


class OutputAllocator:
    """Allocates deterministic, case-insensitively unique paths.

    The allocator works inside one finding directory.  The first spelling of a
    name wins; later collisions get ``_2``, ``_3`` ... before the extension.
    File/directory collisions are resolved similarly.
    """

    def __init__(self) -> None:
        # canonical path tuple -> "file" | "dir"
        self._roles: Dict[Tuple[str, ...], str] = {}

    @staticmethod
    def _key(parts: Sequence[str]) -> Tuple[str, ...]:
        return tuple(unicodedata.normalize("NFC", p).casefold() for p in parts)

    def _is_reserved(self, parts: Sequence[str], role: str) -> bool:
        key = self._key(parts)
        existing = self._roles.get(key)
        if existing is None:
            return False
        if existing == role:
            # Re-using a directory path is allowed; files are never reused.
            return True
        return True

    def allocate_dir(self, parts: Sequence[str]) -> List[str]:
        if not parts:
            return []
        actual: List[str] = []
        for raw in parts:
            comp = sanitize_component(raw)
            candidate = actual + [comp]
            index = 1
            while True:
                role = self._roles.get(self._key(candidate))
                if role is None:
                    self._roles[self._key(candidate)] = "dir"
                    break
                if role == "dir":
                    # Re-use an existing (or implicit) directory component.
                    break
                index += 1
                comp = _suffix_component(raw, index, is_dir=True)
                candidate = actual + [comp]
            actual.append(comp)
        return actual

    def allocate_file(self, parts: Sequence[str]) -> List[str]:
        if not parts:
            parts = ["unnamed"]
        parent = self.allocate_dir(parts[:-1])
        original = sanitize_component(parts[-1])
        candidate = parent + [original]
        index = 1
        while self._is_reserved(candidate, "file"):
            index += 1
            candidate = parent + [_suffix_component(parts[-1], index, is_dir=False)]
        self._roles[self._key(candidate)] = "file"
        return candidate

    def allocate(self, raw_path: str, is_dir: bool) -> List[str]:
        parts = sanitize_archive_path(raw_path)
        if not parts:
            return []
        if is_dir:
            return self.allocate_dir(parts)
        return self.allocate_file(parts)


def _suffix_component(raw: Any, index: int, is_dir: bool) -> str:
    name = sanitize_component(raw)
    suffix = "_%d" % index
    if is_dir or "." not in name.lstrip("."):
        stem = name[: max(1, MAX_COMPONENT_CHARS - len(suffix))].rstrip(". ")
        return _truncate_component((stem or "_") + suffix)
    stem, ext = name.rsplit(".", 1)
    allowed = MAX_COMPONENT_CHARS - len(suffix) - len(ext) - 1
    if allowed < 1:
        base = name[: max(1, MAX_COMPONENT_CHARS - len(suffix))].rstrip(". ")
        return _truncate_component((base or "_") + suffix)
    stem = stem[:allowed].rstrip(". ")
    if not stem:
        stem = "_"
    return _truncate_component(stem + suffix + "." + ext)


# ---------------------------------------------------------------------------
# Finding sink: allocator + writer + result bound together
# ---------------------------------------------------------------------------


class FindingSink:
    """Where one finding's files go. Also records artifacts for the report."""

    def __init__(
        self,
        writer: OutputWriter,
        slug: str,
        allocator: Optional[OutputAllocator] = None,
    ) -> None:
        self.writer = writer
        self.slug = slug
        self.allocator = allocator or OutputAllocator()
        self.result = ExtractionResult()

    @property
    def budget(self) -> Budget:
        return self.writer.budget

    def ensure_dir(self, parts: Sequence[str]) -> List[str]:
        actual = self.allocator.allocate_dir(parts)
        if actual:
            self.writer.ensure_dir([self.slug] + actual)
            self.result.touched = True
        return actual

    def write_file(self, parts: Sequence[str], chunks: Iterable[bytes]) -> Artifact:
        actual = self.allocator.allocate_file(parts)
        rel = "/".join(actual)
        _target, size, digest = self.writer.write_file(
            [self.slug] + actual, chunks
        )
        artifact = Artifact(rel_path=rel, size=size, sha256=digest)
        self.result.add_artifact(artifact)
        return artifact

    def warn_path_sanitized(self, raw: Any, sanitized: Sequence[str]) -> None:
        if not isinstance(raw, str):
            raw = str(raw)
        if path_needs_sanitizing(raw, sanitized):
            self.result.warn(
                "unsafe entry path sanitized: %s -> %s"
                % (sanitize_text(raw, 120), "/".join(sanitized))
            )
