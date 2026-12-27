"""Streaming decompressors and archive extractors (gzip/xz/bzip2/zip/tar)."""

from __future__ import annotations

import bz2
import lzma
import stat
import struct
import tarfile
import zipfile
import zlib
from dataclasses import dataclass
from typing import Any, Dict, Generator, Iterator, List, Optional, Tuple

from .fileview import FileView
from .models import STATUS_UNSUPPORTED
from .safety import (
    ExtractionError,
    FindingSink,
    LimitExceeded,
    TruncatedError,
    UnsupportedError,
    sanitize_archive_path,
    sanitize_component,
    sanitize_text,
)
from .signatures import (
    _tar_header_fields,
    parse_gzip_header,
    validate_bzip2,
    validate_xz,
)

IN_CHUNK = 64 * 1024
OUT_CHUNK = 1024 * 1024
COPY_CHUNK = 256 * 1024
XZ_MEMLIMIT = 256 * 1024 * 1024
ZERO_BLOCK = b"\x00" * 512

ZIP_SUPPORTED_METHODS = frozenset(
    {
        zipfile.ZIP_STORED,
        zipfile.ZIP_DEFLATED,
        zipfile.ZIP_BZIP2,
        getattr(zipfile, "ZIP_LZMA", 14),
    }
)


# ---------------------------------------------------------------------------
# gzip / xz / bzip2
# ---------------------------------------------------------------------------


def _gunzip_member(view: FileView, pos: int) -> Generator[bytes, None, int]:
    dec = zlib.decompressobj(31)
    feed_pos = pos
    buf = b""
    while True:
        if not buf:
            if feed_pos >= view.size:
                raise TruncatedError("gzip stream truncated (missing trailer)")
            buf = view.read_at(feed_pos, IN_CHUNK)
            if not buf:
                raise TruncatedError("gzip stream truncated (missing trailer)")
        try:
            out = dec.decompress(buf, OUT_CHUNK)
        except zlib.error as exc:
            raise ExtractionError("gzip: %s" % exc)
        if out:
            yield out
        if dec.eof:
            return feed_pos + len(buf) - len(dec.unused_data)
        tail = dec.unconsumed_tail
        if tail:
            feed_pos = feed_pos + len(buf) - len(tail)
            buf = tail
        else:
            feed_pos += len(buf)
            buf = b""


def _gzip_chunks(
    view: FileView, start: int, sink: FindingSink
) -> Generator[bytes, None, None]:
    pos = start
    first = True
    last_end = start
    while True:
        if not first:
            parsed = parse_gzip_header(view, pos)
            if parsed is None or parsed.status != "ok":
                break
        end = yield from _gunzip_member(view, pos)
        pos = end
        last_end = end
        first = False
    sink.result.compressed_size = last_end - start


def _unxz_member(view: FileView, pos: int) -> Generator[bytes, None, int]:
    try:
        dec = lzma.LZMADecompressor(format=lzma.FORMAT_XZ, memlimit=XZ_MEMLIMIT)
    except (lzma.LZMAError, MemoryError, ValueError) as exc:
        raise ExtractionError("xz: cannot initialise decoder: %s" % exc)
    total_fed = 0
    next_read = pos
    stalled = 0
    while True:
        if dec.needs_input:
            if next_read >= view.size:
                raise TruncatedError("xz stream truncated")
            buf = view.read_at(next_read, IN_CHUNK)
            if not buf:
                raise TruncatedError("xz stream truncated")
            next_read += len(buf)
            total_fed += len(buf)
        else:
            buf = b""
        try:
            out = dec.decompress(buf, OUT_CHUNK)
        except (lzma.LZMAError, MemoryError, EOFError, ValueError) as exc:
            raise ExtractionError("xz: %s" % exc)
        if out:
            yield out
            stalled = 0
        elif not dec.eof and not dec.needs_input:
            stalled += 1
            if stalled > 16:
                raise ExtractionError("xz decoder made no progress")
        if dec.eof:
            return pos + total_fed - len(dec.unused_data)


def _xz_chunks(
    view: FileView, start: int, sink: FindingSink
) -> Generator[bytes, None, None]:
    pos = start
    while True:
        end = yield from _unxz_member(view, pos)
        sink.result.compressed_size = end - start
        pos = end
        # XZ stream padding is a multiple of four zero bytes. Only consume it
        # when another valid XZ stream follows.
        probe = pos
        while probe + 4 <= view.size and view.read_at(probe, 4) == b"\x00\x00\x00\x00":
            probe += 4
        if probe >= view.size:
            break
        nxt = validate_xz(view, probe)
        if nxt is None or nxt.status != "ok":
            break
        pos = probe


def _unbz2_member(view: FileView, pos: int) -> Generator[bytes, None, int]:
    dec = bz2.BZ2Decompressor()
    total_fed = 0
    next_read = pos
    stalled = 0
    while True:
        if dec.needs_input:
            if next_read >= view.size:
                raise TruncatedError("bzip2 stream truncated")
            buf = view.read_at(next_read, IN_CHUNK)
            if not buf:
                raise TruncatedError("bzip2 stream truncated")
            next_read += len(buf)
            total_fed += len(buf)
        else:
            buf = b""
        try:
            out = dec.decompress(buf, OUT_CHUNK)
        except (OSError, EOFError, ValueError) as exc:
            raise ExtractionError("bzip2: %s" % exc)
        if out:
            yield out
            stalled = 0
        elif not dec.eof and not dec.needs_input:
            stalled += 1
            if stalled > 16:
                raise ExtractionError("bzip2 decoder made no progress")
        if dec.eof:
            return pos + total_fed - len(dec.unused_data)


def _bz2_chunks(
    view: FileView, start: int, sink: FindingSink
) -> Generator[bytes, None, None]:
    pos = start
    first = True
    last_end = start
    while True:
        if not first:
            parsed = validate_bzip2(view, pos)
            if parsed is None or parsed.status != "ok":
                break
        end = yield from _unbz2_member(view, pos)
        pos = end
        last_end = end
        first = False
    sink.result.compressed_size = last_end - start


PROBE_MAX_OUTPUT = 128 * 1024 * 1024
PROBE_MAX_MEMBERS = 65536


def probe_stream_extent(
    view: FileView,
    start: int,
    kind: str,
    max_output: Optional[int] = None,
) -> Optional[int]:
    """Return the exact end offset of a logical stream (all members).

    Used by candidate de-duplication so concatenated gzip/xz/bzip2 members are
    reported as one stream rather than as extra sibling containers. Output is
    discarded and bounded; None means unknown/corrupt/over the probe budget.
    """

    if max_output is None:
        max_output = PROBE_MAX_OUTPUT
    pos = start
    first = True
    total_output = 0
    members = 0
    try:
        while True:
            if not first:
                if kind == "gzip":
                    parsed = parse_gzip_header(view, pos)
                    if parsed is None or parsed.status != "ok":
                        break
                elif kind == "bzip2":
                    parsed_bz = validate_bzip2(view, pos)
                    if parsed_bz is None or parsed_bz.status != "ok":
                        break
            if members >= PROBE_MAX_MEMBERS:
                return None
            if kind == "gzip":
                gen = _gunzip_member(view, pos)
            elif kind == "xz":
                gen = _unxz_member(view, pos)
            elif kind == "bzip2":
                gen = _unbz2_member(view, pos)
            else:
                return None
            member_end: Optional[int] = None
            while True:
                try:
                    out = next(gen)
                except StopIteration as stop:
                    member_end = stop.value
                    break
                total_output += len(out)
                if total_output > max_output:
                    gen.close()
                    return None
            if member_end is None:
                return None
            pos = member_end
            members += 1
            first = False
            if kind == "xz":
                probe = pos
                while (
                    probe + 4 <= view.size
                    and view.read_at(probe, 4) == b"\x00\x00\x00\x00"
                ):
                    probe += 4
                if probe < view.size:
                    nxt = validate_xz(view, probe)
                    if nxt is not None and nxt.status == "ok":
                        pos = probe
                        continue
                break
        return pos
    except (ExtractionError, TruncatedError, OSError, ValueError):
        return None


def _stream_filename(kind: str, raw_name: Optional[str]) -> str:
    if kind == "gzip" and raw_name:
        # FNAME is a single filename by specification, but tolerate embedded
        # path separators and take only the final component.
        pieces = sanitize_archive_path(raw_name)
        if pieces:
            return pieces[-1]
        return sanitize_component(raw_name)
    return "payload.bin"


def extract_stream(view: FileView, start: int, kind: str, sink: FindingSink) -> None:
    """Extract a gzip/xz/bzip2 stream. May be several concatenated members."""

    res = sink.result
    raw_name: Optional[str] = None
    if kind == "gzip":
        parsed = parse_gzip_header(view, start)
        if parsed is None or parsed.status != "ok":
            raise ExtractionError("gzip header is no longer valid")
        raw_name = parsed.fields.get("name")
        chunks: Iterator[bytes] = _gzip_chunks(view, start, sink)
    elif kind == "xz":
        chunks = _xz_chunks(view, start, sink)
    elif kind == "bzip2":
        chunks = _bz2_chunks(view, start, sink)
    else:  # pragma: no cover - orchestrator dispatch bug
        raise ExtractionError("unknown stream type %r" % kind)
    filename = _stream_filename(kind, raw_name)
    if raw_name:
        cleaned = _stream_filename(kind, raw_name)
        if cleaned != raw_name:
            res.warn(
                "embedded name sanitized: %s -> %s"
                % (sanitize_text(raw_name, 120), cleaned)
            )
    sink.write_file([filename], chunks)


# ---------------------------------------------------------------------------
# ZIP
# ---------------------------------------------------------------------------


class SliceIO:
    """Minimal seekable read-only view over a bounded region of a FileView."""

    def __init__(self, view: FileView, start: int, length: int) -> None:
        self._view = view
        self._start = start
        self._length = max(0, length)
        self._pos = 0

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self._pos

    def seek(self, offset: int, whence: int = 0) -> int:
        if whence == 0:
            new_pos = offset
        elif whence == 1:
            new_pos = self._pos + offset
        elif whence == 2:
            new_pos = self._length + offset
        else:
            raise ValueError("invalid whence")
        if new_pos < 0:
            raise ValueError("negative seek position")
        self._pos = new_pos
        return self._pos

    def read(self, size: int = -1) -> bytes:
        if self._pos >= self._length:
            return b""
        if size is None or size < 0:
            size = self._length - self._pos
        size = min(size, self._length - self._pos)
        data = self._view.read_at(self._start + self._pos, size)
        self._pos += len(data)
        return data

    def close(self) -> None:  # zipfile may call close(); view is owned elsewhere
        return None


@dataclass
class ZipBounds:
    end: int
    eocd_offset: int
    cd_offset: int
    cd_size: int
    entries: int


def _zip64_or_classic(
    view: FileView, start: int, eocd_pos: int
) -> Optional[ZipBounds]:
    rel = eocd_pos - start
    head = view.read_at(eocd_pos, 22)
    if len(head) < 22 or head[:4] != b"PK\x05\x06":
        return None
    (
        _sig,
        disk_no,
        cd_disk,
        entries_disk,
        entries_total,
        cd_size,
        cd_offset,
        comment_len,
    ) = struct.unpack("<4sHHHHIIH", head)
    archive_end = eocd_pos + 22 + comment_len
    if archive_end > view.size:
        return None

    needs_zip64 = (
        entries_total == 0xFFFF
        or entries_disk == 0xFFFF
        or cd_size == 0xFFFFFFFF
        or cd_offset == 0xFFFFFFFF
    )
    if not needs_zip64:
        if disk_no != 0 or cd_disk != 0 or entries_disk != entries_total:
            return None
        if cd_offset + cd_size != rel:
            return None
        if entries_total == 0:
            if cd_size != 0 or cd_offset != 0:
                return None
        else:
            if view.read_at(start + cd_offset, 4) != b"PK\x01\x02":
                return None
        return ZipBounds(archive_end, eocd_pos, cd_offset, cd_size, entries_total)

    # ZIP64: EOCD locator immediately precedes the classic EOCD.
    loc_pos = eocd_pos - 20
    if loc_pos < start:
        return None
    locator = view.read_at(loc_pos, 20)
    if len(locator) < 20:
        return None
    sig, disk_with_eocd, z64_offset, total_disks = struct.unpack("<4sIQI", locator)
    if sig != b"PK\x06\x07" or disk_with_eocd != 0 or total_disks != 1:
        return None
    z64_abs = start + z64_offset
    if z64_abs < start or z64_abs + 56 > loc_pos:
        return None
    record = view.read_at(z64_abs, 56)
    if len(record) < 56 or record[:4] != b"PK\x06\x06":
        return None
    (
        _sig2,
        size_record,
        _ver_made,
        _ver_need,
        disk_field,
        cd_disk_field,
        entries_disk64,
        entries_total64,
        cd_size64,
        cd_offset64,
    ) = struct.unpack("<4sQHHIIQQQQ", record)
    if size_record < 44 or disk_field != 0 or cd_disk_field != 0:
        return None
    if entries_disk64 != entries_total64:
        return None
    if z64_abs + 12 + size_record + 20 != eocd_pos:
        return None
    if cd_offset64 + cd_size64 != z64_abs - start:
        return None
    if entries_total64 > 0:
        if view.read_at(start + cd_offset64, 4) != b"PK\x01\x02":
            return None
    if entries_total64 > 0x7FFFFFFF:
        return None
    return ZipBounds(archive_end, eocd_pos, cd_offset64, cd_size64, entries_total64)


def find_zip_bounds(view: FileView, start: int) -> Optional[ZipBounds]:
    """Locate a structurally valid EOCD belonging to the archive at ``start``."""

    search_from = start + 22
    while search_from <= view.size - 22:
        pos = view.find(b"PK\x05\x06", search_from)
        if pos < 0:
            return None
        bounds = _zip64_or_classic(view, start, pos)
        if bounds is not None:
            return bounds
        search_from = pos + 1
    return None


def zip_local_extent(view: FileView, start: int) -> Optional[int]:
    """Best-effort span of sequential ZIP local records when no EOCD exists.

    Used only for de-duplication of interior ``PK\x03\\x04`` headers in a
    truncated archive. Records with data descriptors (unknown compressed size)
    stop the walk conservatively.
    """

    pos = start
    last = start
    while pos + 30 <= view.size:
        head = view.read_at(pos, 30)
        if len(head) < 30 or head[:4] != b"PK\x03\x04":
            break
        try:
            (
                _sig,
                version,
                flags,
                method,
                _mtime,
                _mdate,
                _crc,
                csize,
                _usize,
                name_len,
                extra_len,
            ) = struct.unpack("<4sHHHHHIIIHH", head)
        except struct.error:
            break
        if version < 10 or version > 63 or flags & 0xE000:
            break
        if method not in ZIP_SUPPORTED_METHODS or not (1 <= name_len <= 4096):
            break
        header_end = pos + 30 + name_len + extra_len
        if header_end > view.size:
            last = view.size
            break
        last = header_end
        if flags & 0x0800:
            raw_name = view.read_at(pos + 30, name_len)
            try:
                raw_name.decode("utf-8")
            except UnicodeDecodeError:
                break
        if flags & 0x08:
            # Data descriptor: the local header does not carry the compressed
            # size, so the next record cannot be located reliably.
            break
        data_end = header_end + csize
        if data_end > view.size:
            last = view.size
            break
        last = data_end
        if view.read_at(data_end, 4) == b"PK\x03\x04":
            pos = data_end
            continue
        break
    return last if last > start else None


def _file_chunks(handle: Any, size: int = COPY_CHUNK) -> Iterator[bytes]:
    while True:
        data = handle.read(size)
        if not data:
            break
        yield data


def _zip_entry_chunks(
    handle: Any, name: str, expected_size: int
) -> Iterator[bytes]:
    """Read a ZIP entry, converting codec errors into finding-level errors.

    Keeping this inside the generator means OutputWriter errors (disk full,
    limits) raised outside ``handle.read`` are not misclassified as corrupt
    ZIP data.
    """

    display = sanitize_text(name, 120)
    written = 0
    while True:
        try:
            data = handle.read(COPY_CHUNK)
        except lzma.LZMAError as exc:
            raise ExtractionError("ZIP entry %s LZMA error: %s" % (display, exc))
        except zlib.error as exc:
            raise ExtractionError("ZIP entry %s deflate error: %s" % (display, exc))
        except zipfile.BadZipFile as exc:
            message = str(exc)
            if "crc" in message.lower():
                raise ExtractionError("ZIP entry %s: %s" % (display, exc))
            raise TruncatedError("ZIP entry %s is truncated: %s" % (display, exc))
        except EOFError as exc:
            raise TruncatedError("ZIP entry %s is truncated: %s" % (display, exc))
        except NotImplementedError as exc:
            raise UnsupportedError("ZIP entry %s: %s" % (display, exc))
        except RuntimeError as exc:
            raise ExtractionError("ZIP entry %s: %s" % (display, exc))
        except OSError as exc:
            raise ExtractionError("ZIP entry %s decompression error: %s" % (display, exc))
        if not data:
            break
        written += len(data)
        if written > expected_size:
            raise ExtractionError(
                "ZIP entry %s produced more data than declared (%d > %d)"
                % (display, written, expected_size)
            )
        yield data
    if written != expected_size:
        raise ExtractionError(
            "ZIP entry %s size mismatch (%d != %d)" % (display, written, expected_size)
        )


def extract_zip(view: FileView, start: int, sink: FindingSink) -> None:
    res = sink.result
    bounds = find_zip_bounds(view, start)
    if bounds is None:
        raise TruncatedError(
            "ZIP end of central directory not found (truncated or no valid central directory)"
        )
    length = bounds.end - start
    res.compressed_size = length
    sliceio = SliceIO(view, start, length)
    try:
        archive = zipfile.ZipFile(sliceio, "r")
    except (zipfile.BadZipFile, OSError, ValueError, EOFError) as exc:
        raise ExtractionError("ZIP: %s" % exc)

    unsupported: List[str] = []
    with archive:
        for info in archive.infolist():
            name = info.filename
            mode = (info.external_attr >> 16) & 0xFFFF
            ftype = stat.S_IFMT(mode)
            is_dir = (
                info.is_dir()
                or ftype == stat.S_IFDIR
                or (ftype == 0 and bool(info.external_attr & 0x10))
            )
            parts = sanitize_archive_path(name)
            if is_dir:
                if not parts:
                    continue
                sink.warn_path_sanitized(name, parts)
                sink.ensure_dir(parts)
                continue
            if ftype == stat.S_IFLNK:
                res.skipped += 1
                res.warn("symlink skipped: %s" % sanitize_text(name, 160))
                continue
            if ftype not in (0, stat.S_IFREG):
                res.skipped += 1
                res.warn("special ZIP entry skipped: %s" % sanitize_text(name, 160))
                continue
            if info.flag_bits & 0x1:
                unsupported.append(sanitize_text(name, 120))
                res.skipped += 1
                res.warn("encrypted ZIP entry skipped: %s" % sanitize_text(name, 160))
                continue
            if info.compress_type not in ZIP_SUPPORTED_METHODS:
                unsupported.append(sanitize_text(name, 120))
                res.skipped += 1
                res.warn(
                    "unsupported ZIP compression method %d for %s"
                    % (info.compress_type, sanitize_text(name, 160))
                )
                continue
            if not parts:
                parts = ["unnamed"]
            sink.warn_path_sanitized(name, parts)
            try:
                source = archive.open(info, "r")
            except RuntimeError as exc:
                # Usually "File ... is encrypted" for a local-header flag.
                unsupported.append(sanitize_text(name, 120))
                res.skipped += 1
                res.warn(
                    "ZIP entry skipped: %s: %s"
                    % (sanitize_text(name, 120), sanitize_text(exc, 160))
                )
                continue
            except NotImplementedError as exc:
                unsupported.append(sanitize_text(name, 120))
                res.skipped += 1
                res.warn(
                    "unsupported ZIP entry %s: %s"
                    % (sanitize_text(name, 120), sanitize_text(exc, 160))
                )
                continue
            except (zipfile.BadZipFile, EOFError) as exc:
                message = str(exc)
                lowered = message.lower()
                if "truncated" in lowered or "unexpected end" in lowered:
                    raise TruncatedError(
                        "ZIP entry %s is truncated: %s"
                        % (sanitize_text(name, 120), message)
                    )
                raise ExtractionError(
                    "ZIP entry %s: %s" % (sanitize_text(name, 120), message)
                )
            except (lzma.LZMAError, zlib.error, OSError) as exc:
                raise ExtractionError(
                    "ZIP entry %s decompression error: %s"
                    % (sanitize_text(name, 120), exc)
                )
            except ValueError as exc:
                raise ExtractionError(
                    "ZIP entry %s: %s" % (sanitize_text(name, 120), exc)
                )
            with source:
                sink.write_file(
                    parts,
                    _zip_entry_chunks(source, name, info.file_size),
                )

    if unsupported:
        sample = ", ".join(unsupported[:3])
        more = "" if len(unsupported) <= 3 else " (+%d more)" % (len(unsupported) - 3)
        if res.artifacts or res.touched:
            res.status = STATUS_UNSUPPORTED
            res.reason = (
                "%d ZIP entries use unsupported features; other entries were extracted: %s%s"
                % (len(unsupported), sample, more)
            )
        else:
            res.status = STATUS_UNSUPPORTED
            res.reason = "ZIP entries use unsupported features: %s%s" % (sample, more)
        res.error_code = "unsupported_entries"


# ---------------------------------------------------------------------------
# TAR
# ---------------------------------------------------------------------------


def _walk_tar(view: FileView, start: int) -> Tuple[int, str, str, int]:
    """Return (logical_end, status, reason, cover_end).

    status is '', 'truncated' or 'error'. cover_end is the end of the range
    that is known to belong to complete members/end markers; it is used for
    candidate de-duplication and deliberately stops before an incomplete
    member's declared payload so valid containers after a fake huge size are
    not hidden.
    """

    pos = start
    zero_start = -1
    zero_run = 0
    while True:
        remaining = view.size - pos
        if remaining <= 0:
            if zero_run >= 2:
                return pos, "", "", pos
            cover = zero_start if zero_run == 1 else pos
            return (
                pos,
                "truncated",
                "tar archive has no complete end-of-archive marker",
                cover,
            )
        if remaining < 512:
            if zero_run >= 2:
                # End-of-archive markers were already complete; the short
                # trailing tail belongs to the outer file.
                return pos, "", "", pos
            tail = view.read_at(pos, remaining)
            if zero_run == 1 and tail.count(0) == len(tail):
                zero_run += 1
                pos += remaining
                return pos, "", "", pos
            cover = zero_start if zero_run == 1 else pos
            return pos, "truncated", "tar archive ends with a partial block", cover
        block = view.read_at(pos, 512)
        if block == ZERO_BLOCK:
            if zero_run == 0:
                zero_start = pos
            zero_run += 1
            pos += 512
            continue
        if zero_run > 0:
            if zero_run >= 2:
                # Trailing data after the end markers belongs to the outer file.
                end = zero_start + zero_run * 512
                return end, "", "", end
            return (
                zero_start,
                "truncated",
                "tar archive has only one zero end block",
                zero_start,
            )
        fields = _tar_header_fields(block)
        if fields is None:
            if pos == start:
                return pos, "error", "invalid tar header", start
            if block[257:262] == b"ustar":
                # Header magic is present, so this is a damaged header rather
                # than ordinary data after a tar without end markers.
                return (
                    pos,
                    "error",
                    "invalid tar header at archive offset %d" % (pos - start),
                    pos,
                )
            # No ustar magic: treat as non-tar data following the last complete
            # member (the archive simply lacks zero end blocks).
            return (
                pos,
                "truncated",
                "tar archive has no end-of-archive marker",
                pos,
            )
        size = fields["size"]
        padded = ((size + 511) // 512) * 512
        next_pos = pos + 512 + padded
        if next_pos > view.size or next_pos < pos:
            # Cover only the incomplete member's header, never its unverified
            # declared payload (which could otherwise hide following containers).
            return view.size, "truncated", "tar member data is truncated", pos + 512
        pos = next_pos


def extract_tar(view: FileView, start: int, sink: FindingSink) -> None:
    res = sink.result
    logical_end, walk_status, walk_reason, _cover_end = _walk_tar(view, start)
    if walk_status == "error":
        raise ExtractionError(walk_reason)
    length = logical_end - start
    if length <= 0:
        raise ExtractionError("tar archive is empty")
    res.compressed_size = length
    sliceio = SliceIO(view, start, length)
    try:
        archive = tarfile.open(fileobj=sliceio, mode="r:")
    except (tarfile.TarError, OSError, EOFError, ValueError) as exc:
        raise ExtractionError("tar: %s" % exc)

    try:
        with archive:
            for member in archive:
                name = member.name
                parts = sanitize_archive_path(name)
                if member.isdir():
                    if parts:
                        sink.warn_path_sanitized(name, parts)
                        sink.ensure_dir(parts)
                    continue
                if member.isreg():
                    if not parts:
                        parts = ["unnamed"]
                    sink.warn_path_sanitized(name, parts)
                    try:
                        source = archive.extractfile(member)
                    except (tarfile.TarError, OSError, EOFError) as exc:
                        raise TruncatedError(
                            "tar member %s cannot be read: %s"
                            % (sanitize_text(name, 120), exc)
                        )
                    if source is None:
                        res.skipped += 1
                        res.warn("tar entry has no readable data: %s" % sanitize_text(name, 160))
                        continue
                    with source:
                        artifact = sink.write_file(parts, _file_chunks(source))
                    if artifact.size != member.size:
                        raise TruncatedError(
                            "tar member %s is truncated (%d of %d bytes)"
                            % (sanitize_text(name, 120), artifact.size, member.size)
                        )
                    continue
                if member.issym() or member.islnk():
                    res.skipped += 1
                    kind = "symlink" if member.issym() else "hardlink"
                    res.warn(
                        "%s skipped: %s -> %s"
                        % (
                            kind,
                            sanitize_text(name, 120),
                            sanitize_text(member.linkname, 120),
                        )
                    )
                    continue
                res.skipped += 1
                res.warn(
                    "special tar entry skipped (type %r): %s"
                    % (member.type, sanitize_text(name, 160))
                )
    except tarfile.ReadError as exc:
        message = str(exc)
        lowered = message.lower()
        if walk_status == "truncated" or "unexpected end" in lowered or "truncated" in lowered:
            raise TruncatedError("tar: %s" % message)
        raise ExtractionError("tar: %s" % message)
    except tarfile.TarError as exc:
        if walk_status == "truncated":
            raise TruncatedError("tar: %s" % exc)
        raise ExtractionError("tar: %s" % exc)

    if walk_status == "truncated":
        raise TruncatedError(walk_reason)
