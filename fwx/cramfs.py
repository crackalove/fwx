"""CramFS reader/extractor (little-endian, zlib blocks)."""

from __future__ import annotations

import stat
import struct
import zlib
from collections import deque
from typing import Deque, Dict, Generator, List, Optional, Set, Tuple

from .fileview import FileView
from .safety import (
    ExtractionError,
    FindingSink,
    TruncatedError,
    sanitize_component,
    sanitize_text,
)

CRAMFS_MAGIC = 0x28CD3D45
CRAMFS_SIGNATURE = b"Compressed ROMFS"
CRAMFS_SUPER_SIZE = 76
CRAMFS_PAGE_SIZE = 4096
CRAMFS_UNCOMPRESSED = 1 << 31
CRAMFS_DIRECT_PTR = 1 << 30
CRAMFS_BLOCK_FLAGS = CRAMFS_UNCOMPRESSED | CRAMFS_DIRECT_PTR
CRAMFS_FLAG_FSID_VERSION_2 = 0x1
CRAMFS_FLAG_SHIFTED_ROOT_OFFSET = 0x400
CRAMFS_SUPPORTED_FLAGS = 0x0FFF
MAX_DIR_DEPTH = 128


def parse_cramfs_inode(raw: bytes) -> Dict[str, int]:
    if len(raw) < 12:
        raise ExtractionError("CramFS inode is truncated")
    w0, w1, w2 = struct.unpack("<III", raw[:12])
    return {
        "mode": w0 & 0xFFFF,
        "uid": w0 >> 16,
        "size": w1 & 0xFFFFFF,
        "gid": w1 >> 24,
        "namelen": w2 & 0x3F,
        "offset": w2 >> 6,
    }


def _zlib_block(raw: bytes, what: str) -> bytes:
    try:
        dec = zlib.decompressobj(15)
        out = dec.decompress(raw, CRAMFS_PAGE_SIZE + 1)
    except zlib.error as exc:
        raise ExtractionError("CramFS %s is corrupt: %s" % (what, exc))
    if len(out) > CRAMFS_PAGE_SIZE or not dec.eof or dec.unused_data or dec.unconsumed_tail:
        raise ExtractionError("CramFS %s has invalid decompressed size or trailing data" % what)
    return out


class CramFSReader:
    def __init__(self, view: FileView, base: int) -> None:
        self.view = view
        self.base = base
        self.avail = view.size - base
        if self.avail < CRAMFS_SUPER_SIZE:
            raise TruncatedError("CramFS superblock truncated")
        head = view.read_at(base, CRAMFS_SUPER_SIZE)
        (
            magic,
            size_field,
            flags,
            _future,
        ) = struct.unpack_from("<IIII", head, 0)
        if magic != CRAMFS_MAGIC or head[16:32] != CRAMFS_SIGNATURE:
            raise ExtractionError("CramFS superblock magic/signature mismatch")
        if flags & ~CRAMFS_SUPPORTED_FLAGS:
            raise ExtractionError("CramFS uses unknown feature flags 0x%x" % flags)
        self.flags = flags
        self.fsid_v2 = bool(flags & CRAMFS_FLAG_FSID_VERSION_2)
        self.root_offset_field = bool(flags & CRAMFS_FLAG_SHIFTED_ROOT_OFFSET)
        self.root = parse_cramfs_inode(head[64:76])
        if not stat.S_ISDIR(self.root["mode"]):
            raise ExtractionError("CramFS root inode is not a directory")
        if self.fsid_v2:
            if size_field < CRAMFS_SUPER_SIZE:
                raise ExtractionError("CramFS size field is too small")
            if size_field > self.avail:
                raise TruncatedError(
                    "CramFS image truncated (%d of %d bytes available)"
                    % (self.avail, size_field)
                )
            self.image_size: Optional[int] = size_field
            self.limit = size_field
        else:
            self.image_size = None
            self.limit = min(self.avail, 1 << 28)
        self.root_dir_offset = self.root["offset"] << 2
        if not self.root_offset_field and self.root_dir_offset not in (0, 76, 512 + 76):
            raise ExtractionError("CramFS unexpected root directory offset")
        if self.root_dir_offset:
            if self.root_dir_offset < CRAMFS_SUPER_SIZE and self.root_dir_offset not in (0,):
                raise ExtractionError("CramFS root directory overlaps the superblock")
            if self.root_dir_offset > self.limit:
                raise ExtractionError("CramFS root directory starts outside the image")

    def _read(self, offset: int, length: int, what: str) -> bytes:
        if offset < 0 or length < 0 or offset + length > self.limit:
            raise ExtractionError("CramFS %s is outside the image" % what)
        data = self.view.read_at(self.base + offset, length)
        if len(data) != length:
            raise TruncatedError("CramFS %s is truncated" % what)
        return data

    def _u16(self, offset: int, what: str) -> int:
        return struct.unpack("<H", self._read(offset, 2, what))[0]

    def file_chunks(
        self, inode: Dict[str, int]
    ) -> Generator[bytes, None, None]:
        size = inode["size"]
        if size == 0:
            return
        table_start = inode["offset"] << 2
        if table_start < CRAMFS_SUPER_SIZE:
            raise ExtractionError("CramFS block table overlaps the superblock")
        nblocks = (size + CRAMFS_PAGE_SIZE - 1) // CRAMFS_PAGE_SIZE
        table_len = nblocks * 4
        if table_start + table_len > self.limit:
            raise ExtractionError("CramFS block pointer table is outside the image")
        table_raw = self._read(table_start, table_len, "block pointer table")
        table = struct.unpack("<%dI" % nblocks, table_raw)
        remaining_total = size
        for index in range(nblocks):
            ptr = table[index]
            uncompressed = bool(ptr & CRAMFS_UNCOMPRESSED)
            direct = bool(ptr & CRAMFS_DIRECT_PTR)
            value = ptr & ~CRAMFS_BLOCK_FLAGS
            remaining = min(CRAMFS_PAGE_SIZE, remaining_total)
            if direct:
                block_start = value << 2
                if uncompressed:
                    block_len = CRAMFS_PAGE_SIZE if index < nblocks - 1 else remaining
                    page = self._read(block_start, block_len, "direct block")
                else:
                    block_len = self._u16(block_start, "direct block length")
                    raw = self._read(block_start + 2, block_len, "direct block")
                    page = _zlib_block(raw, "direct block")
            else:
                if index == 0:
                    block_start = table_start + table_len
                else:
                    prev = table[index - 1]
                    if prev & CRAMFS_DIRECT_PTR:
                        prev_value = prev & ~CRAMFS_BLOCK_FLAGS
                        block_start = prev_value << 2
                        if prev & CRAMFS_UNCOMPRESSED:
                            block_start += CRAMFS_PAGE_SIZE
                        else:
                            prev_len = self._u16(block_start, "direct block length")
                            block_start += 2 + prev_len
                    else:
                        block_start = prev & ~CRAMFS_BLOCK_FLAGS
                block_end = value
                if block_end < block_start:
                    raise ExtractionError("CramFS block pointer goes backwards")
                block_len = block_end - block_start
                if block_len == 0:
                    page = b""  # hole: zero-filled page
                elif block_len > 2 * CRAMFS_PAGE_SIZE or (
                    uncompressed and block_len > CRAMFS_PAGE_SIZE
                ):
                    raise ExtractionError("CramFS data block is too large (%d)" % block_len)
                else:
                    raw = self._read(block_start, block_len, "data block")
                    if uncompressed:
                        page = raw
                    else:
                        page = _zlib_block(raw, "data block")
            if len(page) > CRAMFS_PAGE_SIZE:
                raise ExtractionError("CramFS block decompressed beyond one page")
            if len(page) < remaining:
                page = page + b"\x00" * (remaining - len(page))
            else:
                page = page[:remaining]
            yield page
            remaining_total -= remaining


def extract_cramfs(view: FileView, start: int, sink: FindingSink) -> None:
    res = sink.result
    reader = CramFSReader(view, start)
    res.compressed_size = reader.image_size
    root = reader.root
    if reader.root_dir_offset == 0:
        # Kernel treats root offset zero as an empty filesystem.
        res.warn("CramFS root directory offset is zero (empty filesystem)")
        return

    limits = sink.budget.limits
    entry_limit = min(1_000_000, max(1024, limits.max_files * 4))
    seen_entries = 0
    failed = 0
    visited_dirs: Set[Tuple[int, int]] = set()
    queue: Deque[Tuple[Dict[str, int], List[str], int]] = deque()
    queue.append((root, [], 0))

    while queue:
        directory, dir_parts, depth = queue.popleft()
        dir_start = directory["offset"] << 2
        dir_size = directory["size"]
        dir_end = dir_start + dir_size
        if dir_size == 0:
            continue
        if dir_start < CRAMFS_SUPER_SIZE or dir_end > reader.limit:
            res.status = "error"
            res.error_code = "corrupt_directory"
            res.reason = "CramFS directory lies outside the image"
            return
        visited_dirs.add((dir_start, dir_size))
        pos = dir_start
        while pos < dir_end:
            if pos + 12 > dir_end:
                res.status = "error"
                res.error_code = "corrupt_directory"
                res.reason = "CramFS directory entry header is truncated"
                return
            raw_inode = reader._read(pos, 12, "directory inode")
            pos += 12
            de = parse_cramfs_inode(raw_inode)
            name_len = de["namelen"] << 2
            if name_len == 0:
                res.status = "error"
                res.error_code = "corrupt_directory"
                res.reason = "CramFS directory entry has zero name length"
                return
            if pos + name_len > dir_end:
                res.status = "error"
                res.error_code = "corrupt_directory"
                res.reason = "CramFS directory entry name is truncated"
                return
            raw_name = reader._read(pos, name_len, "directory name")
            pos += name_len
            trimmed = raw_name.rstrip(b"\x00")
            raw_name_text = trimmed.decode("utf-8", "replace")
            display_name = sanitize_component(raw_name_text)
            if display_name != raw_name_text:
                res.warn(
                    "unsafe name sanitized: %s -> %s"
                    % (sanitize_text(raw_name_text, 120), display_name)
                )
            seen_entries += 1
            if seen_entries > entry_limit:
                raise ExtractionError("CramFS directory entry limit exceeded")
            path_display = "/".join(dir_parts + [display_name])
            file_type = stat.S_IFMT(de["mode"])
            if file_type == stat.S_IFDIR:
                if depth + 1 > MAX_DIR_DEPTH:
                    raise ExtractionError("CramFS directory nesting is too deep")
                child_start = de["offset"] << 2
                child_key = (child_start, de["size"])
                if child_key in visited_dirs:
                    res.skipped += 1
                    res.warn("CramFS directory cycle/duplicate skipped: %s" % sanitize_text(path_display, 160))
                    continue
                if de["size"] and (
                    child_start < CRAMFS_SUPER_SIZE or child_start + de["size"] > reader.limit
                ):
                    failed += 1
                    res.skipped += 1
                    res.warn("CramFS directory outside image skipped: %s" % sanitize_text(path_display, 160))
                    continue
                visited_dirs.add(child_key)
                actual_parts = sink.ensure_dir(dir_parts + [display_name])
                queue.append((de, actual_parts, depth + 1))
                continue
            if file_type == stat.S_IFREG:
                sink.budget.precheck_size(de["size"])
                try:
                    artifact = sink.write_file(
                        dir_parts + [display_name],
                        reader.file_chunks(de),
                    )
                except (ExtractionError, TruncatedError) as exc:
                    failed += 1
                    res.skipped += 1
                    res.warn(
                        "file %s failed: %s"
                        % (sanitize_text(path_display, 160), sanitize_text(exc, 200))
                    )
                    continue
                if artifact.size != de["size"]:
                    failed += 1
                    res.skipped += 1
                    res.warn(
                        "file %s size mismatch (%d != %d)"
                        % (sanitize_text(path_display, 160), artifact.size, de["size"])
                    )
                continue
            if file_type == stat.S_IFLNK:
                res.skipped += 1
                res.warn("symlink skipped: %s" % sanitize_text(path_display, 160))
                continue
            res.skipped += 1
            res.warn("special entry skipped: %s" % sanitize_text(path_display, 160))

    if failed and res.status == "extracted":
        res.status = "error"
        res.error_code = "entry_errors"
        res.reason = "%d CramFS entries could not be extracted; see warnings" % failed
