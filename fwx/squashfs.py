"""SquashFS v4 reader/extractor (little- and big-endian, gzip and xz).

Implements superblock parsing, metadata blocks, inode and directory tables,
fragment tail lookup, data blocks and directory traversal.  Other
compression ids (lzma/lzo/lz4/zstd) raise UnsupportedError.
"""

from __future__ import annotations

import lzma
import struct
import zlib
from collections import OrderedDict, deque
from dataclasses import dataclass
from typing import Deque, Dict, Generator, List, Set, Tuple

from .fileview import FileView
from .safety import (
    ExtractionError,
    FindingSink,
    TruncatedError,
    UnsupportedError,
    sanitize_component,
    sanitize_text,
)
from .signatures import SQUASHFS_COMPRESSION

SQUASHFS_MAGIC_LE = b"hsqs"
SQUASHFS_MAGIC_BE = b"sqsh"
SQUASHFS_METADATA_SIZE = 8192
SQUASHFS_INVALID_FRAG = 0xFFFFFFFF
SQUASHFS_SUPPORTED = {1: "gzip", 4: "xz"}
SQUASHFS_XZ_MEMLIMIT = 256 * 1024 * 1024
MAX_DIR_DEPTH = 128
META_CACHE_BLOCKS = 256
FRAG_CACHE_BLOCKS = 8

INODE_DIR = 1
INODE_REG = 2
INODE_SYMLINK = 3
INODE_LDIR = 8
INODE_LREG = 9
INODE_LSYMLINK = 10
SYMLINK_TYPES = (INODE_SYMLINK, INODE_LSYMLINK)
SPECIAL_TYPES = (4, 5, 6, 7, 11, 12, 13, 14)


@dataclass
class Superblock:
    endian: str
    inodes: int
    block_size: int
    fragments: int
    compression: int
    block_log: int
    flags: int
    no_ids: int
    root_inode: int
    bytes_used: int
    id_table_start: int
    xattr_id_table_start: int
    inode_table_start: int
    directory_table_start: int
    fragment_table_start: int
    lookup_table_start: int


def parse_superblock(view: FileView, base: int) -> Superblock:
    avail = view.size - base
    magic = view.read_at(base, 4)
    if magic == SQUASHFS_MAGIC_LE:
        endian = "<"
    elif magic == SQUASHFS_MAGIC_BE:
        endian = ">"
    else:
        raise ExtractionError("SquashFS magic mismatch")
    if avail < 96:
        raise TruncatedError("SquashFS superblock truncated")
    head = view.read_at(base, 96)
    (
        _magic,
        inodes,
        _mkfs_time,
        block_size,
        fragments,
        compression,
        block_log,
        flags,
        no_ids,
        major,
        minor,
        root_inode,
        bytes_used,
        id_table_start,
        xattr_id_table_start,
        inode_table_start,
        directory_table_start,
        fragment_table_start,
        lookup_table_start,
    ) = struct.unpack(endian + "4sIIIIHHHHHHQQQQQQQQ", head)
    if major != 4 or minor != 0:
        raise UnsupportedError("SquashFS %d.%d is not supported (only 4.0)" % (major, minor))
    if block_log < 12 or block_log > 20 or block_size != (1 << block_log):
        raise ExtractionError("SquashFS invalid block size/log")
    if bytes_used < 96 or bytes_used > avail:
        raise TruncatedError(
            "SquashFS image truncated (%d of %d bytes available)" % (avail, bytes_used)
        )
    if not (96 <= inode_table_start < directory_table_start < bytes_used):
        raise ExtractionError("SquashFS table layout is invalid")
    if (root_inode & 0xFFFF) > SQUASHFS_METADATA_SIZE:
        raise ExtractionError("SquashFS root inode offset is invalid")
    root_rel = (root_inode >> 16) & 0xFFFFFFFFFFFF
    if inode_table_start + root_rel >= directory_table_start:
        raise ExtractionError("SquashFS root inode is outside the inode table")
    if compression not in SQUASHFS_COMPRESSION:
        raise UnsupportedError("SquashFS compression id %d is unknown" % compression)
    return Superblock(
        endian=endian,
        inodes=inodes,
        block_size=block_size,
        fragments=fragments,
        compression=compression,
        block_log=block_log,
        flags=flags,
        no_ids=no_ids,
        root_inode=root_inode,
        bytes_used=bytes_used,
        id_table_start=id_table_start,
        xattr_id_table_start=xattr_id_table_start,
        inode_table_start=inode_table_start,
        directory_table_start=directory_table_start,
        fragment_table_start=fragment_table_start,
        lookup_table_start=lookup_table_start,
    )


@dataclass
class _MetaBlock:
    data: bytes
    disk_size: int


class _MetadataReader:
    """Reads and decompresses metadata blocks at image-relative offsets."""

    def __init__(
        self,
        view: FileView,
        base: int,
        sb: Superblock,
        limit: int,
    ) -> None:
        self.view = view
        self.base = base
        self.sb = sb
        self.limit = limit  # exclusive image-relative byte offset
        self._cache: "OrderedDict[int, _MetaBlock]" = OrderedDict()

    def block(self, abs_offset: int) -> _MetaBlock:
        cached = self._cache.get(abs_offset)
        if cached is not None:
            self._cache.move_to_end(abs_offset)
            return cached
        if abs_offset < 0 or abs_offset + 2 > self.limit:
            raise ExtractionError("SquashFS metadata block offset is out of bounds")
        header = self.view.read_at(self.base + abs_offset, 2)
        if len(header) < 2:
            raise TruncatedError("SquashFS metadata block header is truncated")
        raw_header = struct.unpack(self.sb.endian + "H", header)[0]
        disk_size = raw_header & 0x7FFF
        uncompressed = bool(raw_header & 0x8000)
        if disk_size < 1 or disk_size > SQUASHFS_METADATA_SIZE:
            raise ExtractionError("SquashFS metadata block has invalid size %d" % disk_size)
        if abs_offset + 2 + disk_size > self.limit:
            raise ExtractionError("SquashFS metadata block crosses table boundary")
        raw = self.view.read_at(self.base + abs_offset + 2, disk_size)
        if len(raw) != disk_size:
            raise TruncatedError("SquashFS metadata block is truncated")
        if uncompressed:
            data = raw
        else:
            data = _decompress_block(
                raw, SQUASHFS_METADATA_SIZE, self.sb.compression, "metadata"
            )
        if not data or len(data) > SQUASHFS_METADATA_SIZE:
            raise ExtractionError("SquashFS metadata block decompressed to invalid size")
        entry = _MetaBlock(data=data, disk_size=disk_size)
        self._cache[abs_offset] = entry
        if len(self._cache) > META_CACHE_BLOCKS:
            self._cache.popitem(last=False)
        return entry

    def cursor(self, block_abs: int, offset: int) -> "_MetadataCursor":
        return _MetadataCursor(self, block_abs, offset)


class _MetadataCursor:
    """Sequential reader across chained metadata blocks."""

    def __init__(self, reader: _MetadataReader, block_abs: int, offset: int) -> None:
        self.reader = reader
        self.block_abs = block_abs
        self.offset = offset

    def copy(self) -> "_MetadataCursor":
        return _MetadataCursor(self.reader, self.block_abs, self.offset)

    def read(self, count: int) -> bytes:
        if count < 0:
            raise ExtractionError("negative SquashFS metadata read")
        out = bytearray()
        remaining = count
        guard = 0
        while remaining > 0:
            block = self.reader.block(self.block_abs)
            data = block.data
            if self.offset > len(data):
                raise ExtractionError("SquashFS metadata offset is past block end")
            available = len(data) - self.offset
            if available == 0:
                self.block_abs += 2 + block.disk_size
                self.offset = 0
                guard += 1
                if guard > 512:
                    raise ExtractionError("SquashFS metadata chain is too long")
                continue
            take = min(available, remaining)
            out += data[self.offset : self.offset + take]
            self.offset += take
            remaining -= take
            if remaining > 0 and self.offset == len(data):
                self.block_abs += 2 + block.disk_size
                self.offset = 0
                guard += 1
                if guard > 512:
                    raise ExtractionError("SquashFS metadata chain is too long")
        return bytes(out)


def _decompress_block(
    raw: bytes, max_out: int, compression: int, what: str
) -> bytes:
    """Decompress exactly one SquashFS block, bounded to max_out+1 bytes."""

    if compression == 1:
        try:
            dec = zlib.decompressobj(15)
            out = dec.decompress(raw, max_out + 1)
        except zlib.error as exc:
            raise ExtractionError("SquashFS gzip %s block is corrupt: %s" % (what, exc))
        if len(out) > max_out or not dec.eof or dec.unused_data or dec.unconsumed_tail:
            raise ExtractionError("SquashFS gzip %s block has invalid size or trailing data" % what)
        return out
    if compression == 4:
        try:
            dec = lzma.LZMADecompressor(
                format=lzma.FORMAT_XZ, memlimit=SQUASHFS_XZ_MEMLIMIT
            )
            out = dec.decompress(raw, max_out + 1)
        except (lzma.LZMAError, MemoryError, EOFError, ValueError) as exc:
            raise ExtractionError("SquashFS xz %s block is corrupt: %s" % (what, exc))
        if len(out) > max_out or not dec.eof or dec.unused_data:
            raise ExtractionError("SquashFS xz %s block has invalid size or trailing data" % what)
        return out
    raise ExtractionError("SquashFS compression id %d cannot be decoded" % compression)


@dataclass
class _Inode:
    inode_type: int
    kind: str  # dir | reg | symlink | special
    mode: int
    file_size: int = 0
    start_block: int = 0
    fragment: int = SQUASHFS_INVALID_FRAG
    frag_offset: int = 0
    block_count: int = 0
    block_list: Optional[_MetadataCursor] = None
    dir_offset: int = 0


class SquashFSReader:
    def __init__(self, view: FileView, base: int) -> None:
        self.view = view
        self.base = base
        self.sb = parse_superblock(view, base)
        sb = self.sb
        if sb.compression not in SQUASHFS_SUPPORTED:
            name = SQUASHFS_COMPRESSION.get(sb.compression, str(sb.compression))
            raise UnsupportedError(
                "SquashFS compression '%s' (id %d) is not supported by Python stdlib"
                % (name, sb.compression)
            )
        if sb.id_table_start > sb.bytes_used:
            raise ExtractionError("SquashFS id table offset is out of bounds")
        if sb.fragments > 0:
            if sb.fragment_table_start == 0xFFFFFFFFFFFFFFFF:
                raise ExtractionError("SquashFS fragment table offset is missing")
            if sb.fragment_table_start + 8 > sb.bytes_used:
                raise ExtractionError("SquashFS fragment table is out of bounds")
            frag_limit = sb.fragment_table_start
        else:
            frag_limit = sb.bytes_used
        self.inode_reader = _MetadataReader(
            view, base, sb, limit=sb.directory_table_start
        )
        self.dir_reader = _MetadataReader(view, base, sb, limit=sb.bytes_used)
        self.frag_reader = _MetadataReader(view, base, sb, limit=frag_limit)
        self._frag_cache: "OrderedDict[int, bytes]" = OrderedDict()

    # -- metadata structures -------------------------------------------------

    def read_inode(self, ref: int) -> _Inode:
        sb = self.sb
        e = sb.endian
        rel_block = (ref >> 16) & 0xFFFFFFFFFFFF
        offset = ref & 0xFFFF
        if offset > SQUASHFS_METADATA_SIZE:
            raise ExtractionError("SquashFS inode offset is out of range")
        abs_block = sb.inode_table_start + rel_block
        if abs_block >= sb.directory_table_start:
            raise ExtractionError("SquashFS inode reference is outside the inode table")
        cursor = self.inode_reader.cursor(abs_block, offset)
        base = cursor.read(16)
        inode_type, mode, _uid, _gid, _mtime, inode_number = struct.unpack(
            e + "HHHHII", base
        )
        if inode_number == 0:
            raise ExtractionError("SquashFS inode has number zero")
        if inode_type in (INODE_REG, INODE_LREG):
            if inode_type == INODE_REG:
                start_block, fragment, frag_offset, file_size = struct.unpack(
                    e + "IIII", cursor.read(16)
                )
            else:
                (
                    start_block,
                    file_size,
                    _sparse,
                    _nlink,
                    fragment,
                    frag_offset,
                    _xattr,
                ) = struct.unpack(e + "QQQIIII", cursor.read(40))
            if file_size > (1 << 62):
                raise ExtractionError("SquashFS file size is implausibly large")
            if fragment != SQUASHFS_INVALID_FRAG:
                if fragment >= sb.fragments:
                    raise ExtractionError("SquashFS fragment index is out of range")
                if file_size == 0 or file_size % sb.block_size == 0:
                    raise ExtractionError(
                        "SquashFS file has a fragment but no tail bytes"
                    )
                block_count = file_size // sb.block_size
            else:
                block_count = (file_size + sb.block_size - 1) // sb.block_size
            return _Inode(
                inode_type=inode_type,
                kind="reg",
                mode=mode,
                file_size=file_size,
                start_block=start_block,
                fragment=fragment,
                frag_offset=frag_offset,
                block_count=block_count,
                block_list=cursor.copy(),
            )
        if inode_type in (INODE_DIR, INODE_LDIR):
            if inode_type == INODE_DIR:
                start_block, _nlink, file_size16, dir_offset, _parent = struct.unpack(
                    e + "IIHHI", cursor.read(16)
                )
                file_size = file_size16
            else:
                (
                    _nlink,
                    file_size,
                    start_block,
                    _parent,
                    _i_count,
                    dir_offset,
                    _xattr,
                ) = struct.unpack(e + "IIIIHHI", cursor.read(24))
            if file_size < 3:
                raise ExtractionError("SquashFS directory size is smaller than 3")
            return _Inode(
                inode_type=inode_type,
                kind="dir",
                mode=mode,
                file_size=file_size,
                start_block=start_block,
                dir_offset=dir_offset,
            )
        if inode_type in SYMLINK_TYPES:
            return _Inode(inode_type=inode_type, kind="symlink", mode=mode)
        if inode_type in SPECIAL_TYPES:
            return _Inode(inode_type=inode_type, kind="special", mode=mode)
        raise ExtractionError("SquashFS inode type %d is unknown" % inode_type)

    def read_directory(self, inode: _Inode) -> List[Tuple[str, int, int, int]]:
        """Return entries as (name, type, ref, inode_number)."""

        sb = self.sb
        e = sb.endian
        remaining = inode.file_size - 3
        abs_block = sb.directory_table_start + inode.start_block
        if abs_block >= sb.bytes_used:
            raise ExtractionError("SquashFS directory start is out of bounds")
        cursor = self.dir_reader.cursor(abs_block, inode.dir_offset)
        entries: List[Tuple[str, int, int, int]] = []
        while remaining > 0:
            if remaining < 12:
                raise ExtractionError("SquashFS directory header is truncated")
            count, start_block, base_inode = struct.unpack(e + "III", cursor.read(12))
            remaining -= 12
            dir_count = count + 1
            if dir_count > 256:
                raise ExtractionError("SquashFS directory header count exceeds 256")
            for _ in range(dir_count):
                if remaining < 8:
                    raise ExtractionError("SquashFS directory entry is truncated")
                offset, ino_delta, entry_type, name_size = struct.unpack(
                    e + "HHHH", cursor.read(8)
                )
                remaining -= 8
                if name_size > 255:
                    raise ExtractionError("SquashFS directory name is too long")
                length = name_size + 1
                if remaining < length:
                    raise ExtractionError("SquashFS directory name is truncated")
                raw_name = cursor.read(length)
                remaining -= length
                if entry_type < 1 or entry_type > 7:
                    raise ExtractionError(
                        "SquashFS directory entry type %d is invalid" % entry_type
                    )
                delta = ino_delta - 0x10000 if ino_delta >= 0x8000 else ino_delta
                inode_number = (base_inode + delta) & 0xFFFFFFFF
                ref = ((start_block & 0xFFFFFFFF) << 16) | offset
                name = raw_name.decode("utf-8", "replace")
                entries.append((name, entry_type, ref, inode_number))
        return entries

    # -- file data ----------------------------------------------------------

    def _read_data_area(self, start: int, size: int, what: str) -> bytes:
        sb = self.sb
        if start < 96 or size < 0 or start + size > sb.inode_table_start:
            raise ExtractionError("SquashFS %s is outside the data area" % what)
        data = self.view.read_at(self.base + start, size)
        if len(data) != size:
            raise TruncatedError("SquashFS %s is truncated" % what)
        return data

    def _fragment_block(self, index: int) -> bytes:
        sb = self.sb
        e = sb.endian
        cached = self._frag_cache.get(index)
        if cached is not None:
            self._frag_cache.move_to_end(index)
            return cached
        if index >= sb.fragments:
            raise ExtractionError("SquashFS fragment index %d is out of range" % index)
        if sb.fragments == 0:
            raise ExtractionError("SquashFS references a fragment but has none")
        entry_group = index // 512
        entry_off = (index % 512) * 16
        index_pos = sb.fragment_table_start + entry_group * 8
        if index_pos + 8 > sb.bytes_used or index_pos + 8 > sb.id_table_start:
            raise ExtractionError("SquashFS fragment table index is out of bounds")
        raw_ptr = self.view.read_at(self.base + index_pos, 8)
        if len(raw_ptr) < 8:
            raise TruncatedError("SquashFS fragment table index is truncated")
        block_abs = struct.unpack(e + "Q", raw_ptr)[0]
        if block_abs >= sb.fragment_table_start or block_abs >= sb.bytes_used:
            raise ExtractionError("SquashFS fragment metadata block pointer is invalid")
        cursor = self.frag_reader.cursor(block_abs, entry_off)
        entry = cursor.read(16)
        start_block, size_raw, _unused = struct.unpack(e + "QII", entry)
        if size_raw & 0xFE000000:
            raise ExtractionError("SquashFS fragment block size has invalid flags")
        uncompressed = bool(size_raw & 0x01000000)
        disk_size = size_raw & 0x00FFFFFF
        if disk_size < 1 or disk_size > sb.block_size:
            raise ExtractionError("SquashFS fragment block has invalid size")
        blob = self._read_data_area(start_block, disk_size, "fragment block")
        if uncompressed:
            data = blob
        else:
            data = _decompress_block(blob, sb.block_size, sb.compression, "fragment")
        if not data or len(data) > sb.block_size:
            raise ExtractionError("SquashFS fragment block decompressed to invalid size")
        self._frag_cache[index] = data
        if len(self._frag_cache) > FRAG_CACHE_BLOCKS:
            self._frag_cache.popitem(last=False)
        return data

    def file_chunks(
        self, inode: _Inode, sink: FindingSink
    ) -> Generator[bytes, None, None]:
        sb = self.sb
        e = sb.endian
        block_size = sb.block_size
        block_list = inode.block_list
        if block_list is None:
            raise ExtractionError("SquashFS regular inode has no block list")
        cursor = block_list.copy()
        data_pos = inode.start_block
        remaining = inode.file_size
        for _ in range(inode.block_count):
            raw_size = struct.unpack(e + "I", cursor.read(4))[0]
            if raw_size & 0xFE000000:
                raise ExtractionError("SquashFS data block size has invalid flags")
            uncompressed = bool(raw_size & 0x01000000)
            disk_size = raw_size & 0x00FFFFFF
            expected = block_size if remaining > block_size else remaining
            if expected <= 0:
                raise ExtractionError("SquashFS block list is longer than the file")
            if raw_size == 0:
                # Sparse block: logical zeros, no on-disk bytes.
                yield b"\x00" * expected
                remaining -= expected
                continue
            if disk_size < 1 or disk_size > block_size:
                raise ExtractionError("SquashFS data block has invalid size")
            blob = self._read_data_area(data_pos, disk_size, "data block")
            data_pos += disk_size
            if uncompressed:
                out = blob
            else:
                out = _decompress_block(blob, block_size, sb.compression, "data")
            if len(out) != expected:
                raise ExtractionError(
                    "SquashFS data block decompressed to %d bytes, expected %d"
                    % (len(out), expected)
                )
            yield out
            remaining -= expected

        if inode.fragment != SQUASHFS_INVALID_FRAG:
            tail = remaining
            if tail <= 0:
                raise ExtractionError("SquashFS fragment tail is missing")
            frag = self._fragment_block(inode.fragment)
            if inode.frag_offset + tail > len(frag) or inode.frag_offset + tail > block_size:
                raise ExtractionError("SquashFS fragment tail is out of bounds")
            yield frag[inode.frag_offset : inode.frag_offset + tail]
            remaining = 0
        if remaining != 0:
            raise ExtractionError("SquashFS file size mismatch while reading data")


# ---------------------------------------------------------------------------
# Public extraction entry point
# ---------------------------------------------------------------------------


def extract_squashfs(view: FileView, start: int, sink: FindingSink) -> None:
    res = sink.result
    reader = SquashFSReader(view, start)
    res.compressed_size = reader.sb.bytes_used
    sb = reader.sb
    failed = 0
    root_ref = sb.root_inode
    root_inode = reader.read_inode(root_ref)
    if root_inode.kind != "dir":
        raise ExtractionError("SquashFS root inode is not a directory")

    limits = sink.budget.limits
    entry_limit = min(1_000_000, max(1024, limits.max_files * 4))
    seen_entries = 0
    visited_dirs: Set[int] = {root_ref}
    queue: Deque[Tuple[_Inode, List[str], int]] = deque()
    queue.append((root_inode, [], 0))

    while queue:
        directory, dir_parts, depth = queue.popleft()
        try:
            entries = reader.read_directory(directory)
        except (ExtractionError, TruncatedError) as exc:
            # Some files may already have been written; mark partial and
            # report the directory error honestly.
            res.status = "error"
            res.reason = sanitize_text(str(exc), 300)
            res.error_code = "corrupt_directory"
            return
        for raw_name, entry_type, ref, _ino in entries:
            seen_entries += 1
            if seen_entries > entry_limit:
                raise ExtractionError("SquashFS directory entry limit exceeded")
            display_name = sanitize_component(raw_name)
            if display_name != raw_name:
                res.warn(
                    "unsafe name sanitized: %s -> %s"
                    % (sanitize_text(raw_name, 120), display_name)
                )
            path_display = "/".join(dir_parts + [display_name])
            if entry_type == 1:
                if depth + 1 > MAX_DIR_DEPTH:
                    raise ExtractionError("SquashFS directory nesting is too deep")
                if ref in visited_dirs:
                    res.skipped += 1
                    res.warn("directory cycle/duplicate skipped: %s" % sanitize_text(path_display, 160))
                    continue
                try:
                    child = reader.read_inode(ref)
                except (ExtractionError, TruncatedError) as exc:
                    failed += 1
                    res.warn("unreadable directory %s skipped: %s" % (sanitize_text(path_display, 160), sanitize_text(exc, 160)))
                    res.skipped += 1
                    continue
                if child.kind != "dir":
                    # Directory entry type lied; follow the inode's real type.
                    entry_type = 2 if child.kind == "reg" else 0
                else:
                    visited_dirs.add(ref)
                    actual_parts = sink.ensure_dir(dir_parts + [display_name])
                    queue.append((child, actual_parts, depth + 1))
                    continue
            if entry_type == 2:
                try:
                    child = reader.read_inode(ref)
                except (ExtractionError, TruncatedError) as exc:
                    failed += 1
                    res.warn("unreadable file %s skipped: %s" % (sanitize_text(path_display, 160), sanitize_text(exc, 160)))
                    res.skipped += 1
                    continue
                if child.kind != "reg":
                    res.skipped += 1
                    res.warn("non-regular inode skipped: %s" % sanitize_text(path_display, 160))
                    continue
                sink.budget.precheck_size(child.file_size)
                chunks = reader.file_chunks(child, sink)
                try:
                    artifact = sink.write_file(dir_parts + [display_name], chunks)
                except (ExtractionError, TruncatedError) as exc:
                    failed += 1
                    res.warn(
                        "file %s failed: %s"
                        % (sanitize_text(path_display, 160), sanitize_text(exc, 200))
                    )
                    res.skipped += 1
                    continue
                if artifact.size != child.file_size:
                    failed += 1
                    res.warn(
                        "file %s size mismatch (%d != %d)"
                        % (sanitize_text(path_display, 160), artifact.size, child.file_size)
                    )
                continue
            # Symlinks, devices, fifos and sockets are never materialised.
            kind = {3: "symlink", 4: "block device", 5: "char device", 6: "fifo", 7: "socket"}.get(entry_type, "special")
            res.skipped += 1
            res.warn("%s skipped: %s" % (kind, sanitize_text(path_display, 160)))

    if failed and res.status == "extracted":
        res.status = "error"
        res.error_code = "entry_errors"
        res.reason = "%d SquashFS entries could not be extracted; see warnings" % failed
