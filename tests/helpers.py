"""Programmatic builders for every test container.

No third-party binaries and no checked-in binary fixtures: everything is built
from bytes at test time. SquashFS and CramFS builders follow the on-disk
layouts from the Linux kernel headers (squashfs_fs.h, cramfs_fs.h).
"""

from __future__ import annotations

import bz2
import gzip
import hashlib
import io
import lzma
import stat
import struct
import tarfile
import zipfile
import zlib
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

# ---------------------------------------------------------------------------
# Streams
# ---------------------------------------------------------------------------


def pseudo_random(length: int, seed: bytes = b"fwx-seed") -> bytes:
    """Deterministic incompressible-ish bytes (hash counter mode)."""

    out = bytearray()
    counter = 0
    while len(out) < length:
        out += hashlib.sha256(seed + counter.to_bytes(8, "little")).digest()
        counter += 1
    return bytes(out[:length])


def make_gzip(
    data: bytes,
    *,
    name: Optional[str] = None,
    comment: Optional[str] = None,
    extra: Optional[bytes] = None,
    mtime: int = 0,
    level: int = 9,
    hcrc: bool = False,
) -> bytes:
    """Build a gzip member with optional FEXTRA/FNAME/FCOMMENT/FHCRC."""

    flags = 0
    opt = bytearray()
    if extra is not None:
        flags |= 0x04
        opt += struct.pack("<H", len(extra)) + extra
    if name is not None:
        flags |= 0x08
        opt += name.encode("utf-8") + b"\x00"
    if comment is not None:
        flags |= 0x10
        opt += comment.encode("utf-8") + b"\x00"
    if hcrc:
        flags |= 0x02
    header = bytearray(b"\x1f\x8b\x08" + bytes((flags,)) + struct.pack("<I", mtime))
    header += b"\x00\xff"  # XFL=0, OS=255
    header += opt
    if hcrc:
        header += struct.pack("<H", zlib.crc32(header) & 0xFFFF)
    compressor = zlib.compressobj(level, zlib.DEFLATED, -15)
    body = compressor.compress(data) + compressor.flush()
    trailer = struct.pack("<II", zlib.crc32(data) & 0xFFFFFFFF, len(data) & 0xFFFFFFFF)
    return bytes(header) + body + trailer


def make_xz(data: bytes) -> bytes:
    return lzma.compress(data, format=lzma.FORMAT_XZ)


def make_bzip2(data: bytes) -> bytes:
    return bz2.compress(data, compresslevel=9)


# ---------------------------------------------------------------------------
# tar / zip
# ---------------------------------------------------------------------------


def make_tar(
    files: Dict[str, bytes],
    *,
    compression: Optional[str] = None,
    fmt: int = tarfile.USTAR_FORMAT,
    dirs: Sequence[str] = (),
) -> bytes:
    """Create a real tar (or tar.gz/tar.xz/tar.bz2) containing ``files``."""

    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w", format=fmt) as tf:
        for directory in dirs:
            info = tarfile.TarInfo(directory)
            info.type = tarfile.DIRTYPE
            info.mode = 0o755
            info.mtime = 0
            tf.addfile(info)
        for name, data in files.items():
            info = tarfile.TarInfo(name)
            info.size = len(data)
            info.mode = 0o644
            info.mtime = 0
            tf.addfile(info, io.BytesIO(data))
    raw = buf.getvalue()
    if compression == "gzip":
        return gzip.compress(raw, mtime=0)
    if compression == "xz":
        return lzma.compress(raw, format=lzma.FORMAT_XZ)
    if compression == "bzip2":
        return bz2.compress(raw)
    return raw


def make_zip(
    files: Dict[str, bytes],
    *,
    compression: int = zipfile.ZIP_DEFLATED,
    dirs: Sequence[str] = (),
) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=compression) as zf:
        for directory in dirs:
            zi = zipfile.ZipInfo(directory, date_time=(2020, 1, 1, 0, 0, 0))
            zi.external_attr = (stat.S_IFDIR | 0o755) << 16
            zf.writestr(zi, b"")
        for name, data in files.items():
            zi = zipfile.ZipInfo(name, date_time=(2020, 1, 1, 0, 0, 0))
            zi.compress_type = compression
            zi.external_attr = (stat.S_IFREG | 0o644) << 16
            zf.writestr(zi, data)
    return buf.getvalue()


# ---------------------------------------------------------------------------
# SquashFS v4 synthetic image
# ---------------------------------------------------------------------------

SF_META = 8192
SF_INVALID_FRAG = 0xFFFFFFFF
SF_U64_MAX = 0xFFFFFFFFFFFFFFFF
SF_COMP_IDS = {"gzip": 1, "xz": 4}


def sf_node(
    files: Optional[Sequence[Any]] = None,
    dirs: Optional[Sequence[Tuple[str, Dict[str, Any]]]] = None,
    symlinks: Optional[Sequence[Tuple[str, str]]] = None,
    fifos: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    normalized_files = []
    for item in files or []:
        if isinstance(item, tuple):
            normalized_files.append({"name": item[0], "data": item[1]})
        else:
            normalized_files.append(dict(item))
    return {
        "files": normalized_files,
        "dirs": list(dirs or []),
        "symlinks": list(symlinks or []),
        "fifos": list(fifos or []),
    }


class _SfInode:
    def __init__(self, kind: str, name: str, ino: int, parent: int) -> None:
        self.kind = kind
        self.name = name
        self.ino = ino
        self.parent = parent
        self.children: List["_SfInode"] = []
        self.data = b""
        self.extended = False
        self.no_fragment = False
        self.target = ""
        self.listing_size = 0
        self.dir_start = 0
        self.dir_start_block = 0
        self.dir_offset = 0
        self.dir_file_size = 3
        self.inode_pos = 0
        self.ref = 0
        self.start_block = 96
        self.fragment = SF_INVALID_FRAG
        self.frag_offset = 0
        self.block_entries: List[int] = []


def build_squashfs(
    root: Dict[str, Any],
    *,
    endian: str = "<",
    compression: str = "gzip",
    block_size: int = 4096,
) -> bytes:
    """Build a small but structurally valid SquashFS 4.0 image.

    Supports basic/extended regular inodes, basic directory inodes, one
    fragment block, gzip/xz blocks, sparse-free regular files, symlinks and
    fifos.  Directory tables are one header per entry; directory listings are
    laid out contiguously and metadata is split at the real 8192-byte size.
    """

    if endian not in ("<", ">"):
        raise ValueError("endian must be '<' or '>'")
    if compression not in SF_COMP_IDS:
        raise ValueError("unsupported synthetic compression")
    block_log = block_size.bit_length() - 1
    assert 1 << block_log == block_size
    e = endian

    counter = [0]

    def next_ino() -> int:
        counter[0] += 1
        return counter[0]

    def build_node(name: str, spec: Dict[str, Any], parent_ino: int, is_root: bool = False) -> _SfInode:
        ino = next_ino()
        node = _SfInode("dir", name, ino, parent_ino)
        # Deterministic entry order: files, symlinks, fifos, dirs.
        for fs in spec.get("files", []):
            child = _SfInode("reg", fs["name"], next_ino(), ino)
            child.data = bytes(fs.get("data", b""))
            child.extended = bool(fs.get("extended", False))
            child.no_fragment = bool(fs.get("no_fragment", False))
            node.children.append(child)
        for s_name, target in spec.get("symlinks", []):
            child = _SfInode("symlink", s_name, next_ino(), ino)
            child.target = target
            node.children.append(child)
        for fifo_name in spec.get("fifos", []):
            child = _SfInode("fifo", fifo_name, next_ino(), ino)
            node.children.append(child)
        for d_name, d_spec in spec.get("dirs", []):
            node.children.append(build_node(d_name, d_spec, ino))
        return node

    root_node = build_node("", root, 1, is_root=True)

    # Flatten nodes in inode creation order (root first, then children
    # pre-order). ino values were assigned depth-first during construction, so
    # sort by ino.
    all_nodes: List[_SfInode] = []

    def collect(node: _SfInode) -> None:
        all_nodes.append(node)
        for child in node.children:
            collect(child)

    collect(root_node)
    all_nodes.sort(key=lambda n: n.ino)
    dirs = [n for n in all_nodes if n.kind == "dir"]
    regs = [n for n in all_nodes if n.kind == "reg"]

    # Directory listing sizes depend only on child names.
    for directory in dirs:
        directory.listing_size = sum(
            20 + len(child.name.encode("utf-8")) for child in directory.children
        )

    # Lay out directory stream contiguously (all two-level blocks are fixed at
    # 8192 uncompressed bytes).
    dir_cursor = 0
    for directory in dirs:
        if directory.children:
            assert directory.listing_size <= 0xFFFF - 3, "test directory is too large"
            directory.dir_start = dir_cursor
            directory.dir_start_block = 0  # filled after layout mode is known
            directory.dir_offset = dir_cursor % SF_META
            directory.dir_file_size = 3 + directory.listing_size
            dir_cursor += directory.listing_size
        else:
            directory.dir_start = 0
            directory.dir_start_block = 0
            directory.dir_offset = 0
            directory.dir_file_size = 3
    dir_stream_len = dir_cursor

    # Data area starts immediately after the 96-byte superblock.
    DATA_START = 96
    data_area = bytearray()

    def compress_chunk(raw: bytes) -> Optional[bytes]:
        if compression == "gzip":
            comp = zlib.compress(raw, 9)
        else:
            comp = lzma.compress(raw, format=lzma.FORMAT_XZ)
        return comp if len(comp) < len(raw) else None

    def store_block(raw: bytes, force_uncompressed: bool = False) -> int:
        comp = None if force_uncompressed else compress_chunk(raw)
        if comp is not None:
            data_area.extend(comp)
            return len(comp)
        data_area.extend(raw)
        return len(raw) | 0x01000000

    pending_fragments: List[Tuple[_SfInode, bytes]] = []
    for reg in regs:
        size = len(reg.data)
        reg.fragment = SF_INVALID_FRAG
        reg.frag_offset = 0
        if size == 0:
            reg.block_entries = []
            continue
        has_tail = (size % block_size) != 0
        full_blocks = size // block_size
        entries: List[int] = []
        first_abs: Optional[int] = None
        for index in range(full_blocks):
            raw = reg.data[index * block_size : (index + 1) * block_size]
            abs_pos = DATA_START + len(data_area)
            if first_abs is None:
                first_abs = abs_pos
            entries.append(store_block(raw))
        if has_tail:
            tail = reg.data[full_blocks * block_size :]
            if reg.no_fragment:
                abs_pos = DATA_START + len(data_area)
                if first_abs is None:
                    first_abs = abs_pos
                entries.append(store_block(tail))
            else:
                pending_fragments.append((reg, tail))
        reg.start_block = first_abs if first_abs is not None else DATA_START
        reg.block_entries = entries

    # Pack file tails into as many fragment blocks as needed (each up to
    # block_size uncompressed). Tails never span two fragment blocks.
    fragment_entries: List[Tuple[int, int]] = []
    current_frag = bytearray()

    def flush_fragment() -> None:
        if not current_frag:
            return
        frag_index = len(fragment_entries)
        frag_start_abs = DATA_START + len(data_area)
        frag_size_entry = store_block(bytes(current_frag))
        fragment_entries.append((frag_start_abs, frag_size_entry))
        current_frag.clear()

    for reg, tail in pending_fragments:
        if current_frag and len(current_frag) + len(tail) > block_size:
            flush_fragment()
        reg.fragment = len(fragment_entries)
        reg.frag_offset = len(current_frag)
        current_frag.extend(tail)
    flush_fragment()
    fragments = len(fragment_entries)

    # Multi-block metadata is stored uncompressed so every block has a fixed
    # 8194-byte on-disk span (2-byte header + 8192 bytes). This removes the
    # circular dependency between compressed inode-block offsets and compressed
    # directory-block offsets while still exercising real chained metadata.
    def inode_estimate(node: _SfInode) -> int:
        if node.kind == "dir":
            return 32
        if node.kind == "reg":
            return (56 if node.extended else 32) + 4 * len(node.block_entries)
        if node.kind == "symlink":
            return 24 + len(node.target.encode("utf-8"))
        return 20

    total_inode_len = sum(inode_estimate(n) for n in all_nodes)
    force_uncompressed_meta = total_inode_len > SF_META or dir_stream_len > SF_META
    meta_stride = SF_META + 2
    for directory in dirs:
        if directory.children:
            block_index = directory.dir_start // SF_META
            directory.dir_start_block = (
                block_index * meta_stride if force_uncompressed_meta else 0
            )

    # Inode stream.
    inode_stream = bytearray()

    def base_header(inode_type: int, mode: int, ino: int) -> bytes:
        return struct.pack(e + "HHHHII", inode_type, mode, 0, 0, 0, ino)

    reg_by_ino = {n.ino: n for n in regs}
    for node in all_nodes:
        node.inode_pos = len(inode_stream)
        block_index = node.inode_pos // SF_META
        rel_block = block_index * meta_stride if force_uncompressed_meta else 0
        node.ref = (rel_block << 16) | (node.inode_pos % SF_META)
        if node.kind == "dir":
            payload = struct.pack(
                e + "IIHHI",
                node.dir_start_block,
                2,
                node.dir_file_size,
                node.dir_offset,
                node.parent if node is not root_node else 1,
            )
            inode_stream += base_header(1, 0o040755, node.ino) + payload
        elif node.kind == "reg":
            size = len(node.data)
            block_bytes = b"".join(struct.pack(e + "I", x) for x in node.block_entries)
            if node.extended:
                payload = struct.pack(
                    e + "QQQIIII",
                    node.start_block,
                    size,
                    0,
                    1,
                    node.fragment,
                    node.frag_offset,
                    0xFFFFFFFF,
                ) + block_bytes
                inode_stream += base_header(9, 0o100644, node.ino) + payload
            else:
                payload = struct.pack(
                    e + "IIII",
                    node.start_block,
                    node.fragment,
                    node.frag_offset,
                    size,
                ) + block_bytes
                inode_stream += base_header(2, 0o100644, node.ino) + payload
        elif node.kind == "symlink":
            target = node.target.encode("utf-8")
            payload = struct.pack(e + "II", 1, len(target)) + target
            inode_stream += base_header(3, 0o120777, node.ino) + payload
        elif node.kind == "fifo":
            payload = struct.pack(e + "I", 1)
            inode_stream += base_header(6, 0o010644, node.ino) + payload
        else:  # pragma: no cover
            raise AssertionError(node.kind)
    assert len(inode_stream) == total_inode_len, (len(inode_stream), total_inode_len)

    # Directory stream with inode references now known.
    dir_stream = bytearray(dir_stream_len)
    for directory in dirs:
        if not directory.children:
            continue
        buf = bytearray()
        for child in directory.children:
            name_b = child.name.encode("utf-8")
            assert 1 <= len(name_b) <= 256
            header = struct.pack(e + "III", 0, child.ref >> 16, child.ino)
            entry = struct.pack(
                e + "HHHH",
                child.ref & 0xFFFF,
                0,
                {"dir": 1, "reg": 2, "symlink": 3, "fifo": 6}[child.kind],
                len(name_b) - 1,
            ) + name_b
            buf += header + entry
        assert len(buf) == directory.listing_size
        dir_stream[directory.dir_start : directory.dir_start + directory.listing_size] = buf

    def encode_metadata(stream: bytes) -> Tuple[bytes, List[int]]:
        out = bytearray()
        offsets: List[int] = []
        for start in range(0, len(stream), SF_META):
            chunk = stream[start : start + SF_META]
            offsets.append(len(out))
            if force_uncompressed_meta:
                out += struct.pack(e + "H", len(chunk) | 0x8000) + chunk
                continue
            comp = compress_chunk(chunk)
            if comp is not None:
                out += struct.pack(e + "H", len(comp)) + comp
            else:
                out += struct.pack(e + "H", len(chunk) | 0x8000) + chunk
        return bytes(out), offsets

    inode_meta, _inode_offsets = encode_metadata(bytes(inode_stream))
    dir_meta, _dir_offsets = encode_metadata(bytes(dir_stream))

    inode_table_start = DATA_START + len(data_area)
    directory_table_start = inode_table_start + len(inode_meta)
    pos = directory_table_start + len(dir_meta)

    frag_meta = b""
    frag_index = b""
    if fragments:
        entries_stream = b"".join(
            struct.pack(e + "QII", start_abs, size_entry, 0)
            for start_abs, size_entry in fragment_entries
        )
        frag_meta, frag_offsets = encode_metadata(entries_stream)
        frag_index = b"".join(struct.pack(e + "Q", pos + off) for off in frag_offsets)
        fragment_table_start = pos + len(frag_meta)
        pos = fragment_table_start + len(frag_index)

    id_meta, id_offsets = encode_metadata(struct.pack(e + "I", 0))
    id_meta_start = pos
    pos += len(id_meta)
    id_table_start = pos
    id_index = b"".join(struct.pack(e + "Q", id_meta_start + off) for off in id_offsets)
    pos += len(id_index)
    bytes_used = pos
    if not fragments:
        fragment_table_start = id_meta_start  # kernel does not read it when 0 fragments

    magic = b"hsqs" if e == "<" else b"sqsh"
    superblock = struct.pack(
        e + "4sIIIIHHHHHHQQQQQQQQ",
        magic,
        len(all_nodes),
        0,
        block_size,
        fragments,
        SF_COMP_IDS[compression],
        block_log,
        0,  # flags
        1,  # no_ids
        4,
        0,
        root_node.ref,
        bytes_used,
        id_table_start,
        SF_U64_MAX,
        inode_table_start,
        directory_table_start,
        fragment_table_start,
        SF_U64_MAX,
    )
    assert len(superblock) == 96
    image = (
        superblock
        + bytes(data_area)
        + inode_meta
        + dir_meta
        + frag_meta
        + frag_index
        + id_meta
        + id_index
    )
    assert len(image) == bytes_used
    return image


# ---------------------------------------------------------------------------
# CramFS synthetic image
# ---------------------------------------------------------------------------

CRAM_PAGE = 4096
CRAM_UNCOMP = 1 << 31
CRAM_DIRECT = 1 << 30
CRAM_FLAG_FSID_V2 = 0x1
CRAM_FLAG_EXT = 0x800


def cf_node(
    files: Optional[Sequence[Any]] = None,
    dirs: Optional[Sequence[Tuple[str, Dict[str, Any]]]] = None,
    symlinks: Optional[Sequence[Tuple[str, str]]] = None,
    fifos: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    normalized_files = []
    for item in files or []:
        if isinstance(item, tuple):
            normalized_files.append({"name": item[0], "data": item[1]})
        else:
            normalized_files.append(dict(item))
    return {
        "files": normalized_files,
        "dirs": list(dirs or []),
        "symlinks": list(symlinks or []),
        "fifos": list(fifos or []),
    }


def _cram_name_padded_len(name: str) -> int:
    raw_len = len(name.encode("utf-8"))
    return ((raw_len + 1 + 3) // 4) * 4


class _CfInode:
    def __init__(self, kind: str, name: str) -> None:
        self.kind = kind
        self.name = name
        self.children: List["_CfInode"] = []
        self.data = b""
        self.target = ""
        self.direct: Optional[str] = None
        self.mode = 0
        self.size = 0
        self.offset_field = 0
        self.namelen_field = 0
        self.listing_size = 0
        self.dir_offset = 0


def _align4(value: int) -> int:
    return (value + 3) & ~3


def _cram_raw_inode(node: _CfInode) -> bytes:
    w0 = (node.mode & 0xFFFF) | (0 << 16)
    w1 = (node.size & 0xFFFFFF) | (0 << 24)
    w2 = (node.namelen_field & 0x3F) | ((node.offset_field & 0x3FFFFFF) << 6)
    return struct.pack("<III", w0, w1, w2)


def build_cramfs(root: Dict[str, Any]) -> Tuple[bytes, Dict[str, Any]]:
    """Build a CramFS image. Returns (image, stats) for test assertions."""

    def build_node(name: str, spec: Dict[str, Any]) -> _CfInode:
        node = _CfInode("dir", name)
        for fs in spec.get("files", []):
            child = _CfInode("file", fs["name"])
            child.data = bytes(fs.get("data", b""))
            child.direct = fs.get("direct")
            node.children.append(child)
        for s_name, target in spec.get("symlinks", []):
            child = _CfInode("symlink", s_name)
            child.target = target
            node.children.append(child)
        for fifo_name in spec.get("fifos", []):
            node.children.append(_CfInode("fifo", fifo_name))
        for d_name, d_spec in spec.get("dirs", []):
            node.children.append(build_node(d_name, d_spec))
        return node

    root_node = build_node("", root)
    all_nodes: List[_CfInode] = []

    def collect(node: _CfInode) -> None:
        all_nodes.append(node)
        for child in node.children:
            collect(child)

    collect(root_node)
    dirs = [n for n in all_nodes if n.kind == "dir"]

    # Directory listing sizes and offsets from byte 76.
    for directory in dirs:
        directory.listing_size = sum(
            12 + _cram_name_padded_len(child.name) for child in directory.children
        )
    dir_cursor = 76
    for directory in dirs:
        if directory.children:
            directory.dir_offset = dir_cursor
            directory.offset_field = dir_cursor // 4
            directory.size = directory.listing_size
            dir_cursor += directory.listing_size
        else:
            directory.dir_offset = 0
            directory.offset_field = 0
            directory.size = 0
        directory.mode = stat.S_IFDIR | 0o755
    data_cursor = _align4(dir_cursor)
    ext_flag_used = False

    def allocate_data_blocks(data: bytes) -> Tuple[int, int, List[int]]:
        """Allocate pointer table + blocks. Returns (table_start, end, ptrs)."""

        nonlocal data_cursor
        table_start = data_cursor
        nblocks = (len(data) + CRAM_PAGE - 1) // CRAM_PAGE
        data_cursor += 4 * nblocks
        ptrs: List[int] = []
        for index in range(nblocks):
            raw = data[index * CRAM_PAGE : (index + 1) * CRAM_PAGE]
            comp = zlib.compress(raw, 9)
            if len(comp) < len(raw):
                data_cursor += len(comp)
                ptrs.append(data_cursor)
            else:
                data_cursor += len(raw)
                ptrs.append(data_cursor | CRAM_UNCOMP)
        return table_start, data_cursor, ptrs

    # This list of stored pointer tables is written into the final image.
    table_writes: List[Tuple[int, List[int]]] = []
    data_writes: List[Tuple[int, bytes]] = []

    # We need a two-pass writer or an explicit image buffer with absolute
    # offsets. Use a sparse bytearray that grows as needed.
    image_parts: Dict[int, bytes] = {}

    for node in all_nodes:
        if node.kind == "dir":
            continue
        if node.kind == "fifo":
            node.mode = stat.S_IFIFO | 0o600
            node.size = 0
            node.offset_field = 0
            continue
        payload = node.data if node.kind == "file" else node.target.encode("utf-8")
        node.size = len(payload)
        if node.kind == "file":
            node.mode = stat.S_IFREG | 0o644
        else:
            node.mode = stat.S_IFLNK | 0o777
        if not payload:
            node.offset_field = 0
            continue
        if node.kind == "file" and node.direct in ("uncompressed", "compressed"):
            if len(payload) > CRAM_PAGE:
                raise ValueError("direct-pointer test files must fit in one page")
            table_start = data_cursor
            data_cursor += 4
            data_cursor = _align4(data_cursor)
            block_start = data_cursor
            if node.direct == "uncompressed":
                stored = payload
                ptr = CRAM_DIRECT | CRAM_UNCOMP | (block_start >> 2)
            else:
                comp = zlib.compress(payload, 9)
                stored = struct.pack("<H", len(comp)) + comp
                ptr = CRAM_DIRECT | (block_start >> 2)
            ext_flag_used = True
            data_writes.append((block_start, stored))
            data_cursor = block_start + len(stored)
            table_writes.append((table_start, [ptr]))
            node.offset_field = table_start // 4
        else:
            table_start, _end, ptrs = allocate_data_blocks(payload)
            # Write blocks at the offsets implied by ptrs.
            start = table_start + 4 * len(ptrs)
            for index, raw in enumerate(
                payload[i : i + CRAM_PAGE] for i in range(0, len(payload), CRAM_PAGE)
            ):
                end = ptrs[index] & ~(CRAM_UNCOMP | CRAM_DIRECT)
                stored_len = end - start
                comp = zlib.compress(raw, 9)
                stored = comp if len(comp) < len(raw) else raw
                assert len(stored) == stored_len
                data_writes.append((start, stored))
                start = end
            table_writes.append((table_start, ptrs))
            node.offset_field = table_start // 4
        data_cursor = _align4(data_cursor)

    # namelen fields for every non-root inode (as stored in its parent).
    for directory in dirs:
        for child in directory.children:
            child.namelen_field = _cram_name_padded_len(child.name) // 4

    image_size = _align4(data_cursor)
    if image_size < 76:
        image_size = 76
    image = bytearray(image_size)

    # Write data blocks and pointer tables.
    for offset, blob in data_writes:
        image[offset : offset + len(blob)] = blob
    for table_start, ptrs in table_writes:
        image[table_start : table_start + 4 * len(ptrs)] = struct.pack(
            "<%dI" % len(ptrs), *ptrs
        )

    # Write directory listings.
    for directory in dirs:
        if not directory.children:
            continue
        pos = directory.dir_offset
        for child in directory.children:
            image[pos : pos + 12] = _cram_raw_inode(child)
            pos += 12
            padded_len = _cram_name_padded_len(child.name)
            name_b = child.name.encode("utf-8")
            image[pos : pos + padded_len] = name_b + b"\x00" * (padded_len - len(name_b))
            pos += padded_len

    flags = CRAM_FLAG_FSID_V2 | (CRAM_FLAG_EXT if ext_flag_used else 0)
    files_count = sum(1 for n in all_nodes if n.kind in ("file", "symlink"))
    superblock = bytearray(76)
    struct.pack_into("<IIII", superblock, 0, 0x28CD3D45, image_size, flags, 0)
    superblock[16:32] = b"Compressed ROMFS"
    struct.pack_into("<IIII", superblock, 32, 0, 0, (image_size + 4095) // 4096, files_count)
    superblock[48:64] = b"fwx-test".ljust(16, b"\x00")
    superblock[64:76] = _cram_raw_inode(root_node)
    image[:76] = superblock
    stats = {
        "files": files_count,
        "dirs": len(dirs),
        "ext": ext_flag_used,
        "size": image_size,
    }
    return bytes(image), stats


# ---------------------------------------------------------------------------
# Unsupported-format headers for validator tests
# ---------------------------------------------------------------------------


def make_trx(payload: bytes, version: int = 1) -> bytes:
    header_size = 28 if version == 1 else 32
    length = header_size + len(payload)
    offsets = [0] * (3 if version == 1 else 4)
    offsets[0] = header_size
    flag_version = version if version in (1, 2) else version << 16
    body_without_crc = struct.pack("<I", flag_version) + struct.pack(
        "<%dI" % len(offsets), *offsets
    ) + payload
    # CRC covers bytes from offset 12 to the end (flag_version onwards).
    crc = zlib.crc32(body_without_crc) & 0xFFFFFFFF
    return struct.pack("<4sII", b"HDR0", length, crc) + body_without_crc


def make_dtb(total_extra: int = 64) -> bytes:
    # Minimal structurally valid FDT header (version 17).
    size_struct = 16
    size_strings = 8
    off_rsvmap = 40
    off_struct = off_rsvmap + 16
    off_strings = off_struct + size_struct
    total = off_strings + size_strings + total_extra
    header = struct.pack(
        ">10I",
        0xD00DFEED,
        total,
        off_struct,
        off_strings,
        off_rsvmap,
        17,
        16,
        0,
        size_strings,
        size_struct,
    )
    return header + b"\x00" * (total - len(header))


def make_png() -> bytes:
    ihdr = struct.pack(">IIBBBBB", 2, 3, 8, 2, 0, 0, 0)
    chunk = b"IHDR" + ihdr
    crc = zlib.crc32(chunk) & 0xFFFFFFFF
    return b"\x89PNG\r\n\x1a\n" + struct.pack(">I", 13) + chunk + struct.pack(">I", crc)


def make_uimage(payload: bytes = b"kernel") -> bytes:
    header = bytearray(64)
    struct.pack_into(">I", header, 0, 0x27051956)
    struct.pack_into(">I", header, 8, 0)  # timestamp
    struct.pack_into(">I", header, 12, len(payload))
    struct.pack_into(">I", header, 16, 0x80008000)
    struct.pack_into(">I", header, 20, 0x80008000)
    struct.pack_into(">I", header, 24, zlib.crc32(payload) & 0xFFFFFFFF)
    header[28] = 5  # Linux
    header[29] = 2  # ARM
    header[30] = 2  # kernel
    header[31] = 0  # uncompressed
    name = b"fwx-test"
    header[32 : 32 + len(name)] = name
    hcrc = zlib.crc32(bytes(header)) & 0xFFFFFFFF
    struct.pack_into(">I", header, 4, hcrc)
    return bytes(header) + payload


def make_jffs2_node(payload: bytes = b"") -> bytes:
    total = 12 + len(payload)
    nodetype = 0xE002  # inode node
    prefix = struct.pack("<HHI", 0x1985, nodetype, total)
    crc = zlib.crc32(prefix) & 0xFFFFFFFF
    return prefix + struct.pack("<I", crc) + payload


def make_ubi_ec_header(peb_size: int = 4096) -> bytes:
    header = bytearray(64)
    header[0:4] = b"UBI#"
    header[4] = 1
    struct.pack_into(">Q", header, 8, 1)
    struct.pack_into(">I", header, 16, 64)
    struct.pack_into(">I", header, 20, 128)
    struct.pack_into(">I", header, 24, 1)
    crc = zlib.crc32(header[:60]) & 0xFFFFFFFF
    struct.pack_into(">I", header, 60, crc)
    return bytes(header) + b"\xff" * (peb_size - 64)


def make_ubifs_header() -> bytes:
    length = 64
    return struct.pack("<IIQIBBH", 0x06101831, 0, 1, length, 1, 0, 0) + b"\x00" * (
        length - 24
    )
