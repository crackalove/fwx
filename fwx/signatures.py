"""Signature table and structural validators.

A signature is only a hint: every hit runs a validator that checks header
fields, lengths, checksums and (where cheap) CRCs.  Validators never read the
whole input except bounded header fields and checksum ranges.
"""

from __future__ import annotations

import struct
import zlib
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Tuple

from .fileview import FileView
from .models import Validation

TAR_MAGIC_OFFSET = 257
ISO_PVD_MAGIC_OFFSET = 0x8001  # byte 1 of sector 16
GZIP_OS_CODES = frozenset(range(14)) | {19, 255}
PDF_VERSIONS = tuple(b"1.%d" % d for d in range(8)) + (b"2.0",)
PDF_EOF_SEARCH_WINDOW = 16 * 1024 * 1024
SQUASHFS_COMPRESSION = {
    1: "gzip",
    2: "lzma",
    3: "lzo",
    4: "xz",
    5: "lz4",
    6: "zstd",
}
SQUASHFS_UNSUPPORTED_COMPRESSION = frozenset({2, 3, 5, 6})
ZIP_METHODS = frozenset({0, 1, 6, 8, 9, 12, 14, 93, 95, 98})
VALID_CRC32_INIT = 0xFFFFFFFF
JFFS2_MAGICS = {b"\x85\x19": "<", b"\x19\x85": ">"}
UBI_EC_HDR_SIZE = 64


def _decode(raw: bytes) -> str:
    return raw.decode("utf-8", "replace")


# ---------------------------------------------------------------------------
# Extractable formats
# ---------------------------------------------------------------------------


def parse_gzip_header(view: FileView, pos: int) -> Validation:
    avail = view.size - pos
    head = view.read_at(pos, 10)
    if len(head) < 3 or head[:3] != b"\x1f\x8b\x08":
        return Validation("suspect", "not a gzip header")
    if len(head) < 4:
        return Validation("truncated", "gzip flags byte missing")
    flags = head[3]
    if flags & 0xE0:
        # Reserved flag bits set: almost certainly noise, not a gzip member.
        return None
    if len(head) < 10:
        return Validation("truncated", "gzip fixed header truncated")
    # XFL and OS are informational; real-world encoders emit non-standard
    # values, so they are not used as rejection gates. Reserved flag bits,
    # optional-field bounds and the deflate block type still filter noise.
    idx = pos + 10
    fields: Dict[str, Any] = {
        "flags": flags,
        "mtime": struct.unpack_from("<I", head, 4)[0],
    }
    if flags & 0x04:
        raw_len = view.read_at(idx, 2)
        if len(raw_len) < 2:
            return Validation("truncated", "gzip FEXTRA length truncated")
        xlen = raw_len[0] | (raw_len[1] << 8)
        idx += 2
        if idx + xlen > view.size:
            return Validation("truncated", "gzip FEXTRA truncated")
        idx += xlen
    for flag, key, label in (
        (0x08, "name", "FNAME"),
        (0x10, "comment", "FCOMMENT"),
    ):
        if not flags & flag:
            continue
        end = view.find(b"\x00", idx, min(view.size, idx + 65536))
        if end < 0:
            if view.size - idx <= 65536:
                return Validation("truncated", "gzip %s is not NUL-terminated" % label)
            return Validation("suspect", "gzip %s exceeds 64 KiB" % label)
        fields[key] = _decode(view.read_at(idx, end - idx))
        idx = end + 1
    if flags & 0x02:
        if idx + 2 > view.size:
            return Validation("truncated", "gzip FHCRC truncated")
        idx += 2
    if idx >= view.size:
        return Validation("truncated", "gzip deflate stream missing")
    first = view.read_at(idx, 1)[0]
    btype = (first >> 1) & 0x03
    if btype == 3:
        return None
    fields["header_size"] = idx - pos
    fields["stream_offset"] = idx - pos
    return Validation("ok", "gzip header ok", None, fields)


validate_gzip = parse_gzip_header


def validate_xz(view: FileView, pos: int) -> Optional[Validation]:
    avail = view.size - pos
    head = view.read_at(pos, 12)
    if len(head) < 12:
        return Validation("truncated", "xz stream header truncated")
    flags = head[6:8]
    if flags[0] != 0 or flags[1] & 0xF0:
        return None
    check_type = flags[1] & 0x0F
    if check_type not in (0, 1, 4, 10):
        return None
    stored_crc = struct.unpack_from("<I", head, 8)[0]
    if (zlib.crc32(flags) & 0xFFFFFFFF) != stored_crc:
        return None
    check_names = {0: "none", 1: "CRC32", 4: "CRC64", 10: "SHA-256"}
    return Validation(
        "ok",
        "xz stream header CRC ok",
        None,
        {"check": check_names[check_type], "header_size": 12},
    )


def validate_bzip2(view: FileView, pos: int) -> Optional[Validation]:
    avail = view.size - pos
    head = view.read_at(pos, 14)
    if len(head) < 4:
        return Validation("truncated", "bzip2 stream header truncated")
    if head[3:4] not in b"123456789":
        return None
    if len(head) < 10:
        return Validation("truncated", "bzip2 block header truncated")
    marker = head[4:10]
    if marker == b"1AY&SY":
        return Validation("ok", "bzip2 block magic ok", None, {"empty": False})
    if marker == b"\x17rE8P\x90":
        if len(head) < 14:
            return Validation("truncated", "bzip2 empty-stream footer truncated")
        return Validation(
            "ok",
            "bzip2 empty stream",
            14,
            {"empty": True, "stream_end": 14},
        )
    return None


def validate_zip(view: FileView, pos: int) -> Optional[Validation]:
    avail = view.size - pos
    head = view.read_at(pos, 30)
    if len(head) < 4:
        return Validation("truncated", "ZIP local header truncated")
    if len(head) < 30:
        return Validation("truncated", "ZIP local file header truncated")
    (
        _sig,
        version,
        flags,
        method,
        _mtime,
        _mdate,
        _crc,
        _csize,
        _usize,
        name_len,
        extra_len,
    ) = struct.unpack_from("<4sHHHHHIIIHH", head, 0)
    if version < 10 or version > 63:
        return None
    if flags & 0xE000:
        return None
    if method not in ZIP_METHODS:
        return None
    if name_len < 1 or name_len > 4096:
        return None
    if extra_len > 65535:
        return None
    header_size = 30 + name_len + extra_len
    if header_size > avail:
        return Validation("truncated", "ZIP local header name/extra truncated")
    raw_name = view.read_at(pos + 30, name_len)
    if b"\x00" in raw_name:
        return None
    if flags & 0x0800:
        try:
            name = raw_name.decode("utf-8")
        except UnicodeDecodeError:
            return None
    else:
        name = raw_name.decode("cp437", "replace")
    return Validation(
        "ok",
        "ZIP local header ok",
        None,
        {
            "version_needed": version,
            "flags": flags,
            "method": method,
            "name": name,
            "header_size": header_size,
        },
    )


def parse_tar_number(field: bytes) -> Optional[int]:
    if not field:
        return None
    if field[0] & 0x80:
        if field[0] & 0x40:
            return None  # negative base-256 value
        value = 0
        for byte in field:
            value = (value << 8) | byte
        return value & ~(0x80 << (8 * (len(field) - 1)))
    text = field.split(b"\x00", 1)[0].strip(b" \x00")
    if not text:
        return 0
    try:
        if any(ch < 0x30 or ch > 0x37 for ch in text):
            return None
        return int(text, 8)
    except ValueError:
        return None


def tar_checksum_ok(header: bytes) -> bool:
    field = header[148:156].strip(b"\x00 ")
    if not field or any(ch < 0x30 or ch > 0x37 for ch in field):
        return False
    try:
        expected = int(field, 8)
    except ValueError:
        return False
    check = bytearray(header)
    check[148:156] = b"        "
    if sum(check) == expected:
        return True
    signed = sum(b if b < 128 else b - 256 for b in check) & 0xFFFFFFFF
    return signed == expected


def _tar_header_fields(header: bytes) -> Optional[Dict[str, Any]]:
    if len(header) < 512:
        return None
    magic = header[TAR_MAGIC_OFFSET : TAR_MAGIC_OFFSET + 8]
    if magic not in (b"ustar\x0000", b"ustar  \x00"):
        return None
    if not tar_checksum_ok(header):
        return None
    size = parse_tar_number(header[124:136])
    if size is None:
        return None
    name = header[0:100].split(b"\x00", 1)[0]
    prefix = header[345:500].split(b"\x00", 1)[0]
    full = (prefix + b"/" + name) if prefix else name
    typeflag = header[156:157].decode("latin-1") or "\x00"
    return {"size": size, "name": _decode(full), "typeflag": typeflag}


def validate_tar(view: FileView, pos: int) -> Optional[Validation]:
    available = view.size - pos
    if available < 512:
        return Validation(
            "truncated", "tar header truncated (%d < 512 bytes)" % max(0, available)
        )
    header = view.read_at(pos, 512)
    fields = _tar_header_fields(header)
    if fields is None:
        return None
    fields["header_size"] = 512
    return Validation("ok", "tar header checksum ok", None, fields)


def validate_squashfs(view: FileView, pos: int) -> Optional[Validation]:
    avail = view.size - pos
    magic = view.read_at(pos, 4)
    if magic == b"hsqs":
        endian = "<"
        endian_name = "little"
    elif magic == b"sqsh":
        endian = ">"
        endian_name = "big"
    else:
        return None
    if avail < 32:
        return Validation("truncated", "SquashFS superblock truncated")
    head = view.read_at(pos, min(96, avail))
    major, minor = struct.unpack_from(endian + "HH", head, 28)
    if major != 4 or minor != 0:
        return None
    if len(head) < 96:
        return Validation("truncated", "SquashFS v4 superblock truncated")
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
        _major,
        _minor,
        root_inode,
        bytes_used,
        id_table_start,
        xattr_id_table_start,
        inode_table_start,
        directory_table_start,
        fragment_table_start,
        lookup_table_start,
    ) = struct.unpack(endian + "4sIIIIHHHHHHQQQQQQQQ", head[:96])
    if block_log < 12 or block_log > 20 or block_size != (1 << block_log):
        return None
    if compression not in SQUASHFS_COMPRESSION:
        return None
    if (root_inode & 0xFFFF) > 8192:
        return None
    if bytes_used < 96:
        return Validation("suspect", "SquashFS bytes_used is smaller than superblock")
    if not (
        96 <= inode_table_start < directory_table_start < bytes_used
    ):
        return None
    if id_table_start > bytes_used:
        return None
    if fragment_table_start != 0xFFFFFFFFFFFFFFFF and fragment_table_start > bytes_used:
        return None
    if (
        lookup_table_start != 0xFFFFFFFFFFFFFFFF
        and lookup_table_start > bytes_used
    ):
        return None
    if (
        xattr_id_table_start != 0xFFFFFFFFFFFFFFFF
        and xattr_id_table_start > bytes_used
    ):
        return None
    root_block_rel = (root_inode >> 16) & 0xFFFFFFFFFFFF
    if inode_table_start + root_block_rel >= directory_table_start:
        return None
    fields: Dict[str, Any] = {
        "endian": endian_name,
        "compression": SQUASHFS_COMPRESSION[compression],
        "compression_id": compression,
        "block_size": block_size,
        "block_log": block_log,
        "inodes": inodes,
        "fragments": fragments,
        "flags": flags,
        "no_ids": no_ids,
        "bytes_used": bytes_used,
    }
    status_size = bytes_used
    if bytes_used > avail:
        return Validation(
            "truncated",
            "SquashFS image truncated (%d of %d bytes available)"
            % (avail, bytes_used),
            status_size,
            fields,
        )
    if compression in SQUASHFS_UNSUPPORTED_COMPRESSION:
        note = "SquashFS %s compression is not supported by stdlib" % (
            SQUASHFS_COMPRESSION[compression]
        )
    else:
        note = "SquashFS 4.0 %s" % endian_name
    return Validation("ok", note, status_size, fields)


def _cramfs_inode(raw: bytes) -> Dict[str, int]:
    w0, w1, w2 = struct.unpack("<III", raw)
    return {
        "mode": w0 & 0xFFFF,
        "uid": w0 >> 16,
        "size": w1 & 0xFFFFFF,
        "gid": w1 >> 24,
        "namelen": w2 & 0x3F,
        "offset": w2 >> 6,
    }


def validate_cramfs(view: FileView, pos: int) -> Optional[Validation]:
    avail = view.size - pos
    head = view.read_at(pos, 76)
    if avail < 76:
        return Validation("truncated", "CramFS superblock truncated")
    magic, size_field, flags, _future = struct.unpack_from("<IIII", head, 0)
    if magic != 0x28CD3D45:
        return None
    if head[16:32] != b"Compressed ROMFS":
        return None
    root = _cramfs_inode(head[64:76])
    if (root["mode"] & 0xF000) != 0x4000:
        return Validation("suspect", "CramFS root inode is not a directory")
    if flags & ~0x0FFF:
        return Validation("suspect", "unknown CramFS feature flags 0x%x" % flags)
    root_offset = root["offset"] << 2
    fsid_v2 = bool(flags & 0x1)
    shifted = bool(flags & 0x400)
    image_size: Optional[int] = None
    if fsid_v2:
        image_size = size_field
        if size_field < 76:
            return Validation("suspect", "CramFS size field is too small")
        if size_field > avail:
            return Validation(
                "truncated",
                "CramFS image truncated (%d of %d bytes available)"
                % (avail, size_field),
                size_field,
                {"flags": flags, "size": size_field},
            )
        if not shifted and root_offset not in (0, 76, 512 + 76):
            return Validation("suspect", "unexpected CramFS root offset %d" % root_offset)
        if root_offset and root_offset >= size_field:
            return Validation("suspect", "CramFS root offset is outside the image")
    else:
        if not shifted and root_offset not in (0, 76, 512 + 76):
            return Validation("suspect", "unexpected CramFS root offset %d" % root_offset)
    fields = {
        "flags": flags,
        "fsid_v2": fsid_v2,
        "size": image_size,
        "root_offset": root_offset,
        "files": struct.unpack_from("<I", head, 44)[0],
    }
    return Validation("ok", "CramFS superblock ok", image_size, fields)


# ---------------------------------------------------------------------------
# Recognised, unsupported formats
# ---------------------------------------------------------------------------


def validate_zstd(view: FileView, pos: int) -> Optional[Validation]:
    avail = view.size - pos
    head = view.read_at(pos, 18)
    if len(head) < 5:
        return Validation("truncated", "zstd frame header truncated")
    desc = head[4]
    if desc & 0x18:
        return None
    idx = 5
    single_segment = bool(desc & 0x20)
    if not single_segment:
        if len(head) <= idx:
            return Validation("truncated", "zstd window descriptor truncated")
        if head[idx] >> 3 > 21:
            return None
        idx += 1
    fcs_flag = desc >> 6
    fcs_size = (1, 2, 4, 8)[fcs_flag] if single_segment else (0, 2, 4, 8)[fcs_flag]
    dict_size = (0, 1, 2, 4)[desc & 0x03]
    block_pos = idx + dict_size + fcs_size
    if block_pos + 3 > len(head):
        return Validation("truncated", "zstd block header truncated")
    block_header = int.from_bytes(head[block_pos : block_pos + 3], "little")
    btype = (block_header >> 1) & 0x03
    bsize = block_header >> 3
    if btype == 3 or bsize > 128 * 1024:
        return None
    return Validation(
        "ok",
        "zstd frame header valid",
        None,
        {"block_max_size": 128 * 1024},
    )


def validate_lz4(view: FileView, pos: int) -> Optional[Validation]:
    avail = view.size - pos
    head = view.read_at(pos, 7)
    if len(head) < 6:
        return Validation("truncated", "LZ4 frame descriptor truncated")
    flg = head[4]
    bd = head[5]
    if (flg >> 6) != 1 or flg & 0x02:
        return None
    block_max_id = (bd >> 4) & 0x07
    if bd & 0x8F or block_max_id not in (4, 5, 6, 7):
        return None
    optional = (8 if flg & 0x08 else 0) + (4 if flg & 0x01 else 0)
    if len(head) < 7 + optional:
        return Validation("truncated", "LZ4 frame header truncated")
    names = {4: "64 KiB", 5: "256 KiB", 6: "1 MiB", 7: "4 MiB"}
    return Validation(
        "ok",
        "LZ4 frame descriptor valid",
        None,
        {"block_max_size": names[block_max_id]},
    )


def validate_7z(view: FileView, pos: int) -> Optional[Validation]:
    avail = view.size - pos
    head = view.read_at(pos, 32)
    if len(head) < 32:
        return Validation("truncated", "7-Zip signature header truncated")
    major, minor = head[6], head[7]
    if major != 0 or minor > 9:
        return None
    start_crc = struct.unpack_from("<I", head, 8)[0]
    if (zlib.crc32(head[12:32]) & 0xFFFFFFFF) != start_crc:
        return None
    next_offset, next_size, _next_crc = struct.unpack_from("<QQI", head, 12)
    if next_size == 0 or next_size > (1 << 34):
        return None
    needed = 32 + next_offset + next_size
    fields = {"version": "0.%d" % minor, "next_header_size": next_size}
    if needed > avail:
        return Validation(
            "truncated",
            "7-Zip archive truncated (need %d bytes, have %d)" % (needed, avail),
            needed,
            fields,
        )
    return Validation("ok", "7-Zip start header CRC ok", needed, fields)


def _read_vint(data: bytes, pos: int) -> Optional[Tuple[int, int]]:
    value = 0
    for i in range(10):
        if pos + i >= len(data):
            return None
        byte = data[pos + i]
        value |= (byte & 0x7F) << (7 * i)
        if not byte & 0x80:
            return value, i + 1
    return None


def validate_rar(view: FileView, pos: int) -> Optional[Validation]:
    avail = view.size - pos
    head = view.read_at(pos, 20)
    if len(head) < 8:
        return Validation("truncated", "RAR signature truncated")
    marker = head[6]
    if marker == 0:
        if len(head) < 20:
            return Validation("truncated", "RAR4 archive header truncated")
        crc, htype, _flags, hsize = struct.unpack_from("<HBHH", head, 7)
        if htype != 0x73 or hsize != 13:
            return None
        if (zlib.crc32(head[9:20]) & 0xFFFF) != crc:
            return None
        return Validation("ok", "RAR4 archive header ok", None, {"version": 4})
    if marker == 1:
        if head[7] != 0:
            return None
        if len(head) < 16:
            return Validation("truncated", "RAR5 archive header truncated")
        stored_crc = struct.unpack_from("<I", head, 8)[0]
        vint = _read_vint(head, 12)
        if vint is None:
            return Validation("truncated", "RAR5 header size truncated")
        header_size, _used = vint
        if header_size < 2 or header_size > 2 * 1024 * 1024:
            return None
        needed = 12 + header_size
        if needed > avail:
            return Validation("truncated", "RAR5 archive header truncated")
        body = view.read_at(pos + 12, header_size)
        if (zlib.crc32(body) & 0xFFFFFFFF) != stored_crc:
            return None
        htype = _read_vint(body, _used)
        if htype is None or htype[0] != 1:
            return None
        return Validation("ok", "RAR5 archive header ok", needed, {"version": 5})
    return None


def validate_ubi(view: FileView, pos: int) -> Optional[Validation]:
    avail = view.size - pos
    head = view.read_at(pos, UBI_EC_HDR_SIZE)
    if len(head) < 8:
        return Validation("truncated", "UBI EC header truncated")
    if head[4] != 1:
        return None
    if len(head) < UBI_EC_HDR_SIZE:
        return Validation("truncated", "UBI EC header truncated")
    stored_crc = struct.unpack_from(">I", head, 60)[0]
    # UBI is big-endian on flash; EC header fields use big-endian too.
    if (zlib.crc32(head[:60]) & 0xFFFFFFFF) != stored_crc:
        # Some tooling emits little-endian headers; accept those as well.
        stored_le = struct.unpack_from("<I", head, 60)[0]
        if (zlib.crc32(head[:60]) & 0xFFFFFFFF) != stored_le:
            return None
    ec = struct.unpack_from(">Q", head, 8)[0]
    vid_hdr_offset = struct.unpack_from(">I", head, 16)[0]
    data_offset = struct.unpack_from(">I", head, 20)[0]
    image_seq = struct.unpack_from(">I", head, 24)[0]
    fields = {
        "ec": ec,
        "vid_hdr_offset": vid_hdr_offset,
        "data_offset": data_offset,
        "image_seq": image_seq,
    }
    if vid_hdr_offset < 64 or data_offset <= vid_hdr_offset:
        return Validation("suspect", "UBI EC header offsets are implausible", None, fields)
    return Validation("ok", "UBI EC header CRC ok", None, fields)


def validate_ubifs(view: FileView, pos: int) -> Optional[Validation]:
    avail = view.size - pos
    head = view.read_at(pos, 24)
    if avail < 24:
        return Validation("truncated", "UBIFS node header truncated")
    magic, _crc, sqnum, length, node_type, group_type, _pad = struct.unpack(
        "<IIQIBBH", head
    )
    if magic != 0x06101831:
        return None
    if node_type > 13 or group_type > 2 or length < 24 or length > 4 * 1024 * 1024:
        return None
    if length % 8 != 0:
        return None
    fields = {"node_type": node_type, "sqnum": sqnum, "len": length}
    if length > avail:
        return Validation("truncated", "UBIFS node truncated", length, fields)
    return Validation("ok", "UBIFS node header ok", length, fields)


def validate_jffs2(view: FileView, pos: int) -> Optional[Validation]:
    avail = view.size - pos
    head = view.read_at(pos, 12)
    magic_bytes = head[:2]
    endian = JFFS2_MAGICS.get(magic_bytes)
    if endian is None:
        return None
    if avail < 12:
        return Validation("truncated", "JFFS2 node header truncated")
    magic, node_type, total_len, hdr_crc = struct.unpack(endian + "HHII", head)
    if magic != 0x1985:
        return None
    if (zlib.crc32(head[:8]) & 0xFFFFFFFF) != hdr_crc:
        return None
    if total_len < 12:
        return None
    fields = {
        "endian": "little" if endian == "<" else "big",
        "node_type": node_type,
        "totlen": total_len,
    }
    if total_len > avail:
        return Validation("truncated", "JFFS2 node truncated", total_len, fields)
    return Validation("ok", "JFFS2 node header CRC ok", total_len, fields)


def validate_android(view: FileView, pos: int) -> Optional[Validation]:
    avail = view.size - pos
    head = view.read_at(pos, 44)
    if avail < 40:
        return Validation("truncated", "Android boot image header truncated")
    kernel_size, _ka, ramdisk_size, _ra, _ss, _sa, _tags, page_size = struct.unpack_from(
        "<8I", head, 8
    )
    header_version = struct.unpack_from("<I", head, 40)[0] if len(head) >= 44 else 0
    if header_version > 4:
        return None
    valid_page = 2048 <= page_size <= 131072 and (page_size & (page_size - 1)) == 0
    if not valid_page and header_version not in (3, 4):
        return None
    if kernel_size == 0 and ramdisk_size == 0:
        return None
    fields = {
        "page_size": page_size,
        "header_version": header_version,
        "kernel_size": kernel_size,
        "ramdisk_size": ramdisk_size,
    }
    return Validation("ok", "Android boot image header ok", None, fields)


def validate_uimage(view: FileView, pos: int) -> Optional[Validation]:
    avail = view.size - pos
    head = view.read_at(pos, 64)
    if avail < 64:
        return Validation("truncated", "uImage header truncated")
    if len(head) < 32:
        return Validation("truncated", "uImage header truncated")
    (
        magic,
        hcrc,
        _timestamp,
        payload,
        _load,
        _ep,
        _dcrc,
        os_id,
        arch_id,
        image_type,
        comp_id,
    ) = struct.unpack_from(">I6I4B", head, 0)
    if magic != 0x27051956:
        return None
    check = bytearray(head[:64])
    check[4:8] = b"\x00\x00\x00\x00"
    if (zlib.crc32(check) & 0xFFFFFFFF) != hcrc:
        return None
    if os_id > 31 or arch_id > 31 or image_type > 15 or comp_id > 15:
        return None
    name = head[32:64].split(b"\x00", 1)[0].decode("latin-1")
    fields = {
        "payload_size": payload,
        "os": os_id,
        "arch": arch_id,
        "type": image_type,
        "compression": comp_id,
        "name": name,
    }
    needed = 64 + payload
    if needed > avail:
        return Validation(
            "truncated",
            "uImage payload truncated (%d of %d bytes)" % (avail - 64, payload),
            needed,
            fields,
        )
    return Validation("ok", "uImage header CRC ok", needed, fields)


def validate_dtb(view: FileView, pos: int) -> Optional[Validation]:
    avail = view.size - pos
    head = view.read_at(pos, 40)
    if avail < 40:
        return Validation("truncated", "DTB header truncated")
    (
        _magic,
        total_size,
        off_struct,
        off_strings,
        off_rsvmap,
        version,
        last_comp,
        _boot_cpuid,
        size_strings,
        size_struct,
    ) = struct.unpack(">10I", head)
    if total_size < 40 or version not in (16, 17) or last_comp > 17:
        return None
    if off_struct % 4 != 0 or size_struct == 0 or size_struct % 4 != 0:
        return None
    if off_struct < 40 or off_strings < 40 or off_rsvmap < 40:
        return None
    if off_struct + size_struct > total_size or off_strings + size_strings > total_size:
        return None
    if off_rsvmap + 16 > total_size:
        return None
    fields = {
        "total_size": total_size,
        "version": version,
        "size_struct": size_struct,
        "size_strings": size_strings,
    }
    if total_size > avail:
        return Validation("truncated", "DTB blob truncated", total_size, fields)
    return Validation("ok", "DTB header ok", total_size, fields)


def validate_trx(view: FileView, pos: int) -> Optional[Validation]:
    avail = view.size - pos
    head = view.read_at(pos, 32)
    if avail < 16:
        return Validation("truncated", "TRX header truncated")
    _magic, length, crc, flag_version = struct.unpack_from("<4sIII", head, 0)
    if flag_version in (1, 2):
        version = flag_version
    else:
        version = flag_version >> 16
    if version not in (1, 2):
        return None
    header_size = 28 if version == 1 else 32
    if avail < header_size:
        return Validation("truncated", "TRX header truncated")
    if length < header_size:
        return None
    fields = {"version": version, "header_size": header_size, "length": length}
    if length > avail:
        return Validation("truncated", "TRX image truncated", length, fields)
    calc = view.crc32(pos + 12, length - 12)
    if calc != crc:
        return Validation("suspect", "TRX CRC32 mismatch", length, fields)
    return Validation("ok", "TRX CRC32 ok", length, fields)


def validate_iso9660(view: FileView, pos: int) -> Optional[Validation]:
    orig = view.read_at(pos + 0x8000, 2048)
    if len(orig) < 136:
        return Validation("truncated", "ISO 9660 primary volume descriptor truncated")
    if orig[0] != 1 or orig[6] != 1 or orig[1:6] != b"CD001":
        return None
    block_le = struct.unpack_from("<I", orig, 128)[0]
    block_be = struct.unpack_from(">I", orig, 132)[0]
    if block_le != block_be or block_le not in (512, 1024, 2048, 4096):
        return None
    if len(orig) < 136:
        return None
    space_le = struct.unpack_from("<I", orig, 80)[0]
    space_be = struct.unpack_from(">I", orig, 84)[0]
    if space_le != space_be or space_le == 0:
        return None
    fields = {
        "block_size": block_le,
        "volume_space_size": space_le,
        "volume_id": orig[40:72].decode("ascii", "replace").rstrip(" \x00"),
    }
    return Validation("ok", "ISO 9660 primary volume descriptor", None, fields)


def validate_png(view: FileView, pos: int) -> Optional[Validation]:
    avail = view.size - pos
    head = view.read_at(pos, 33)
    if avail < 8:
        return Validation("truncated", "PNG signature truncated")
    if len(head) < 33:
        return Validation("truncated", "PNG IHDR chunk truncated")
    length = struct.unpack_from(">I", head, 8)[0]
    if length != 13 or head[12:16] != b"IHDR":
        return None
    width, height = struct.unpack_from(">II", head, 16)
    bit_depth, color_type, compression, filter_method, interlace = head[24:29]
    if width == 0 or height == 0:
        return None
    if bit_depth not in (1, 2, 4, 8, 16) or color_type not in (0, 2, 3, 4, 6):
        return None
    valid_depths = {
        0: (1, 2, 4, 8, 16),
        2: (8, 16),
        3: (1, 2, 4, 8),
        4: (8, 16),
        6: (8, 16),
    }
    if bit_depth not in valid_depths[color_type]:
        return None
    if compression != 0 or filter_method != 0 or interlace not in (0, 1):
        return None
    stored_crc = struct.unpack_from(">I", head, 29)[0]
    calc_crc = zlib.crc32(head[12:29]) & 0xFFFFFFFF
    fields = {"width": width, "height": height, "bit_depth": bit_depth}
    if calc_crc != stored_crc:
        return Validation("suspect", "PNG IHDR CRC mismatch", None, fields)
    return Validation("ok", "PNG IHDR CRC ok", None, fields)


def validate_jpeg(view: FileView, pos: int) -> Optional[Validation]:
    avail = view.size - pos
    head = view.read_at(pos, 6)
    if len(head) < 4:
        return Validation("truncated", "JPEG marker truncated")
    marker = head[3]
    if not (0xE0 <= marker <= 0xEF or marker in (0xDB, 0xFE)):
        return None
    if len(head) < 6:
        return Validation("truncated", "JPEG segment length truncated")
    length = (head[4] << 8) | head[5]
    if length < 2:
        return None
    segment_end = 4 + length
    if segment_end > avail:
        return Validation("truncated", "JPEG segment truncated")
    if segment_end + 2 > avail:
        return Validation("truncated", "JPEG next marker truncated")
    nxt = view.read_at(pos + segment_end, 2)
    if len(nxt) < 2 or nxt[0] != 0xFF or nxt[1] == 0x00:
        return None
    return Validation(
        "ok",
        "JPEG marker 0x%02x segment %d" % (marker, length),
        None,
        {"marker": "0x%02x" % marker},
    )


def validate_pdf(view: FileView, pos: int) -> Optional[Validation]:
    avail = view.size - pos
    head = view.read_at(pos, 16)
    if len(head) < 8:
        return Validation("truncated", "PDF version truncated")
    version = head[5:8]
    if version not in PDF_VERSIONS:
        return None
    idx = 8
    spaces = 0
    while idx < len(head) and head[idx] in (0x20, 0x09) and spaces < 8:
        idx += 1
        spaces += 1
    if idx >= len(head):
        return Validation("truncated", "PDF header line terminator missing")
    if head[idx] not in (0x0A, 0x0D):
        return None
    search_start = pos + idx
    window_end = min(view.size, search_start + PDF_EOF_SEARCH_WINDOW)
    eof = view.find(b"%%EOF", search_start, window_end)
    if eof < 0:
        # A real but truncated PDF has some body structure; a bare header in
        # prose does not and should not produce a finding.
        body = view.find(b" obj", search_start, window_end)
        if body < 0:
            body = view.find(b"xref", search_start, window_end)
        if body >= 0:
            return Validation("truncated", "PDF header present but %%EOF is missing")
        return None
    body = view.find(b" obj", search_start, eof)
    if body < 0:
        body = view.find(b"xref", search_start, eof)
    if body < 0 and eof - pos < 64:
        return None
    return Validation(
        "ok",
        "PDF version %s" % version.decode("ascii"),
        eof + 5 - pos,
        {"version": version.decode("ascii")},
    )


def validate_sqlite(view: FileView, pos: int) -> Optional[Validation]:
    avail = view.size - pos
    head = view.read_at(pos, 100)
    if avail < 16:
        return Validation("truncated", "SQLite header truncated")
    if len(head) < 100:
        return Validation("truncated", "SQLite database header truncated")
    raw = struct.unpack_from(">H", head, 16)[0]
    page_size = 65536 if raw == 1 else raw
    if page_size < 512 or page_size > 65536 or (page_size & (page_size - 1)):
        return None
    if head[18] not in (1, 2) or head[19] not in (1, 2):
        return None
    if head[20] != 0 or head[21:24] != bytes((64, 32, 32)):
        return None
    schema_format = struct.unpack_from(">I", head, 44)[0]
    if schema_format not in (1, 2, 3, 4):
        return None
    encoding = struct.unpack_from(">I", head, 56)[0]
    if encoding not in (1, 2, 3):
        return None
    page_count = struct.unpack_from(">I", head, 28)[0]
    if page_count:
        needed = page_count * page_size
        if needed > avail:
            return Validation(
                "truncated",
                "SQLite database truncated",
                needed,
                {"page_size": page_size, "page_count": page_count},
            )
        return Validation(
            "ok",
            "SQLite page size %d" % page_size,
            needed,
            {"page_size": page_size, "page_count": page_count},
        )
    return Validation(
        "ok",
        "SQLite page size %d" % page_size,
        None,
        {"page_size": page_size, "page_count": page_count},
    )


# ---------------------------------------------------------------------------
# Table
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Signature:
    magic: bytes
    type: str
    label: str
    extractable: bool
    validate: Callable[[FileView, int], Optional[Validation]]
    magic_offset: int = 0


SIGNATURES: Tuple[Signature, ...] = (
    # Extractable
    Signature(b"\x1f\x8b\x08", "gzip", "gzip compressed stream", True, validate_gzip),
    Signature(b"\xfd7zXZ\x00", "xz", "XZ compressed stream", True, validate_xz),
    Signature(b"BZh", "bzip2", "bzip2 compressed stream", True, validate_bzip2),
    Signature(b"PK\x03\x04", "zip", "ZIP archive", True, validate_zip),
    Signature(
        b"ustar",
        "tar",
        "POSIX tar archive",
        True,
        validate_tar,
        magic_offset=TAR_MAGIC_OFFSET,
    ),
    Signature(b"hsqs", "squashfs", "SquashFS v4 (little-endian)", True, validate_squashfs),
    Signature(b"sqsh", "squashfs", "SquashFS v4 (big-endian)", True, validate_squashfs),
    Signature(b"\x45\x3d\xcd\x28", "cramfs", "CramFS", True, validate_cramfs),
    # Detected only
    Signature(b"\x28\xb5\x2f\xfd", "zstd", "Zstandard frame", False, validate_zstd),
    Signature(b"\x04\x22\x4d\x18", "lz4", "LZ4 frame", False, validate_lz4),
    Signature(b"7z\xbc\xaf\x27\x1c", "7z", "7-Zip archive", False, validate_7z),
    Signature(b"Rar!\x1a\x07", "rar", "RAR archive", False, validate_rar),
    Signature(b"UBI#", "ubi", "UBI image", False, validate_ubi),
    Signature(b"\x31\x18\x10\x06", "ubifs", "UBIFS node", False, validate_ubifs),
    Signature(b"\x85\x19", "jffs2", "JFFS2 node (little-endian)", False, validate_jffs2),
    Signature(b"\x19\x85", "jffs2", "JFFS2 node (big-endian)", False, validate_jffs2),
    Signature(b"ANDROID!", "android-boot", "Android boot image", False, validate_android),
    Signature(
        b"\x27\x05\x19\x56", "uimage", "U-Boot legacy uImage", False, validate_uimage
    ),
    Signature(b"\xd0\x0d\xfe\xed", "dtb", "Flattened device tree (DTB)", False, validate_dtb),
    Signature(b"HDR0", "trx", "TRX firmware image", False, validate_trx),
    Signature(
        b"CD001",
        "iso9660",
        "ISO 9660 image",
        False,
        validate_iso9660,
        magic_offset=ISO_PVD_MAGIC_OFFSET,
    ),
    Signature(b"\x89PNG\r\n\x1a\n", "png", "PNG image", False, validate_png),
    Signature(b"\xff\xd8\xff", "jpeg", "JPEG image", False, validate_jpeg),
    Signature(b"%PDF-", "pdf", "PDF document", False, validate_pdf),
    Signature(b"SQLite format 3\x00", "sqlite", "SQLite database", False, validate_sqlite),
)

SIGNATURES_BY_MAGIC: Dict[bytes, Tuple[Signature, ...]] = {}
for _sig in SIGNATURES:
    SIGNATURES_BY_MAGIC[_sig.magic] = SIGNATURES_BY_MAGIC.get(_sig.magic, ()) + (_sig,)

# Human-readable names used by extractors/exceptions.
TYPE_LABELS = {sig.type: sig.label for sig in SIGNATURES}
