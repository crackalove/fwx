"""Read-only, bounded random access to a file (mmap-backed where possible)."""

from __future__ import annotations

import hashlib
import mmap
import os
import zlib
from typing import Optional, Union

_CRC_CHUNK = 1024 * 1024


class FileView:
    """A read-only byte view over a file.

    Large inputs are mapped with mmap rather than copied into Python memory.
    Every read is bounded and returns at most the requested slice.
    """

    def __init__(self, path: str) -> None:
        self.path = path
        self._fh = open(path, "rb")
        try:
            self.size = os.fstat(self._fh.fileno()).st_size
            self._mm: Optional[mmap.mmap] = None
            if self.size > 0:
                try:
                    self._mm = mmap.mmap(
                        self._fh.fileno(), 0, access=mmap.ACCESS_READ
                    )
                    self._buffer: Union[mmap.mmap, bytes] = self._mm
                except (OSError, ValueError):
                    self._mm = None
                    self._buffer = b""
            else:
                self._buffer = b""
        except BaseException:
            self._fh.close()
            raise

    @property
    def buffer(self) -> Union[mmap.mmap, bytes]:
        """Buffer usable by ``re`` for a single-pass signature scan."""

        return self._buffer

    @property
    def mapped(self) -> bool:
        return self._mm is not None

    def read_at(self, offset: int, length: int) -> bytes:
        if length <= 0 or offset < 0 or offset >= self.size:
            return b""
        end = offset + length
        if end > self.size:
            end = self.size
        if self._mm is not None:
            return self._mm[offset:end]
        # Fallback for platforms/filesystems where mmap is unavailable.
        if not self._buffer and self.size > 0:
            self._fh.seek(offset)
            return self._fh.read(end - offset)
        return bytes(self._buffer[offset:end])

    def find(self, needle: bytes, start: int = 0, end: Optional[int] = None) -> int:
        if self._mm is None and not self._buffer:
            if self.size == 0 or start >= self.size:
                return -1
            # Fallback: bounded chunked search.
            return self._find_chunked(needle, start, end)
        buf = self._buffer
        limit = self.size if end is None else min(end, self.size)
        if start < 0:
            start = 0
        if start + len(needle) > limit:
            return -1
        return buf.find(needle, start, limit)

    def _find_chunked(
        self, needle: bytes, start: int, end: Optional[int]
    ) -> int:
        if not needle:
            return start
        limit = self.size if end is None else min(end, self.size)
        pos = max(0, start)
        overlap = len(needle) - 1
        chunk = 1024 * 1024
        while pos < limit:
            piece = self.read_at(pos, min(chunk + overlap, limit - pos))
            found = piece.find(needle)
            if found >= 0:
                return pos + found
            advance = len(piece) - overlap
            if advance <= 0:
                break
            pos += advance
        return -1

    def crc32(self, offset: int, length: int) -> int:
        crc = 0
        pos = offset
        remaining = max(0, min(length, self.size - offset))
        while remaining > 0:
            take = min(_CRC_CHUNK, remaining)
            data = self.read_at(pos, take)
            if not data:
                break
            crc = zlib.crc32(data, crc)
            pos += len(data)
            remaining -= len(data)
        return crc & 0xFFFFFFFF

    def sha256(self) -> str:
        digest = hashlib.sha256()
        pos = 0
        while pos < self.size:
            data = self.read_at(pos, _CRC_CHUNK)
            if not data:
                break
            digest.update(data)
            pos += len(data)
        return digest.hexdigest()

    def close(self) -> None:
        mm = self._mm
        self._mm = None
        self._buffer = b""
        if mm is not None:
            try:
                mm.close()
            except (BufferError, OSError):
                pass
        try:
            self._fh.close()
        except OSError:
            pass

    def __enter__(self) -> "FileView":
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass
