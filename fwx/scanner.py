"""Signature scanning over an mmap-backed file view."""

from __future__ import annotations

import re
from typing import Dict, Iterator, List, Optional, Set, Tuple

from .fileview import FileView
from .models import Candidate, ScanOutcome, Validation
from .signatures import (
    ISO_PVD_MAGIC_OFFSET,
    SIGNATURES,
    SIGNATURES_BY_MAGIC,
    Signature,
)

# Hard ceiling so a pathological file full of valid headers cannot consume
# unbounded memory. The report records that the scan was capped.
MAX_SCAN_CANDIDATES = 50000

# Offset span between a magic match and the start of its container.
_MAX_MAGIC_OFFSET = max(sig.magic_offset for sig in SIGNATURES)
_PATTERN_MAGICS = sorted(SIGNATURES_BY_MAGIC.keys(), key=lambda m: (-len(m), m))
_SCAN_REGEX = re.compile(b"|".join(re.escape(m) for m in _PATTERN_MAGICS))


def _iter_matches(view: FileView) -> Iterator[Tuple[int, bytes]]:
    buf = view.buffer
    if view.mapped or view.size == 0:
        for match in _SCAN_REGEX.finditer(buf):
            yield match.start(), match.group(0)
        return
    # Rare fallback: mmap unavailable and FileView uses chunked reads.
    chunk = 4 * 1024 * 1024
    overlap = _MAX_MAGIC_OFFSET + 64
    pos = 0
    last_end = -1
    while pos < view.size:
        piece = view.read_at(pos, chunk + overlap)
        if not piece:
            break
        for match in _SCAN_REGEX.finditer(piece):
            absolute = pos + match.start()
            if absolute <= last_end:
                continue
            # Only yield matches whose magic actually starts inside this chunk;
            # the overlap region is scanned by the next iteration.
            if match.start() >= chunk:
                continue
            last_end = absolute
            yield absolute, match.group(0)
        pos += chunk


def scan_view(view: FileView, max_candidates: int = MAX_SCAN_CANDIDATES) -> ScanOutcome:
    """Find and validate every embedded-container candidate in ``view``."""

    outcome = ScanOutcome()
    seen: Set[Tuple[int, str, int]] = set()
    cap = max(1, max_candidates)

    for magic_pos, magic in _iter_matches(view):
        for sig in SIGNATURES_BY_MAGIC.get(magic, ()):
            start = magic_pos - sig.magic_offset
            if start < 0:
                continue
            key = (start, sig.type, sig.magic_offset)
            if key in seen:
                continue
            try:
                validation: Optional[Validation] = sig.validate(view, start)
            except Exception:
                # A malformed candidate must never abort the scan.
                validation = None
            if validation is None or validation.status not in ("ok", "truncated", "suspect"):
                continue
            seen.add(key)
            outcome.candidates.append(
                Candidate(
                    offset=start,
                    magic_offset=sig.magic_offset,
                    type=sig.type,
                    label=sig.label,
                    extractable=sig.extractable,
                    status=validation.status,
                    reason=validation.reason,
                    container_size=validation.container_size,
                    fields=dict(validation.fields),
                )
            )
            if len(outcome.candidates) >= cap:
                outcome.truncated = True
                outcome.warning = (
                    "candidate limit reached (%d); remaining signatures were not scanned"
                    % cap
                )
                break
        if outcome.truncated:
            break

    outcome.candidates.sort(key=lambda c: (c.offset, c.magic_offset, c.type))
    return outcome


def scan_file(path: str, max_candidates: int = MAX_SCAN_CANDIDATES) -> ScanOutcome:
    """Open ``path`` and return validated candidates (no extraction)."""

    with FileView(path) as view:
        return scan_view(view, max_candidates=max_candidates)
