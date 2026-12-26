"""Shared data models for fwx.

Kept dependency-free so every other module can import it without cycles.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

VERSION = "0.1.0"

# Findings statuses produced by the extraction pipeline.
STATUS_EXTRACTED = "extracted"
STATUS_TRUNCATED = "truncated"
STATUS_SUSPECT = "suspect"
STATUS_UNSUPPORTED = "unsupported"
STATUS_ERROR = "error"
# Only used by --list for a valid, extractable container that was not extracted.
STATUS_DETECTED = "detected"

RESULT_STATUSES = (
    STATUS_EXTRACTED,
    STATUS_TRUNCATED,
    STATUS_SUSPECT,
    STATUS_UNSUPPORTED,
    STATUS_ERROR,
)
LIST_STATUSES = RESULT_STATUSES + (STATUS_DETECTED,)

MAX_FINDING_WARNINGS = 64


@dataclass
class Validation:
    """Result of validating a magic signature at a candidate offset."""

    status: str  # "ok", "truncated" or "suspect"
    reason: str = ""
    container_size: Optional[int] = None
    fields: Dict[str, Any] = field(default_factory=dict)


@dataclass
class Candidate:
    """A validated embedded-container candidate."""

    offset: int
    magic_offset: int
    type: str
    label: str
    extractable: bool
    status: str
    reason: str = ""
    container_size: Optional[int] = None
    fields: Dict[str, Any] = field(default_factory=dict)


@dataclass
class ScanOutcome:
    candidates: List[Candidate] = field(default_factory=list)
    warning: Optional[str] = None
    truncated: bool = False


@dataclass
class Artifact:
    """A regular file that was atomically written by a finding."""

    rel_path: str  # relative to the finding's own output directory, POSIX separators
    size: int
    sha256: str


@dataclass
class ExtractionResult:
    """Mutable result filled in by format extractors."""

    status: str = STATUS_EXTRACTED
    reason: str = ""
    compressed_size: Optional[int] = None
    uncompressed_size: int = 0
    artifacts: List[Artifact] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)
    warnings_omitted: int = 0
    skipped: int = 0
    error_code: str = ""
    touched: bool = False  # an output directory or file was committed

    def warn(self, text: str) -> None:
        from .safety import sanitize_text

        clean = sanitize_text(text, max_length=400)
        if len(self.warnings) < MAX_FINDING_WARNINGS:
            self.warnings.append(clean)
        else:
            self.warnings_omitted += 1

    def add_artifact(self, artifact: Artifact) -> None:
        self.artifacts.append(artifact)
        self.uncompressed_size += artifact.size
        self.touched = True

    def refresh_size(self) -> None:
        self.uncompressed_size = sum(a.size for a in self.artifacts)


@dataclass(frozen=True)
class Limits:
    """Safety limits for one extraction run."""

    max_depth: int = 6
    max_files: int = 10000
    max_total_bytes: int = 512 * 1024 * 1024
    max_file_bytes: int = 64 * 1024 * 1024

    def as_dict(self) -> Dict[str, int]:
        return {
            "max_depth": self.max_depth,
            "max_files": self.max_files,
            "max_total_bytes": self.max_total_bytes,
            "max_file_bytes": self.max_file_bytes,
        }
