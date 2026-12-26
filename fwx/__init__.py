"""fwx - recursive embedded firmware/container extractor."""

from __future__ import annotations

from .extract import extract_file, list_findings, scan_file, scan_input
from .models import VERSION
from .scanner import scan_view

__version__ = VERSION

__all__ = [
    "VERSION",
    "__version__",
    "extract_file",
    "list_findings",
    "scan_file",
    "scan_input",
    "scan_view",
]
