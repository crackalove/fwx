"""Shared unittest utilities (no test discovery here)."""

from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path
from typing import Any, Dict, List, Optional

from fwx.extract import extract_file
from fwx.models import Limits


class TempDirTestCase(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory(prefix="fwx-test-")
        self.root = Path(self._tmp.name)
        self._counter = 0

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def write_input(self, data: bytes, name: str = "input.bin") -> Path:
        path = self.root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        return path

    def extract(
        self,
        data: bytes,
        *,
        limits: Optional[Limits] = None,
        overwrite: bool = False,
        name: str = "input.bin",
        out_name: Optional[str] = None,
    ) -> Dict[str, Any]:
        self._counter += 1
        input_path = self.write_input(data, name)
        out_name = out_name or ("out_%d" % self._counter)
        output_dir = self.root / out_name
        return extract_file(
            str(input_path),
            str(output_dir),
            limits or Limits(),
            overwrite=overwrite,
        )

    def out_dir(self, report: Dict[str, Any], out_name: str) -> Path:
        return self.root / out_name

    def artifact_bytes(self, report: Dict[str, Any], out_dir: Path, index: int = 0) -> bytes:
        return (out_dir / report["files"][index]["output_path"]).read_bytes()

    def all_part_files(self) -> List[str]:
        return [str(p) for p in self.root.rglob("*.part")]

    def assert_no_temp_files(self) -> None:
        self.assertEqual(self.all_part_files(), [])

    def assert_inside(self, out_dir: Path, relative_path: str) -> Path:
        target = out_dir / relative_path
        real_root = os.path.realpath(str(out_dir))
        real_target = os.path.realpath(str(target))
        self.assertEqual(
            os.path.commonpath([real_root, real_target]),
            real_root,
            "path escaped output directory: %s" % relative_path,
        )
        self.assertTrue(target.is_file())
        return target
