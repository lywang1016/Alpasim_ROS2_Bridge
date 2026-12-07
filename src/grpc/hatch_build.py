import runpy
from pathlib import Path

from hatchling.builders.hooks.plugin.interface import BuildHookInterface

class CustomBuildHook(BuildHookInterface):
    def initialize(self, version: str, build_data: dict) -> None:
        root = Path(self.root).resolve()
        compile_protos = runpy.run_path(str(root / "scripts/compile_protos.py"))["compile_protos"]
        compile_protos(root)
