"""Locate this workspace for both source and colcon-installed entry points."""
from pathlib import Path


def workspace_root():
    for parent in Path(__file__).resolve().parents:
        if (parent / "scripts/edge_ros").is_file() and (parent / "src/alpasim_msgs").is_dir():
            return parent
    raise RuntimeError("Could not locate ros2_ws for this entry point")
