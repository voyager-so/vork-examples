"""Locations of the authoring files, original downloads and prepared render inputs."""

from pathlib import Path

HERE = Path(__file__).resolve().parent
ASSETS = HERE.parent / "assets"
GENERATED = HERE.parent / "generated"
