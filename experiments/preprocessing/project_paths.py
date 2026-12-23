"""Locate legacy or renamed project folders using numbered levels and fixed data names."""

from pathlib import Path


def _find(project: Path, pattern: str, *, directory=False, required=True):
    root = project / "data"
    matches = [
        path for path in root.glob(pattern)
        if (path.is_dir() if directory else path.is_file())
    ]
    if len(matches) > 1:
        raise ValueError(f"Ambiguous input: {len(matches)} matches for {pattern} under {root}")
    if not matches and required:
        raise FileNotFoundError(f"Missing {pattern} under {root}")
    return matches[0] if matches else None


def inventory(project: Path):
    """Locate the event inventory by its stable filename and numbered parent folders."""
    return _find(project, "02_*/03_*/event_inventory.csv")


def native_maps(project: Path, *, required=True):
    """Locate the JRC archive without assuming a language for folder suffixes."""
    return _find(project, "01_*/JRC_Flood_Depth_Maps", directory=True, required=required)
