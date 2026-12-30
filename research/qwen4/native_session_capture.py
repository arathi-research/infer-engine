"""Descriptor-pinned output-only captures for private native sessions."""
from pathlib import Path

import native_study_capture as capture


def seal(folder: Path) -> dict[str, str]:
    """Seal the worker output after successful exit and drain."""
    return capture._seal(folder, {'output': ('output.jsonl', 4 << 20)})


def read(folder: Path, seals: dict[str, str]) -> dict[str, bytes]:
    """Return the authenticated output from the pinned capture file."""
    return capture._read(folder, seals, {'output': ('output.jsonl', 4 << 20)})
