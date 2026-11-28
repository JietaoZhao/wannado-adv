"""Isolated workspace scaffolding and CleanRL single-file attack ejection."""

from wannado.adv.workspace.intake import (
    CAPABILITY_MATRIX,
    build_preprocessing_wrapper,
    format_intake_terminal,
    inspect_assets,
    load_samples_archive,
)
from wannado.adv.workspace.interface_manager import (
    VictimInterface,
    eject_attack,
    eject_defense,
    scaffold_interface,
)

__all__ = [
    "CAPABILITY_MATRIX",
    "VictimInterface",
    "build_preprocessing_wrapper",
    "eject_attack",
    "eject_defense",
    "format_intake_terminal",
    "inspect_assets",
    "load_samples_archive",
    "scaffold_interface",
]
