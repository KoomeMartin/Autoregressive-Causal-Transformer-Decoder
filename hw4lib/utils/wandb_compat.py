"""Let the course submission backend import on newer wandb versions.

The backend (CMU-IDeeL/HWP2-Submission-Backend-Student-New, submission/wandb_export.py) does

    from wandb.old.summary import SummarySubDict
    ...
    if isinstance(value, SummarySubDict):   # its only use
        value = dict(value)

`wandb.old` exists in the course-pinned wandb 0.23.1 but was removed in later releases
(Kaggle ships 0.28.x), so the import fails with ModuleNotFoundError. The class is only
used to recognise nested run-summary objects and turn them into plain dicts, so the
stand-in below matches any mapping that is not already a dict. Nothing is installed or
downgraded, and when the real wandb.old exists this does nothing.
"""
import importlib.util
import sys
import types
from collections.abc import Mapping


class _NonDictMappingMeta(type):
    def __instancecheck__(cls, obj):
        return isinstance(obj, Mapping) and not isinstance(obj, dict)


class SummarySubDict(metaclass=_NonDictMappingMeta):
    """isinstance(x, SummarySubDict) is True for nested summary mappings (not plain dicts)."""


def ensure_wandb_old_summary():
    """Register wandb.old.summary if this wandb version lacks it. Returns True if added."""
    if "wandb.old.summary" in sys.modules:   # real module already imported, or shim already added
        return False
    try:
        if importlib.util.find_spec("wandb.old.summary") is not None:
            return False
    except (ModuleNotFoundError, ValueError):   # wandb.old itself is missing
        pass
    old = types.ModuleType("wandb.old")
    old.__path__ = []             # mark as a package
    summary = types.ModuleType("wandb.old.summary")
    summary.SummarySubDict = SummarySubDict
    old.summary = summary
    sys.modules["wandb.old"] = old
    sys.modules["wandb.old.summary"] = summary
    return True
