"""Tracker adapters, profiles, selection, and runtime construction."""

from execution_runtime.tracker.adapter import GMTTrackerAdapter, TrackerAdapter, TrackerSpec

__all__ = [
    "CompatibilityMatrix",
    "GMTTrackerAdapter",
    "TrackerAdapter",
    "TrackerFactory",
    "TrackerRegistry",
    "TrackerRouter",
    "TrackerSpec",
]


def __getattr__(name):
    # ponytail: keep isolated tracker workers free of GMT's PyTorch dependency.
    if name in {"CompatibilityMatrix", "TrackerFactory", "TrackerRegistry", "TrackerRouter"}:
        from execution_runtime.tracker import registry

        return getattr(registry, name)
    raise AttributeError(name)
