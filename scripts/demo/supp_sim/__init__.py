"""Supplementary-video simulation clips rendered from logged CHOREO rollouts (read-only)."""
import os

os.environ.setdefault("MUJOCO_GL", "egl")  # offscreen; must be set before mujoco is imported
