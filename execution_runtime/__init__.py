"""Trajectory preparation, transitions, tracking, monitoring and recovery."""

__all__ = ["HarnessOrchestrator", "SkillResolver"]


def __getattr__(name):
    if name == "HarnessOrchestrator":
        from execution_runtime.orchestrator import HarnessOrchestrator

        return HarnessOrchestrator
    if name == "SkillResolver":
        from execution_runtime.skill_resolver import SkillResolver

        return SkillResolver
    raise AttributeError(name)
