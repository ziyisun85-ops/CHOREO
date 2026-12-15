"""Qpos, RL and Diffusion sources converted to the common Skill format."""

__all__ = ["SourceAdapterAgent", "Skill", "load_skill", "save_skill"]


def __getattr__(name):
    if name == "SourceAdapterAgent":
        from source_adapter.agent import SourceAdapterAgent

        return SourceAdapterAgent
    if name in {"Skill", "load_skill", "save_skill"}:
        from source_adapter import skill

        return getattr(skill, name)
    raise AttributeError(name)
