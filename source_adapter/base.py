from abc import ABC, abstractmethod
from typing import Any

from source_adapter.skill import Skill


class SourceAdapter(ABC):
    @abstractmethod
    def convert(self, *args: Any, **kwargs: Any) -> Skill:
        """Convert a source asset into a Skill."""
        raise NotImplementedError
