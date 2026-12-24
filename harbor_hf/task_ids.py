"""Resolve Harbor's truncated trial names against the selected benchmark tasks."""

from collections import Counter


class TaskIds:
    def __init__(self, ids: list[str]):
        self.ids = ids
        self._counts = Counter(ids)

    def matches(self, name: str) -> list[str]:
        """An exact ID takes precedence even when it's also a prefix of other IDs."""
        if name in self._counts:
            return [name] * self._counts[name]
        return [task for task in self.ids if task.startswith(name)]

    def resolve(self, name: str) -> str | None:
        matches = self.matches(name)
        return matches[0] if len(matches) == 1 else None
