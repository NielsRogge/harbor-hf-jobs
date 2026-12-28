"""Look up ordered run parts and historical snapshots without rescanning a traces dataset."""

import re


class RunIndex:
    def __init__(self, names: set[str]):
        self.names = names
        self._parts: dict[str, list[str]] = {}
        self._segments: dict[str, list[str]] = {}
        self._reruns: dict[str, list[str]] = {}
        for name in names:
            if match := re.search(r"-(seg|auto)?(\d+)$", name):
                groups = {"seg": self._segments, "auto": self._reruns}.get(match[1], self._parts)
                groups.setdefault(name[:match.start()], []).append(name)
        for groups in (self._parts, self._segments, self._reruns):
            for runs in groups.values():
                runs.sort(key=lambda x: (int(x.rsplit("-", 1)[1].removeprefix("seg").removeprefix("auto")), x))

    def expand(self, patterns: list[str], key: str) -> list[str]:
        """Match in pattern order. A trailing [n] also admits numbered parts, in numeric order."""
        out = []
        for pattern in patterns:
            base = pattern.removesuffix("[n]").replace("{k}", key)
            if base in self.names:
                out.append(base)
            if pattern.endswith("[n]"):
                out.extend(self._parts.get(base, []))
        return out

    def with_segments(self, run: str) -> list[str]:
        """Read snapshots of earlier jobs before the relaunch that replaced them."""
        return [*self._segments.get(run, []), run]

    def with_reruns(self, runs: list[str]) -> list[str]:
        """Each run, then the reruns of its crashed tasks (<run>-auto<n>, scripts/auto_rerun.py), oldest first."""
        return [y for x in runs for y in (x, *self._reruns.get(x, []))]
