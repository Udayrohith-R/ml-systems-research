"""Versioned map from SAE feature index to a policy category."""

from __future__ import annotations

import threading
from collections.abc import Mapping


class SafetyFeatureRegistry:
    """Thread-safe, versioned feature set. Every mutation bumps ``version``."""

    def __init__(self, features: Mapping[int, str] | None = None) -> None:
        self._lock = threading.Lock()
        self._features: dict[int, str] = {}
        self._version = 0
        if features:
            self.register(features)

    def register(self, features: Mapping[int, str]) -> None:
        with self._lock:
            for idx in features:
                if int(idx) < 0:
                    raise ValueError(f"Negative feature index {idx}")
            self._features.update({int(k): str(v) for k, v in features.items()})
            self._version += 1

    def deregister_category(self, category: str) -> None:
        with self._lock:
            self._features = {k: v for k, v in self._features.items() if v != category}
            self._version += 1

    def snapshot(self) -> dict[int, str]:
        with self._lock:
            return dict(self._features)

    @property
    def version(self) -> int:
        return self._version

    def __len__(self) -> int:
        return len(self._features)
