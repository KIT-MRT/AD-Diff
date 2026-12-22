"""Tiny string -> class registries so YAML `method:` keys select implementations.

    @EMBEDDERS.register("dinov3_hub")
    class DINOv3HubEmbedder(ImageEmbedder): ...
    cls = EMBEDDERS.get("dinov3_hub")       # KeyError with the list of valid names on a typo
"""
from typing import Callable, Dict, Type


class Registry:
    def __init__(self, kind: str):
        self.kind = kind
        self._items: Dict[str, Type] = {}

    def register(self, name: str) -> Callable[[Type], Type]:
        def deco(cls):
            if name in self._items and self._items[name] is not cls:
                raise ValueError(f"{self.kind} registry: {name!r} already registered to {self._items[name]!r}")
            self._items[name] = cls
            cls.registry_name = name
            return cls
        return deco

    def get(self, name: str) -> Type:
        try:
            return self._items[name]
        except KeyError:
            raise KeyError(f"unknown {self.kind} {name!r}; valid: {sorted(self._items)}") from None

    def names(self):
        return sorted(self._items)

    def __contains__(self, name: str) -> bool:
        return name in self._items


EMBEDDERS = Registry("embedding.method")
DESCRIBERS = Registry("description.method")
