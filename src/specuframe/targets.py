"""Optional click validator for adapters with stable control identities."""

from dataclasses import dataclass

from .candidates import Check


@dataclass(frozen=True)
class Target:
    key: str
    bounds: tuple[int, int, int, int]
    enabled: bool = True
    selected: bool = False


@dataclass(frozen=True)
class Screen:
    # Include the app and the active page/modal in this identity.
    page: str
    targets: tuple[Target, ...]

    def hit(self, x: float, y: float) -> Target | None:
        hits = []
        for target in self.targets:
            left, top, right, bottom = target.bounds
            if left <= x < right and top <= y < bottom:
                hits.append(target)
        return hits[0] if len(hits) == 1 else None


def stable_click(check: Check) -> bool:
    """Check the actual hit at the same normalized point in both observations."""
    if check.action.get("action") != "click":
        return False
    before, after = check.request.observation.data, check.latest.data
    if not isinstance(before, Screen) or not isinstance(after, Screen) or before.page != after.page:
        return False
    point = check.action.get("coordinate")
    if not isinstance(point, (tuple, list)) or len(point) != 2:
        return False
    if not all(type(v) in (float, int) and 0 <= v <= 1000 for v in point):
        return False
    old, new = before.hit(*point), after.hit(*point)
    return bool(
        old and new and old.enabled and new.enabled
        and old.key and old.key == new.key and old.selected == new.selected
    )
