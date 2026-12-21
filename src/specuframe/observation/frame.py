"""One matched frame, including the geometry used when issuing an action."""

from dataclasses import dataclass, field
from time import monotonic


@dataclass(frozen=True)
class Frame:
    image: bytes = field(repr=False, default=b"")
    tree: dict | None = None
    size: tuple = (0, 0)
    captured_at: float = field(default_factory=monotonic)
    metrics: dict = field(default_factory=dict)

    def save(self, directory, n, review=False, source=False):
        row = dict(ui_tree=self.tree, original_size=list(self.size))
        if self.image:
            from ..common.images import file_screenshot, screenshot_name

            fmt = "image/jpeg" if self.image.startswith(b"\xff\xd8") else "image/png"
            path = directory / screenshot_name(n, {"mime_type": fmt}, review=review)
            if source:
                path = path.with_name("source_" + path.name)
            path.write_bytes(self.image)
            row["screenshot"] = file_screenshot(path)
        return row
