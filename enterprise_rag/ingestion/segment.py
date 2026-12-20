from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class Segment:
    text: str
    page: int = -1  # 1-based page / slide number, -1 when not applicable
    section: str = ""
    kind: str = "text"  # text | table | rows | schema | figure
    progress: float | None = None  # 0..1 (best effort)
    extra: dict[str, Any] = field(default_factory=dict)  # ocr_used, vision_used, sheet, cell_range ...

    @property
    def element_type(self) -> str:
        return {"text": "prose", "rows": "table", "schema": "table"}.get(self.kind, self.kind)
