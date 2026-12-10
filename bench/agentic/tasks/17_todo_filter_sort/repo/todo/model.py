"""The Task record."""
import re
from dataclasses import dataclass, field
from typing import List, Optional

DATE = re.compile(r"\d{4}-\d{2}-\d{2}")


@dataclass
class Task:
    id: int
    title: str
    priority: int = 2
    due: Optional[str] = None
    tags: List[str] = field(default_factory=list)
    done: bool = False

    def to_dict(self):
        return {"id": self.id, "title": self.title, "priority": self.priority, "due": self.due,
                "tags": list(self.tags), "done": self.done}

    @classmethod
    def from_dict(cls, d):
        return cls(d["id"], d["title"], d.get("priority", 2), d.get("due"), list(d.get("tags", [])),
                   d.get("done", False))


def format_task(t):
    """'[ ] 1 (p2) Buy milk due:2024-05-03 #home #errand'"""
    parts = ["[x]" if t.done else "[ ]", str(t.id), "(p%d)" % t.priority, t.title]
    if t.due:
        parts.append("due:" + t.due)
    parts += ["#" + tag for tag in t.tags]
    return " ".join(parts)
