"""The Issue record and its JSON form (one object per line in the database file)."""
from dataclasses import dataclass, field
from typing import List, Optional

STATUSES = ("open", "closed")
PRIORITIES = ("low", "normal", "high", "urgent")
DEFAULT_PRIORITY = "normal"


@dataclass
class Issue:
    id: int
    title: str
    status: str = "open"
    assignee: Optional[str] = None
    labels: List[str] = field(default_factory=list)
    priority: str = DEFAULT_PRIORITY

    def to_dict(self):
        """The record as stored in the database (and printed by `list --json`)."""
        return {"id": self.id, "title": self.title, "status": self.status, "priority": self.priority,
                "assignee": self.assignee, "labels": list(self.labels)}

    @classmethod
    def from_dict(cls, d):
        """Build an Issue from a stored record; optional keys may be missing in old files."""
        return cls(id=int(d["id"]), title=d["title"], status=d.get("status", "open"),
                   assignee=d.get("assignee"), labels=list(d.get("labels") or []),
                   priority=d.get("priority") or DEFAULT_PRIORITY)
