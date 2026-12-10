"""JSON file storage. File format: {"next_id": N, "tasks": [task, ...]} (see models.Task.to_dict)."""
import json
import os

from .models import Task

ENV_VAR = "TASKTRACK_STORE"
DEFAULT_FILE = "tasktrack.json"


def resolve_path(cli_value=None):
    """The task file: --store wins, then $TASKTRACK_STORE, then ./tasktrack.json."""
    return cli_value or os.environ.get(ENV_VAR) or DEFAULT_FILE


class Store:
    def __init__(self, path):
        self.path = path
        self.next_id = 1
        self.tasks = []
        if os.path.exists(path):
            with open(path, encoding="utf-8") as f:
                data = json.load(f)
            self.next_id = data.get("next_id", 1)
            self.tasks = [Task.from_dict(t) for t in data.get("tasks", [])]

    def add(self, title, due=None, tags=None):
        t = Task(self.next_id, title, "open", due, tags)
        self.next_id += 1
        self.tasks.append(t)
        return t

    def get(self, task_id):
        for t in self.tasks:
            if t.id == task_id:
                return t
        raise KeyError(task_id)

    def select(self, status="all"):
        """Tasks with the given status ("open", "done" or "all"), sorted by id."""
        return sorted((t for t in self.tasks if status == "all" or t.status == status), key=lambda t: t.id)

    def save(self):
        tmp = self.path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump({"next_id": self.next_id, "tasks": [t.to_dict() for t in self.tasks]}, f, indent=2)
            f.write("\n")
        os.replace(tmp, self.path)
