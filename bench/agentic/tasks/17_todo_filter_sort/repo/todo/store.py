"""JSON file storage for tasks."""
import json
import os

from .model import DATE, Task


class Store:
    def __init__(self, path):
        self.path = path
        self._tasks = {}
        if os.path.exists(path):
            with open(path) as f:
                for d in json.load(f):
                    t = Task.from_dict(d)
                    self._tasks[t.id] = t

    def save(self):
        with open(self.path, "w") as f:
            json.dump([t.to_dict() for t in self.all()], f, indent=1)

    def add(self, title, priority=2, due=None, tags=()):
        if priority not in (1, 2, 3):
            raise ValueError("priority must be 1, 2 or 3")
        if due is not None and not DATE.fullmatch(due):
            raise ValueError("due must be YYYY-MM-DD")
        t = Task(max(self._tasks, default=0) + 1, title, priority, due, list(tags))
        self._tasks[t.id] = t
        self.save()
        return t

    def get(self, task_id):
        try:
            return self._tasks[task_id]
        except KeyError:
            raise KeyError("no task %d" % task_id) from None

    def complete(self, task_id):
        self.get(task_id).done = True
        self.save()

    def remove(self, task_id):
        self.get(task_id)
        del self._tasks[task_id]
        self.save()

    def all(self):
        """All tasks ordered by id."""
        return [self._tasks[i] for i in sorted(self._tasks)]
