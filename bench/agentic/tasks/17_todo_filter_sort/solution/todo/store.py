"""JSON file storage for tasks."""
import json
import os

from .model import DATE, Task

STATUSES = {"all": lambda t: True, "open": lambda t: not t.done, "done": lambda t: t.done}
SORT_KEYS = {
    "id": lambda t: t.id,
    "priority": lambda t: (t.priority, t.id),
    "due": None,  # handled in Store.query (undated tasks last)
    "title": lambda t: (t.title.lower(), t.id),
}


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

    def query(self, status="all", tags=(), sort="id", reverse=False):
        """Tasks filtered by status ('all', 'open', 'done') and tags (all must match), sorted by sort key.

        Ties are broken by id; reverse=True reverses everything, except that undated tasks stay last for 'due'."""
        if status not in STATUSES:
            raise ValueError("unknown status: %s" % status)
        if sort not in SORT_KEYS:
            raise ValueError("unknown sort key: %s" % sort)
        tasks = [t for t in self.all() if STATUSES[status](t) and all(tag in t.tags for tag in tags)]
        if sort == "due":
            dated = sorted((t for t in tasks if t.due), key=lambda t: (t.due, t.id), reverse=reverse)
            undated = sorted((t for t in tasks if not t.due), key=lambda t: t.id, reverse=reverse)
            return dated + undated
        return sorted(tasks, key=SORT_KEYS[sort], reverse=reverse)
