"""A binary-heap priority queue."""
import heapq
import itertools


class QueueEmpty(Exception):
    pass


class QueueFull(Exception):
    pass


class TinyQueue:
    def __init__(self, items=(), key=None, maxsize=0):
        self._key = key or (lambda x: x)
        self._maxsize = maxsize
        self._counter = itertools.count()  # stable order for equal keys
        self._heap = []
        for item in items:
            self.push(item)

    def push(self, item):
        if self._maxsize and len(self._heap) >= self._maxsize:
            raise QueueFull("queue is full (maxsize=%d)" % self._maxsize)
        heapq.heappush(self._heap, (self._key(item), next(self._counter), item))

    def pop(self):
        if not self._heap:
            raise QueueEmpty("pop from an empty queue")
        return heapq.heappop(self._heap)[2]

    def peek(self):
        if not self._heap:
            raise QueueEmpty("peek at an empty queue")
        return self._heap[0][2]

    def peek_n(self, n):
        return [entry[2] for entry in heapq.nsmallest(n, self._heap)]

    def clear(self):
        self._heap = []

    def __len__(self):
        return len(self._heap)

    def __bool__(self):
        return bool(self._heap)
