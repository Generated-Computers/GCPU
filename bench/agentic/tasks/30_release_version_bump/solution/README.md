# tinyqueue

A small priority queue with an optional size limit and custom key functions.

    pip install tinyqueue==2.4.0

```python
from tinyqueue import TinyQueue

q = TinyQueue([5, 1, 3], maxsize=10)
q.push(2)
q.pop()        # 1
q.peek_n(2)    # [2, 3]
```

See `CHANGELOG.md` for the release history and `docs/` for the Sphinx docs.

Run the tests with `python3 -m unittest discover -s tests`
