from webfetch import Response


class FakeTransport:
    """Plays back a script: each step is a status code (body "ok-<n>") or an exception instance to raise."""

    def __init__(self, script):
        self.script = list(script)
        self.calls = []

    def __call__(self, url, timeout):
        self.calls.append((url, timeout))
        step = self.script.pop(0)
        if isinstance(step, BaseException):
            raise step
        return Response(step, "ok-%d" % len(self.calls))
