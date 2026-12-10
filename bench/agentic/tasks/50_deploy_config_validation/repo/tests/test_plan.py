import io
import os
import unittest
from contextlib import redirect_stdout

from deployer import apply_defaults, make_plan, read_json
from deployer.cli import main

HERE = os.path.dirname(os.path.abspath(__file__))
WEB = os.path.join(HERE, "..", "examples", "web.json")


class PlanTests(unittest.TestCase):
    def test_defaults(self):
        cfg = apply_defaults({"name": "x", "region": "us-east", "image": {"repo": "r", "tag": "t"},
                              "servers": [{"host": "a", "port": 1}, {"host": "b", "port": 2}, {"host": "c", "port": 3}]})
        self.assertEqual(cfg["replicas"], 1)
        self.assertEqual(cfg["healthcheck"], {"path": "/health", "interval": 10, "timeout": 5})
        self.assertEqual([s["weight"] for s in cfg["servers"]], [0.333] * 3)

    def test_plan(self):
        lines = make_plan(apply_defaults(read_json(WEB)))
        self.assertEqual(lines, [
            "deploy registry.local/web:1.4.2 as web to eu-west (rolling, 3 replicas)",
            "  server web1.internal:8080 weight 0.5",
            "  server web2.internal:8080 weight 0.5",
            "  healthcheck /health every 10s (timeout 5s)",
            "  env LOG_LEVEL=info",
        ])

    def test_cli_plan(self):
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = main(["plan", WEB])
        self.assertEqual(rc, 0)
        self.assertTrue(buf.getvalue().startswith("deploy registry.local/web:1.4.2 as web"))


if __name__ == "__main__":
    unittest.main()
