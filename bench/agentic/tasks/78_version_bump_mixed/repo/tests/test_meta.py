import configparser
import json
import os
import unittest

import meshtool
from meshtool import Mesh

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")


class MetaTest(unittest.TestCase):
    def test_python_versions_agree(self):
        cfg = configparser.ConfigParser()
        cfg.read(os.path.join(ROOT, "setup.cfg"))
        self.assertEqual(cfg["metadata"]["version"], meshtool.__version__)

    def test_web_version_agrees(self):
        with open(os.path.join(ROOT, "web", "package.json")) as f:
            self.assertEqual(json.load(f)["version"], meshtool.__version__)


class MeshTest(unittest.TestCase):
    def test_bounding_box(self):
        m = Mesh([(0, 0, 0), (1, 2, 3), (-1, 5, 0)], [(0, 1, 2)])
        self.assertEqual(m.bounding_box(), ((-1, 0, 0), (1, 5, 3)))

    def test_drop_unused(self):
        m = Mesh([(0, 0, 0), (9, 9, 9), (1, 0, 0), (0, 1, 0)], [(0, 2, 3)]).drop_unused_vertices()
        self.assertEqual(m.vertices, [(0, 0, 0), (1, 0, 0), (0, 1, 0)])
        self.assertEqual(m.faces, [(0, 1, 2)])


if __name__ == "__main__":
    unittest.main()
