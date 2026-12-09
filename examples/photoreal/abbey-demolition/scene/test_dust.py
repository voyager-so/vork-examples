"""Run with python -m unittest test_dust from the Abbey scene directory."""
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np


class DustProducerTest(unittest.TestCase):
    def test_impact_builds_smoke_producer(self):
        scene = Path(__file__).resolve().parent
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp)
            np.savez(work / "motion.npz", impacts=[[0.2, 0, 10, 1, 2, 3]])
            request = {
                "options": {"body": [{"mass": 100, "translation": [1, 2, 3]}]},
                "scene": {"buffers": {"release": {"data": [0]}}},
            }
            (work / "request.json").write_text(json.dumps(request))
            (work / "events.json").write_text(json.dumps({"events": []}))
            subprocess.run([sys.executable, scene / "dust.py", work, "1"], cwd=scene, check=True)
            producer = json.loads((work / "dust/producer.json").read_text())
            for name in ("dust_source_0", "dust_modifier", "dust_forces"):
                inputs = producer["materials"][name]["inputs"]
                self.assertEqual(inputs["count"], 1)
                self.assertEqual(inputs["ppos"], {"buffer": "ppos"})
                self.assertEqual(inputs["ppar"], {"buffer": "ppar"})
