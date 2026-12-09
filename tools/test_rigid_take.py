"""Regression checks for indexed pose columns and irregular recording times."""
import json
import struct
import subprocess
import sys
import tempfile
from pathlib import Path
import unittest

import numpy as np

import rigid_take


class RigidTakeTest(unittest.TestCase):
    def test_keyframe_relative_patches_preserve_other_rows_and_components(self):
        base = struct.pack('<6I', 1, 2, 3, 100, 200, 300)
        patch = struct.pack('<IhhIh', 1, -1, -32768, 0xABCD1234, 24)
        column = {'offset': 0, 'array': {'count': 2, 'components': 3}}
        expected = struct.pack('<6I', 1, 2, 3, 99, 0xABCD1234, 324)
        for magic, payload in [(b'VTAKE001', expected), (b'VTAKE002', base + patch)]:
            with self.subTest(format=magic):
                c = dict(column)
                if magic == b'VTAKE002':
                    c['patches'] = [[len(base), len(patch)]]
                footer = json.dumps(c).encode()
                archive = payload + footer + struct.pack('<Q8s', len(payload), magic)
                self.assertEqual(rigid_take.array(archive, rigid_take.footer(archive)).tobytes(), expected)

    def test_kitchen_digest_hashes_decoded_positions(self):
        tools = Path(__file__).resolve().parent
        scene = tools.parent / 'examples/photoreal/rube-goldberg-kitchen/scene'
        base = struct.pack('<3f', 1, 2, 3)
        moved = struct.pack('<3f', 1, 7, 3)
        rotation = struct.pack('<4f', 0, 0, 0, 1)
        patch = struct.pack('<Ihhfh', 0, 0, -32768, 7, 0)

        def column(name, offset, components=3):
            return {'array': {'count': 1, 'components': components, 'semantic': name}, 'offset': offset}

        with tempfile.TemporaryDirectory() as directory:
            work = Path(directory)
            for source in (scene / 'read_take.py', scene / 'digest.py', tools / 'rigid_take.py'):
                (work / source.name).write_bytes(source.read_bytes())
            digests = []
            for compact in (False, True):
                stem = 'compact' if compact else 'dense'
                payload = base + rotation
                index = len(payload)
                payload += patch if compact else moved
                position = column('TRANSLATION', 0 if compact else index)
                if compact:
                    position['patches'] = [[index, len(patch)]]
                rows = [
                    {'time': [n, 48], 'columns': [pos, column('velocity', 0), column('ROTATION', len(base), 4)]}
                    for n, pos in enumerate([column('TRANSLATION', 0), position])
                ]
                footer = json.dumps({'outputs': {'piece': rows}}).encode()
                magic = b'VTAKE002' if compact else b'VTAKE001'
                (work / (stem + '.vtake')).write_bytes(payload + footer + struct.pack('<Q8s', len(payload), magic))
                (work / (stem + '.pieces.json')).write_text('[{"node":"piece","id":[0]}]')
                (work / (stem + '.labels.json')).write_text('["body"]')
                subprocess.run([sys.executable, 'digest.py', stem, 'digest.json'], cwd=work, check=True,
                               stdout=subprocess.DEVNULL)
                digests.append(json.loads((work / 'digest.json').read_text()))
            self.assertEqual(*digests)
            self.assertNotEqual(digests[0]['bodies']['body'][0], digests[0]['bodies']['body'][-1])

    def test_clock_grid_selects_recorded_rows_across_irregular_intervals(self):
        times = np.array([0, 1, 2, 4, 8, 9, 12]) / 96
        np.testing.assert_array_equal(rigid_take.cadence(times, 24), [0, 3, 4, 6])
        np.testing.assert_array_equal(rigid_take.cadence(times, 120), np.arange(len(times)))


if __name__ == '__main__':
    unittest.main()
