"""Checks for the three full-flow four-finger collision pairs."""
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "leapsim/hardware"))
import four_finger_collision as collision
from finger_clearance import FINGER_MESH_LINKS
from middle_thumb_trial import ACTIVE_SIM


class FourFingerCollisionTests(unittest.TestCase):
    def test_only_requested_three_finger_pairs_are_checked(self):
        names = [name for links in FINGER_MESH_LINKS.values() for name in links]
        implementation = SimpleNamespace(
            geometry=SimpleNamespace(geometryObjects=[SimpleNamespace(name=name) for name in names]),
            follow_pairs={})
        with patch.object(collision, 'FollowingFingerClearance', return_value=implementation) as create:
            checker = collision.FourFingerCollision(object())
        groups = {name: finger for finger, links in FINGER_MESH_LINKS.items() for name in links}
        observed = {frozenset((groups[names[a]], groups[names[b]]))
                    for a, b in checker.checker.follow_pairs[None].T}
        self.assertEqual(observed, {frozenset(pair) for pair in collision.FINGER_PAIRS})
        self.assertEqual(checker.checker.follow_pairs[None].shape, (2, 75))
        self.assertEqual(create.call_args.kwargs['margin'], .0005)

    def test_segment_checks_intermediate_points_and_trajectory_includes_return(self):
        checker = object.__new__(collision.FourFingerCollision)
        checker.clear = lambda q: not .49 < q[0] < .51
        avoidance = SimpleNamespace(quantize=lambda q, held: q)
        start = np.zeros(16)
        end = start.copy()
        end[0] = 1.
        self.assertFalse(checker.segment_clear(avoidance, start, end))

        checker.segment_clear = Mock(return_value=True)
        points = [np.full(16, i / 10.) for i in range(7)]
        plan = {'approach_path': [points[0]], 'q': points}
        self.assertTrue(checker.trajectory_clear(avoidance, start, plan))
        self.assertEqual(checker.segment_clear.call_count, 8)
        returned = checker.segment_clear.call_args.args[2]
        np.testing.assert_array_equal(returned[ACTIVE_SIM], start[ACTIVE_SIM])
        np.testing.assert_array_equal(returned[[0, 1, 2, 3, 12, 13, 14, 15]],
                                      points[-1][[0, 1, 2, 3, 12, 13, 14, 15]])


if __name__ == '__main__':
    unittest.main()
