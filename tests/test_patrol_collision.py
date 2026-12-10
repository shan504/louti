"""Extra obstacle padding must not shrink the physical robot footprint."""
import math
import ast
from pathlib import Path
from types import SimpleNamespace
import unittest

import numpy as np
import yaml

from louti_bringup.configuration import patrol_collision_radius, replay_collision_checks
from louti_bringup.survey_follower import ObstacleCloud


class PatrolCollisionTests(unittest.TestCase):
    def test_real_route_export_removes_only_replay_padding(self):
        source = Path(__file__).resolve().parents[1]/'src/louti_bringup/louti_bringup/patrol_mission.py'
        tree = ast.parse(source.read_text())
        route_dict = next(n for n in ast.walk(tree) if isinstance(n, ast.Dict)
            and any(isinstance(k, ast.Constant) and k.value == 'body_waypoints' for k in n.keys))
        for mode, expected in [('replay', .22), ('patrol', .24)]:
            node = SimpleNamespace(session='test', execution_mode=mode, collision_check_enabled=True,
                replay=None,
                map=SimpleNamespace(map_id='saved', footprint_radius_m=.22, obstacle_inflation_m=.02))
            route = eval(compile(ast.Expression(route_dict), str(source), 'eval'),
                         {'self':node, 'route_world':np.array([[0., 0., .4], [.3, 0., .4]])})
            # Round-trip the actual execution artifact consumed by the follower.
            radius = patrol_collision_radius(yaml.safe_load(yaml.safe_dump(route)))
            self.assertAlmostEqual(radius, expected)
            for lateral, clear in [(.21, False), (.23, mode == 'replay')]:
                cloud = ObstacleCloud([[0., lateral, .4]], [0., 0., .4])
                self.assertEqual(cloud.clear([[0., 0., .4]], radius, .4), clear)

    def test_supervised_policy_is_replay_only_and_does_not_accept_ambiguous_values(self):
        self.assertTrue(replay_collision_checks())
        self.assertFalse(replay_collision_checks('supervised','replay'))
        for mode, execution in [('supervised','patrol'), ('supervised','mapping'),
                                ('false','replay'), ('off','replay'), (False,'replay')]:
            with self.assertRaises(ValueError):
                replay_collision_checks(mode, execution)

    def test_two_centimetres_are_outside_the_body(self):
        self.assertAlmostEqual(patrol_collision_radius({
            'footprint_radius_m': .22, 'obstacle_inflation_m': .02}), .24)
        self.assertAlmostEqual(patrol_collision_radius({
            'footprint_radius_m': .22, 'obstacle_inflation_m': 0.}), .22)
        self.assertEqual(patrol_collision_radius({}), .25)

    def test_incomplete_or_nonphysical_policy_does_not_reach_planner(self):
        for radius, padding in ((.02, .02), (.22, -.01), (.22, math.nan),
                                (.22, math.inf), (.22, True), (.22, None)):
            with self.subTest(radius=radius, padding=padding):
                with self.assertRaises(ValueError):
                    patrol_collision_radius({'footprint_radius_m': radius,
                                              'obstacle_inflation_m': padding})


if __name__ == '__main__':
    unittest.main()
