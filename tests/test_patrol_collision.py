"""Extra obstacle padding must not shrink the physical robot footprint."""
import math
import unittest

from louti_bringup.configuration import patrol_collision_radius


class PatrolCollisionTests(unittest.TestCase):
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
