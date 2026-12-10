"""Observed plane support must not become blanket route/obstacle clearing."""
import unittest

import numpy as np

from louti_bringup.survey_follower import ObstacleCloud, SurveyFollower


class GroundBoundaryTests(unittest.TestCase):
    def anchors(self):
        return np.array([[x, y, .139] for x in (-.08, -.04, .04, .08)
                         for y in (-.08, -.04, .04, .08)])

    def check(self, points, offset=(0., 0., 0.)):
        offset = np.asarray(offset)
        cloud = ObstacleCloud(np.asarray(points)+offset, np.array([0., 0., .4])+offset)
        clear = cloud.clear(np.array([[0., 0., .4]])+offset, .22, .4,
                            np.array([[-.3, 0., .4], [.3, 0., .4]])+offset)
        return clear, cloud

    def test_supported_millimetric_boundary_point_is_filtered_at_both_floor_heights(self):
        for offset in ((0., 0., 0.), (3., 2., 3.5), (-1., 4., -.6)):
            clear, cloud = self.check(np.vstack((self.anchors(), [[0., 0., .145]])), offset)
            self.assertTrue(clear, cloud.last_check)
            self.assertEqual(cloud.last_check['ground_boundary_filtered'], 1)

    def test_real_object_above_plane_and_above_boundary_band_remains_collision(self):
        for z in (.153, .161, .3, .5):
            clear, cloud = self.check(np.vstack((self.anchors(), [[0., 0., z]])))
            self.assertFalse(clear)
            self.assertEqual(cloud.last_check['ground_boundary_filtered'], 0)
            self.assertEqual(cloud.last_check['hit_count'], 1)

    def test_no_plane_sparse_plane_or_one_sided_edge_does_not_clear(self):
        one_side = np.array([[x, y, .139] for x in (.01, .08, .16)
                            for y in (-.08, -.04, .04, .08)])
        for anchors in (np.empty((0, 3)), self.anchors()[:7], one_side):
            clear, cloud = self.check(np.vstack((anchors, [[0., 0., .145]])))
            self.assertFalse(clear)
            self.assertEqual(cloud.last_check['ground_boundary_filtered'], 0)

    def test_rough_or_steep_support_does_not_clear(self):
        rough = self.anchors()
        rough[::2, 2] -= .03
        clear, _ = self.check(np.vstack((rough, [[0., 0., .145]])))
        self.assertFalse(clear)
        steep = self.anchors()
        steep[:, 2] = .1+.4*steep[:, 0]
        cloud = ObstacleCloud(np.vstack((steep, [[0., 0., .1]])), [0., 0., .4])
        self.assertEqual(cloud.ground_boundary_support(np.arange(16), np.array([16])), set())

    def test_filter_budget_excess_is_checked_as_collision(self):
        noisy = [[i*.000001, 0., .145] for i in range(140)]
        clear, cloud = self.check(np.vstack((self.anchors(), noisy)))
        self.assertFalse(clear)
        self.assertEqual(cloud.last_check['ground_boundary_filtered'], 128)
        self.assertEqual(cloud.last_check['hit_count'], 12)

    def test_following_continues_over_supported_boundary_but_stops_for_wall(self):
        route = np.array([[0., 0., .4], [.3, 0., .4], [.6, 0., .4]])
        anchors = self.anchors()+[.3, 0., 0.]
        cloud = ObstacleCloud(np.vstack((anchors, [[.3, 0., .145]])), route[0])
        follower = SurveyFollower(route, obstacle_margin=0.)
        result = follower.tick(1., route[0], 0., cloud, enabled=True)
        self.assertTrue(result.ready, result.reason)
        self.assertGreater(result.command[0], 0.)
        wall = np.array([[.3, y, z] for y in (-.04, 0., .04) for z in (.25, .3, .35)])
        cloud = ObstacleCloud(np.vstack((anchors, wall)), route[0])
        result = follower.tick(1.05, route[0], 0., cloud, enabled=True)
        self.assertFalse(result.ready)
        self.assertEqual(result.command, (0., 0., 0.))


if __name__ == '__main__':
    unittest.main()
