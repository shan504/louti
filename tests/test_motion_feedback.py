"""Only correlate replies to requests actually issued by this gate."""
import unittest
from louti_bringup.motion_feedback import MotionFeedback


class MotionFeedbackTests(unittest.TestCase):
    def test_publish_is_not_reported_as_robot_acknowledgement(self):
        trace = MotionFeedback()
        trace.sent(123, 1008, (.2, 0., .1), 10.)
        status = trace.status(10.1)
        self.assertEqual(status['api_sent_command'], [.2, 0., .1])
        self.assertEqual(status['api_sent_count'], 1)
        self.assertIsNone(status['api_response_code'])
        self.assertFalse(trace.response(999, 1008, 0, 10.2))
        self.assertFalse(trace.response(123, 1003, 0, 10.2))
        self.assertTrue(trace.response(123, 1008, 3100, 10.2))
        self.assertEqual(trace.status(10.3)['api_response_code'], 3100)
        self.assertFalse(trace.response(123, 1008, 0, 10.3))

    def test_late_responses_and_memory_are_bounded(self):
        trace = MotionFeedback()
        trace.sent(1, 1008, (.2, 0., 0.), 1.)
        self.assertFalse(trace.response(1, 1008, 0, 6.001))
        for index in range(300):
            trace.sent(index+2, 1008, (.2, 0., 0.), 10.+index*.02)
        self.assertEqual(len(trace.pending), 256)
        self.assertFalse(trace.response(2, 1008, 0, 16.))
        self.assertTrue(trace.response(301, 1008, 0, 16.))


if __name__ == '__main__':
    unittest.main()
