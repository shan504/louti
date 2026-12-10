"""Native DDS coexistence never treats anonymous command traffic as trusted."""
import importlib.util
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace as NS
import unittest
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src/louti_bringup'))
from louti_bringup.sport_ownership import NATIVE_NODE_NAME, SportOwnership, request_fingerprint
from louti_bringup.safety import SafetyGate


OWN = ('louti_control_gate', '/')


class RosFields(NS):
    def get_fields_and_field_types(self):
        return {name: 'test_field' for name in self.__dict__}


def request(api=1008, identity=77):
    return RosFields(header=RosFields(identity=RosFields(id=identity,api_id=api),
        lease=RosFields(id=0),policy=RosFields(priority=0,noreply=False)),
        parameter='{"x":0.1,"y":0,"z":0}',binary=[])


def writer(number, name=NATIVE_NODE_NAME, namespace='/'):
    return NS(endpoint_gid=bytes([number])+bytes(23), node_name=name, node_namespace=namespace)


def hardware_graph():
    return [writer(1, OWN[0])] + [writer(i) for i in range(2, 11)]


def ready(gate, now):
    for sensor in gate.SENSOR_NAMES:
        gate.update_sensor(sensor, now, True)
    gate.update_command(now, .1, 0., 0.)


class SportOwnershipTests(unittest.TestCase):
    def settled(self):
        watch = SportOwnership(10.)
        self.assertIn('observing', watch.update_graph(hardware_graph(), OWN, 10.))
        self.assertEqual(watch.update_graph(hardware_graph(), OWN, 12.1), '')
        return watch

    def test_nine_idle_native_endpoints_need_observation_not_ros_exclusion(self):
        watch = self.settled()
        self.assertEqual(watch.status()['native_writers'], 9)
        self.assertEqual(watch.status()['named_writers'], 1)

    def test_known_getters_and_own_stops_do_not_reset_quiet_window(self):
        watch = self.settled()
        for api in (1, 2, 2055):
            self.assertEqual(watch.observe(writer(2).endpoint_gid, api, 12.2), '')
        for api in (1008, 1003):
            fp=request_fingerprint(request(api))
            watch.remember_own(fp,12.25)
            self.assertEqual(watch.observe(writer(1).endpoint_gid, api, 12.3,fp), '')
        self.assertEqual(watch.blocking_reason(12.4), '')
        self.assertEqual(watch.read_only_requests, 3)

    def test_external_motion_stop_mode_lease_and_unknown_all_conflict(self):
        for api in (1008, 1003, 1002, 1027, 2054, 101, 102, 9999, None):
            with self.subTest(api=api):
                watch = self.settled()
                self.assertIn('external sport API', watch.observe(writer(2).endpoint_gid, api, 12.2))
                self.assertTrue(watch.blocking_reason(14.1))
                self.assertEqual(watch.blocking_reason(14.3), '')

    def test_external_control_disarms_and_quiet_recovery_cannot_rearm_itself(self):
        watch = self.settled()
        gate = SafetyGate(); ready(gate, 12.2)
        self.assertTrue(gate.arm(12.2, watch.blocking_reason(12.2))[0])
        reason = watch.observe(writer(2).endpoint_gid, 1008, 12.3)
        gate.disarm(reason)
        self.assertFalse(gate.armed)
        for i in range(3):
            self.assertEqual(gate.step(12.3+i*.02).kind, 'stop')
        ready(gate, 14.4)
        self.assertIsNone(gate.step(14.4, watch.blocking_reason(14.4)))
        self.assertFalse(gate.armed)
        self.assertTrue(gate.arm(14.4, watch.blocking_reason(14.4))[0])

    def test_uncorrelated_motion_blocks_even_when_humble_has_no_publisher_gid(self):
        watch = self.settled()
        for gid in (None, bytes(24), b'short', writer(99).endpoint_gid):
            self.assertTrue(watch.observe(gid, 1008, 12.2))

    def test_humble_exact_all_fields_correlation_is_single_use_and_expires(self):
        watch=self.settled()
        msg=request(); fp=request_fingerprint(msg)
        watch.remember_own(fp,12.2)
        self.assertEqual(watch.observe(None,1008,12.3,fp),'')
        self.assertTrue(watch.observe(None,1008,12.4,fp),'replay is external')
        watch.remember_own(fp,14.5)
        self.assertTrue(watch.observe(None,1008,15.6,fp),'expired tokens are not trusted')
        for field in ('parameter','binary','identity','lease','policy'):
            changed=request()
            if field=='parameter': changed.parameter='{"x":2}'
            elif field=='binary': changed.binary=[1]
            elif field=='identity': changed.header.identity.id+=1
            elif field=='lease': changed.header.lease.id=22
            else: changed.header.policy.priority=10
            watch.remember_own(fp,16.)
            self.assertTrue(watch.observe(None,1008,16.1,request_fingerprint(changed)),field)

    def test_foreign_gid_cannot_consume_own_token_and_readonly_does_not_need_gid(self):
        watch=self.settled(); fp=request_fingerprint(request())
        watch.remember_own(fp,12.2)
        self.assertTrue(watch.observe(writer(2).endpoint_gid,1008,12.3,fp))
        self.assertEqual(watch.observe(writer(1).endpoint_gid,1008,12.4,fp),'')
        self.assertEqual(watch.observe(None,2055,12.5),'')

    def test_idle_named_competitor_and_duplicate_gate_still_block(self):
        watch = self.settled()
        graph = hardware_graph()+[writer(11, 'farm_controller')]
        self.assertIn('another ROS', watch.update_graph(graph, OWN, 12.2))
        graph = hardware_graph()+[writer(11, OWN[0])]
        self.assertIn('exactly one', watch.update_graph(graph, OWN, 12.3))
        self.assertIn('observing', watch.update_graph(hardware_graph(), OWN, 12.4))
        self.assertEqual(watch.update_graph(hardware_graph(), OWN, 14.5), '')

    def test_new_native_endpoint_requires_a_new_observation_window(self):
        watch = self.settled()
        graph = hardware_graph()+[writer(11)]
        self.assertIn('observing', watch.update_graph(graph, OWN, 12.2))
        self.assertEqual(watch.update_graph(graph, OWN, 14.3), '')

    def test_invalid_or_duplicate_endpoint_gid_blocks(self):
        for endpoint in (writer(2), NS(node_name=NATIVE_NODE_NAME,node_namespace='/',endpoint_gid=bytes(24))):
            watch = self.settled()
            self.assertTrue(watch.update_graph(hardware_graph()+[endpoint], OWN, 12.2))


def load_gate_without_ros():
    modules = {}
    for package,names in {
        'rclpy':(), 'rclpy.node':('Node',),
        'rclpy.qos':('qos_profile_sensor_data','QoSProfile','ReliabilityPolicy'),
        'rclpy.signals':('SignalHandlerOptions',),
        'geometry_msgs.msg':('Twist',), 'nav_msgs.msg':('Odometry',),
        'sensor_msgs.msg':('PointCloud2',), 'std_msgs.msg':('Bool','String'),
        'std_srvs.srv':('SetBool',), 'unitree_api.msg':('Request','Response'),
    }.items():
        modules[package] = ModuleType(package)
        for name in names:
            setattr(modules[package],name,object if name=='Node' else Mock())
    with patch.dict(sys.modules, modules):
        spec=importlib.util.spec_from_file_location('louti_bringup.gate_under_test',
            Path(__file__).resolve().parents[1]/'src/louti_bringup/louti_bringup/control_gate.py')
        module=importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    return module.ControlGate


class GateWiringTests(unittest.TestCase):
    def test_status_samples_time_after_actuation_so_fresh_publish_age_is_positive(self):
        from louti_bringup.motion_feedback import MotionFeedback
        import json
        self.node.parameters = {'max_vx': .3}
        self.node.graph_conflict = ''
        self.node.armed_pub, self.node.status_pub = Mock(), Mock()
        self.node.measured_speed = self.node.measured_speed_at = None
        self.node.motion_feedback = MotionFeedback()
        self.node.motion_feedback.sent(1, 1008, (.3, 0., 0.), 10.0005)
        method = type(self.node).publish_status
        with patch('time.monotonic', return_value=10.001), patch.dict(method.__globals__,
                {'String':lambda **kw: NS(**kw), 'Bool':lambda **kw: NS(**kw)}):
            method(self.node, 10.)
        status = json.loads(self.node.status_pub.publish.call_args.args[0].data)
        self.assertAlmostEqual(status['api_sent_age_sec'], .0005)
        self.assertEqual(status['api_sent_command'], [.3, 0., 0.])
        self.assertEqual(status['max_vx'], .3)

    def setUp(self):
        gate_type=load_gate_without_ros()
        self.node=gate_type.__new__(gate_type)
        self.node.get_name=Mock(return_value=OWN[0])
        self.node.get_namespace=Mock(return_value=OWN[1])
        self.node.get_node_names_and_namespaces=Mock(return_value=[OWN])
        self.node.count_publishers=Mock(side_effect=lambda topic: 0 if topic=='/cmd_vel' else 1)
        self.node.get_publishers_info_by_topic=Mock(return_value=hardware_graph())
        self.node.get_subscriptions_info_by_topic=Mock(return_value=[writer(1,OWN[0]),writer(50)])
        self.node.get_logger=Mock(return_value=Mock())
        self.node.sport_ownership=SportOwnership(10.)
        self.node.sport_ownership.update_graph(hardware_graph(),OWN,10.)
        self.node.gate=SafetyGate()
        self.node.publish_actuation=Mock()
        self.node.publish_status=Mock()

    def test_observer_subscription_alone_cannot_satisfy_robot_presence(self):
        with patch('time.monotonic',return_value=12.2):
            self.assertEqual(self.node.check_graph(),'')
            self.node.get_subscriptions_info_by_topic.return_value=[writer(1,OWN[0])]
            self.assertEqual(self.node.check_graph(),'no robot sport API subscriber discovered')

    def test_request_callback_stops_immediately_and_own_stop_does_not_retrigger(self):
        ready(self.node.gate,12.2)
        self.assertTrue(self.node.gate.arm(12.2)[0])
        msg=request()
        with patch('time.monotonic',return_value=12.3):
            self.node.on_sport_request(msg)
            self.assertFalse(self.node.gate.armed)
            self.assertEqual(self.node.publish_actuation.call_args.args[0].kind,'stop')
            self.assertEqual(self.node.gate.pending_stops,2)
            msg.header.identity.api_id=1003
            self.node.sport_ownership.remember_own(request_fingerprint(msg),12.3)
            self.node.on_sport_request(msg)
            self.node.publish_actuation.assert_called_once()
            self.assertEqual(self.node.gate.pending_stops,2)

    def test_dry_external_request_never_sends_stopmove(self):
        with patch('time.monotonic',return_value=12.3):
            self.node.on_sport_request(NS(header=NS(identity=NS(api_id=1008))),NS(publisher_gid=None))
        self.node.publish_actuation.assert_called_once_with(None)
        self.assertEqual(self.node.gate.pending_stops,0)


if __name__ == '__main__':
    unittest.main()
