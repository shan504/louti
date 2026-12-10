"""Read-only watcher feedback and expiration without a ROS runtime."""
import ast
import importlib.util
from pathlib import Path
import unittest

PATH = Path(__file__).resolve().parents[1]/'scripts/patrol_watch.py'
spec = importlib.util.spec_from_file_location('patrol_watch', PATH)
watch = importlib.util.module_from_spec(spec)
spec.loader.exec_module(watch)


class PatrolWatchTests(unittest.TestCase):
    def test_cleanup_route_invalid_does_not_hide_first_gate_stop_cause(self):
        state = watch.PatrolConsole()
        state.update('armed', False, 10.)
        state.update('gate', {'armed':False, 'blocking':'invalid route',
            'reason':'operator disarmed', 'last_stop':{'reason':'stale command'}}, 10.)
        line = state.rows(10.1)['gate']
        self.assertIn('首次停车原因：stale command', line)
        self.assertIn('当前阻塞：invalid route', line)
        self.assertNotIn('首次停车原因', state.rows(13.)['gate'])

    def test_missing_and_expired_true_are_unknown_and_never_report_valid(self):
        state = watch.PatrolConsole()
        self.assertIn('未收到数据', state.rows(0.)['map'])
        state.update('map_valid', True, 1.)
        state.update('armed', True, 1.)
        self.assertIn('地图定位：有效', state.rows(1.)['map'])
        self.assertIn('运动门控：已启用', state.rows(1.)['gate'])
        self.assertIn('未知（状态已过期）', state.rows(3.1)['map'])
        self.assertIn('未知（状态已过期）', state.rows(3.1)['gate'])
        self.assertIn('地图定位无数据', state.heartbeat(3.1))

    def test_click_and_start_rejection_stay_visible_without_repeated_spam(self):
        state = watch.PatrolConsole()
        state.update('mission', {'phase':'idle','total':3,'completed':0,
            'start_blockers':['旧地图定位尚未通过'], 'last_command':
            {'seq':4,'command':'start','accepted':False,'message':'请在一楼设置初始位置'}}, 1.)
        lines = state.changes(1.)
        self.assertTrue(any('开始被拒绝：请在一楼设置初始位置' in line for line in lines))
        self.assertTrue(any('0/3 点' in line for line in lines))
        self.assertIn('旧地图定位尚未通过', state.heartbeat(1.2))
        self.assertEqual(state.changes(1.2), [])
        state.update('mission', {'phase':'running','total':3,'completed':1,
                                'reason':'沿楼梯路线巡检'}, 1.3)
        changed = state.changes(1.3)
        self.assertTrue(any('正在巡检' in line and '1/3 点' in line for line in changed))

    def test_plain_reason_and_json_ack_are_readable(self):
        state = watch.PatrolConsole()
        state.update('map_status', '等待初始位置\n请在地图标记机器狗', 1.)
        state.update('ack', '{"seq":3,"command":"goal","accepted":true,"message":"已添加第 3 个点"}', 1.)
        self.assertIn('等待初始位置 请在地图标记机器狗', state.rows(1.)['map'])
        self.assertIn('#3 添加目标已接收：已添加第 3 个点', state.rows(1.)['ack'])
        state.update('sensor_valid', 'true', 1.)
        self.assertIn('格式错误', state.rows(1.)['sensor'])

    def test_recovered_readiness_does_not_reuse_an_old_rejected_start(self):
        state = watch.PatrolConsole()
        rejected = {'seq':2, 'command':'start', 'accepted':False, 'message':'旧的定位超时'}
        state.update('mission', {'phase':'idle', 'can_start':True, 'start_blockers':[],
            'last_operator_error':'旧的定位超时', 'last_command':rejected,
            'odom_source_age_sec':.535, 'odom_receipt_age_sec':.02, 'odom_timeout_sec':.7}, 1.)
        self.assertEqual(state.blockers(1.), '预检就绪，等待明确的开始操作')
        self.assertIn('开始被拒绝：旧的定位超时', state.ack())
        self.assertIn('机身位姿源龄 0.535s / 门限 0.700s', state.heartbeat(1.))
        self.assertNotIn('机身位姿源龄', state.heartbeat(4.))

    def test_active_mission_and_fault_reason_take_priority_over_start_blockers(self):
        state = watch.PatrolConsole()
        for phase, label in (('running','正在巡检'), ('aligning','正在对齐朝向'),
                             ('preparing','正在规划'), ('ready','正在预检')):
            state.update('mission', {'phase':phase, 'reason':'当前阶段工作中',
                'start_blockers':['任务已经启动，不可再次开始'], 'last_operator_error':'旧操作错误'}, 1.)
            self.assertEqual(state.blockers(1.), label+'：当前阶段工作中')
            self.assertNotIn('不可再次开始', state.heartbeat(1.))
        state.update('mission', {'phase':'fault', 'reason':'定位超时，已停止',
                                'start_blockers':['请先添加目标']}, 1.)
        self.assertEqual(state.blockers(1.), '故障停止：定位超时，已停止')

    def test_module_has_no_robot_command_or_service_interfaces(self):
        tree = ast.parse(PATH.read_text())
        calls = {node.func.attr for node in ast.walk(tree)
                 if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)}
        self.assertFalse(calls & {'create_publisher','publish','create_client','call_async',
                                 'create_service','system','Popen','run'})

    def test_replay_heartbeat_shows_computed_and_sent_speed_with_matching_reply(self):
        state = watch.PatrolConsole()
        state.update('mission', {'execution_mode':'replay', 'phase':'running'}, 10.)
        state.update('replay', {'command':[.2,0.,.1]}, 10.)
        state.update('gate', {'command_input':[.2,0.,.1], 'api_sent_command':[.15,0.,.1],
            'api_sent_age_sec':.01, 'measured_speed_mps':0., 'measured_speed_age_sec':.02,
            'api_response_id':1008, 'api_response_code':3100, 'api_response_age_sec':.01}, 10.)
        line = state.heartbeat(10.1)
        self.assertIn('跟随[vx=0.200', line)
        self.assertIn('接口发布[vx=0.150', line)
        self.assertIn('实测 0.000m/s', line)
        self.assertIn('code=3100', line)
        expired = state.heartbeat(13.)
        self.assertNotIn('接口发布[vx=0.150', expired)
        self.assertNotIn('code=3100', expired)

    def test_old_gate_submillisecond_age_skew_is_not_reported_as_unsent(self):
        state = watch.PatrolConsole()
        state.update('mission', {'execution_mode':'replay', 'phase':'running',
            'no_progress_timeout_sec':None}, 10.)
        state.update('gate', {'api_sent_command':[.3, 0., 0.], 'api_sent_age_sec':-.000566}, 10.)
        self.assertIn('接口发布[vx=0.300', state.heartbeat(10.1))
        self.assertIn('无进展自动停止：关闭', state.heartbeat(10.1))
        self.assertIn('接口发布[过期/未下发]', state.heartbeat(10.6))
        state.update('gate', {'api_sent_command':[.3, 0., 0.], 'api_sent_age_sec':-.1}, 11.)
        self.assertIn('接口发布[过期/未下发]', state.heartbeat(11.))

    def test_collision_policy_is_visible_and_not_claimed_when_status_is_stale(self):
        state = watch.PatrolConsole()
        state.update('mission', {'execution_mode':'replay', 'phase':'running',
                                'collision_check_enabled':False}, 10.)
        self.assertIn('点云碰撞停车：关闭（人工监护）',state.heartbeat(10.1))
        self.assertNotIn('点云碰撞停车：关闭',state.heartbeat(13.))
        state.update('mission', {'execution_mode':'replay', 'phase':'idle',
                                'collision_check_enabled':True}, 14.)
        self.assertIn('点云碰撞停车：开启',state.heartbeat(14.1))

    def test_replay_heading_and_near_target_are_visible_only_when_fresh(self):
        state = watch.PatrolConsole()
        state.update('mission', {'execution_mode':'replay', 'phase':'running'}, 10.)
        state.update('replay', {'tracking':{'heading_error_rad':-3.10155,
                                          'target_distance_xy_m':.04909}}, 10.)
        self.assertIn('朝向误差 -177.7°；目标水平距离 0.05m', state.heartbeat(10.1))
        self.assertNotIn('朝向误差', state.heartbeat(13.))
        state.update('replay', {'tracking':{'heading_error_rad':float('nan'),
                                          'target_distance_xy_m':.1}}, 14.)
        self.assertNotIn('朝向误差', state.heartbeat(14.))


if __name__ == '__main__':
    unittest.main()
