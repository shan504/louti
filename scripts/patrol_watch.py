#!/usr/bin/env python3
"""Read-only Chinese patrol console. Ctrl+C stops this watcher only."""
import argparse
from datetime import datetime
import json
import math
import time


TOPICS = {
    'mission': ('/louti/patrol/status', 'String'),
    'ack': ('/louti/patrol/ack', 'String'),
    'map_status': ('/louti/patrol/localization_status', 'String'),
    'map_valid': ('/louti/patrol/localization_valid', 'Bool'),
    'lio_status': ('/louti/localization_status', 'String'),
    'lio_valid': ('/louti/localization_valid', 'Bool'),
    'sensor_valid': ('/louti/sensor_clock_valid', 'Bool'),
    'gate': ('/louti/gate_status', 'String'),
    'armed': ('/louti/armed', 'Bool'),
    'replay': ('/louti/replay/status', 'String'),
}
PHASES = {'idle':'等待开始', 'preparing':'正在规划', 'ready':'正在预检',
          'running':'正在巡检', 'aligning':'正在对齐朝向', 'paused':'已暂停',
          'fault':'故障停止', 'completed':'巡检完成'}
ACTIONS = {'start':'开始', 'resume':'继续', 'pause':'暂停', 'cancel':'取消',
           'goal':'添加目标', 'load':'加载队列', 'save':'保存队列', 'clear':'清空目标', 'undo':'撤销目标'}


def clean(value, limit=500):
    """One console line per event, even when a source reports multiline text."""
    return ' '.join(str(value).split())[:limit]


def payload(raw):
    if isinstance(raw, dict):
        return raw
    try:
        parsed = json.loads(raw)
    except (TypeError, ValueError):
        return {'reason': clean(raw)}
    return parsed if isinstance(parsed, dict) else {'reason': clean(raw)}


def command_text(value):
    try:
        if len(value) != 3:
            return '未知'
        return f'vx={float(value[0]):.3f}, vy={float(value[1]):.3f}, wz={float(value[2]):.3f}'
    except (TypeError, ValueError):
        return '未知'


class PatrolConsole:
    """Formats received status; freshness is never inferred from cached true."""
    def __init__(self, stale_after=2.):
        self.stale_after = stale_after
        self.values = {}
        self.previous = {}

    def update(self, key, value, now):
        if key not in TOPICS:
            raise ValueError('unknown status topic')
        self.values[key] = (value if TOPICS[key][1] == 'Bool' else payload(value), now)

    def age(self, key, now):
        return None if key not in self.values else max(0., now-self.values[key][1])

    def fresh(self, key, now):
        age = self.age(key, now)
        return age is not None and age <= self.stale_after

    def data(self, key):
        return self.values.get(key, ({}, 0.))[0]

    def availability(self, key, now):
        if key not in self.values:
            return '未收到数据'
        return '状态已过期' if not self.fresh(key, now) else ''

    def boolean(self, key, now, yes='有效', no='无效'):
        unavailable = self.availability(key, now)
        if unavailable:
            return '未知（'+unavailable+'）'
        value = self.data(key)
        return yes if value is True else no if value is False else '未知（格式错误）'

    def reason(self, key, now):
        unavailable = self.availability(key, now)
        if unavailable:
            return unavailable
        return clean(self.data(key).get('reason', ''))

    def ack(self):
        direct = self.data('ack')
        mission = self.data('mission').get('last_command')
        # The mission snapshot is authoritative after a node restart. Never
        # compare old/new sequence numbers across process lifetimes.
        if isinstance(mission, dict):
            direct = mission
        if not direct:
            return '尚无操作回执'
        action = str(direct.get('command', '未知操作'))
        label = ACTIONS.get(action.split(':', 1)[0], action)
        accepted = direct.get('accepted')
        result = '已接收' if accepted is True else '被拒绝' if accepted is False else '状态未知'
        return f"#{direct.get('seq', '?')} {label}{result}：{clean(direct.get('message', direct.get('reason', '无说明')))}"

    def blockers(self, now):
        if not self.fresh('mission', now):
            return '等待巡检状态，当前不能确认是否可开始'
        mission = self.data('mission')
        phase = mission.get('phase')
        # start_blockers intentionally contains "already active" during a
        # healthy mission. It is not a reason why the current run is stopped.
        if phase in ('running', 'aligning', 'preparing', 'ready', 'fault', 'completed'):
            label = PHASES[phase]
            reason = clean(mission.get('reason', ''))
            return label+('：'+reason if reason else '')
        errors = mission.get('start_blockers')
        if isinstance(errors, list) and errors:
            return '；'.join(clean(item) for item in errors)
        if mission.get('start_blocked_reason'):
            return clean(mission['start_blocked_reason'])
        if mission.get('can_start') is True:
            return '预检就绪，等待明确的开始操作'
        for key in ('last_operator_error', 'operator_error'):
            if mission.get(key):
                return clean(mission[key])
        return clean(mission.get('reason', '尚未就绪；等待状态说明'))

    def rows(self, now):
        mission = self.data('mission')
        absent = self.availability('mission', now)
        phase = str(mission.get('phase', ''))
        total = mission.get('total', len(mission.get('goals', [])) if isinstance(mission.get('goals'), list) else '?')
        completed = mission.get('completed', mission.get('index', '?'))
        mission_text = absent or f"{mission.get('phase_label', PHASES.get(phase, phase or '未知'))}｜已完成 {completed}/{total} 点｜{clean(mission.get('reason', ''))}"
        gate = self.data('gate')
        gate_reason = self.availability('gate', now) or clean(gate.get('blocking') or gate.get('reason', ''))
        stop = gate.get('last_stop')
        if (self.fresh('gate', now) and gate.get('armed') is False
                and isinstance(stop, dict) and stop.get('reason')):
            gate_reason = '首次停车原因：'+clean(stop['reason'])+'；当前阻塞：'+gate_reason
        map_data = self.data('map_status')
        detail = self.reason('map_status', now)
        if self.fresh('map_status', now) and map_data.get('seed_floor'):
            detail += '；初始楼层 '+clean(map_data['seed_floor'])
        rows = {
            'mission':'巡检：'+mission_text,
            'ack':'操作回执：'+self.ack(),
            'map':'地图定位：'+self.boolean('map_valid', now)+'｜'+detail,
            'lio':'实时里程计：'+self.boolean('lio_valid', now)+'｜'+self.reason('lio_status', now),
            'sensor':'传感器时钟：'+self.boolean('sensor_valid', now),
            'gate':'运动门控：'+self.boolean('armed', now, '已启用', '未启用')+'｜'+gate_reason,
            'blocked':'启动条件：'+self.blockers(now),
        }
        if mission.get('execution_mode') == 'replay':
            rows['mission'] = '轨迹复走：'+(absent or
                f"{PHASES.get(phase, phase or '未知')}｜{clean(mission.get('reason', ''))}")
            replay = self.data('replay')
            detail = self.availability('replay', now)
            if not detail:
                try:
                    progress, length = float(replay['progress_m']), float(replay['total_m'])
                    detail = f'{progress:.1f}/{length:.1f} 米｜'+clean(replay.get('reason', ''))
                except (KeyError, TypeError, ValueError):
                    detail = clean(replay.get('reason', '等待连续跟踪状态'))
            rows['replay'] = '连续跟踪：'+detail
        return rows

    def changes(self, now):
        current = self.rows(now)
        changed = [text for key, text in current.items() if self.previous.get(key) != text]
        self.previous = current
        return changed

    def heartbeat(self, now):
        ages = []
        for key, label in (('mission','巡检'), ('map_status','地图定位'), ('lio_valid','里程计'), ('gate','门控')):
            age = self.age(key, now)
            ages.append(label+('无数据' if age is None else f'{age:.1f}s'))
        line = '心跳｜'+self.rows(now)['mission']+'｜'+self.blockers(now)+'｜接收年龄 '+', '.join(ages)
        mission = self.data('mission')
        source_age = mission.get('odom_source_age_sec')
        receipt_age = mission.get('odom_receipt_age_sec')
        limit = mission.get('odom_timeout_sec')
        if self.fresh('mission', now) and all(isinstance(v, (int, float))
                                            for v in (source_age, receipt_age, limit)):
            line += f'｜机身位姿源龄 {source_age:.3f}s / 门限 {limit:.3f}s；位姿收包间隔 {receipt_age:.3f}s'
        if self.data('mission').get('execution_mode') == 'replay':
            replay, gate = self.data('replay'), self.data('gate')
            planned = command_text(replay.get('command')) if self.fresh('replay', now) else '过期/未收到'
            received = command_text(gate.get('command_input')) if self.fresh('gate', now) else '过期/未收到'
            sent_age = gate.get('api_sent_age_sec')
            # Older gates sampled status time just before publishing a request;
            # tolerate only that <10 ms diagnostic skew, never sensor timestamps.
            if isinstance(sent_age, (int, float)) and -.01 <= sent_age < 0.:
                sent_age = 0.
            if isinstance(sent_age, (int, float)):
                sent_age += self.age('gate', now) or 0.
            sent = (command_text(gate.get('api_sent_command'))
                    if self.fresh('gate', now) and isinstance(sent_age, (int, float)) and 0 <= sent_age <= .5
                    else '过期/未下发')
            speed, age = gate.get('measured_speed_mps'), gate.get('measured_speed_age_sec')
            measured = (f'{speed:.3f}m/s' if isinstance(speed, (int, float))
                        and isinstance(age, (int, float)) and 0 <= age <= .5 and self.fresh('gate', now) else '未知/过期')
            reply_age = gate.get('api_response_age_sec')
            reply = (f"api={gate.get('api_response_id')}, code={gate.get('api_response_code')}"
                     if self.fresh('gate', now) and isinstance(reply_age, (int, float)) and 0 <= reply_age <= 2.
                     else '未收到新鲜的匹配回执')
            line += f'｜速度链 跟随[{planned}] → 门控输入[{received}] → 接口发布[{sent}]；实测 {measured}；Sport {reply}'
            tracking = replay.get('tracking')
            if self.fresh('replay', now) and isinstance(tracking, dict):
                heading = tracking.get('heading_error_rad')
                target_distance = tracking.get('target_distance_xy_m')
                if all(isinstance(v, (int, float)) and math.isfinite(v)
                       for v in (heading, target_distance)):
                    line += f'｜朝向误差 {math.degrees(heading):+.1f}°；目标水平距离 {target_distance:.2f}m'
            if mission.get('no_progress_timeout_sec', 30.) is None:
                line += '｜无进展自动停止：关闭'
            if self.fresh('mission', now):
                if mission.get('collision_check_enabled') is False:
                    line += '｜点云碰撞停车：关闭（人工监护）'
                elif mission.get('collision_check_enabled') is True:
                    line += '｜点云碰撞停车：开启'
            if mission.get('progress_warning') and self.fresh('mission', now):
                line += '｜'+clean(mission['progress_warning'])
        return line


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--once', action='store_true', help='采样 2 秒后打印快照并退出')
    args = parser.parse_args(argv)
    # Keep this module importable/testable without a ROS installation.
    import rclpy
    from rclpy.executors import ExternalShutdownException
    from rclpy.qos import QoSProfile, ReliabilityPolicy, DurabilityPolicy
    from std_msgs.msg import Bool, String

    if hasattr(time, 'tzset'):
        time.tzset()
    def emit(line):
        print('['+datetime.now().strftime('%H:%M:%S')+'] '+line, flush=True)

    rclpy.init(args=[])
    node = rclpy.create_node('louti_patrol_console')
    formatter = PatrolConsole()
    ordinary = QoSProfile(depth=10, reliability=ReliabilityPolicy.BEST_EFFORT,
                          durability=DurabilityPolicy.VOLATILE)
    retained = QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE,
                         durability=DurabilityPolicy.TRANSIENT_LOCAL)
    subscriptions = []
    for key, (topic, kind) in TOPICS.items():
        subscriptions.append(node.create_subscription(Bool if kind == 'Bool' else String, topic,
            lambda msg, key=key: formatter.update(key, msg.data, time.monotonic()),
            retained if key in ('mission', 'ack') else ordinary))
    emit('只读巡检控制台已连接；显示操作回执和阻塞原因。Ctrl+C 只退出日志，不会停止巡检。')
    started = time.monotonic()
    initial_done = False
    last_heartbeat = started
    try:
        while rclpy.ok():
            rclpy.spin_once(node, timeout_sec=.1)
            now = time.monotonic()
            if not initial_done and now-started >= 2.:
                emit('当前状态快照（年龄是本控制台接收间隔，不代替节点内部时间戳检查）：')
                for line in formatter.changes(now):
                    emit(line)
                emit(formatter.heartbeat(now))
                initial_done = True
                last_heartbeat = now
                if args.once:
                    break
            elif initial_done:
                for line in formatter.changes(now):
                    emit(line)
                if now-last_heartbeat >= 5.:
                    emit(formatter.heartbeat(now))
                    last_heartbeat = now
    except (KeyboardInterrupt, ExternalShutdownException):
        emit('已退出日志查看；巡检进程未被停止。')
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
