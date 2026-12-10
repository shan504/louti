#!/usr/bin/env python3
"""Read-only ROS teaching: remote drives, this process only records poses."""
import argparse
import json
import math
from pathlib import Path
import select
import subprocess
import sys
import time

from louti_bringup.geometry import transform
from louti_bringup.patrol_map import PatrolMap
from louti_bringup.patrol_localization import checked_transform
from louti_bringup.taught_route import TeachingRoute, TeachingCapture, TeachingJournal


def main():
    import rclpy
    from rclpy.node import Node
    from rclpy.qos import QoSProfile, DurabilityPolicy, qos_profile_sensor_data
    from nav_msgs.msg import Odometry
    from std_msgs.msg import Bool, String

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--map', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--resilient', action='store_true', help='等待短暂位姿异常恢复，保留断点记录')
    parser.add_argument('--optimize-stairs', action='store_true', help='保存新路线时局部去回摆并有界平滑')
    opts = parser.parse_args()
    destination = Path(opts.output)
    if destination.exists():
        raise ValueError('轨迹名称已经存在，请换一个名称；旧轨迹不会覆盖')
    archive = PatrolMap(opts.map)
    journal = TeachingJournal(destination, archive.map_id)
    recorder = TeachingRoute(archive, journal=journal, resilient=opts.resilient)
    capture = TeachingCapture(recorder, resilient=opts.resilient)
    rclpy.init()
    node = Node('louti_manual_teaching_recorder')
    state = dict(session=None, body=None, body_rx=-math.inf, body_stamp=0.,
        live=False, live_rx=-math.inf, armed=True, armed_rx=-math.inf,
        status={}, status_rx=-math.inf, alignment=None, alignment_rx=-math.inf)
    latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)

    def session(msg):
        if recorder.session and msg.data != recorder.session and not opts.resilient:
            recorder.fail('录制期间实时定位会话改变')
        state['session'] = msg.data

    def body(msg):
        if msg.header.frame_id != 'louti_world' or msg.child_frame_id != 'louti_base':
            return
        p, q = msg.pose.pose.position, msg.pose.pose.orientation
        state.update(body=transform([p.x,p.y,p.z], [q.x,q.y,q.z,q.w]),
            body_stamp=msg.header.stamp.sec+msg.header.stamp.nanosec*1e-9, body_rx=time.monotonic())

    def live(msg):
        state.update(live=bool(msg.data), live_rx=time.monotonic())

    def armed(msg):
        state.update(armed=bool(msg.data), armed_rx=time.monotonic())

    def status(msg):
        row = json.loads(msg.data)
        matrix = row.get('map_from_world')
        state.update(status=row, status_rx=time.monotonic(),
            alignment=checked_transform(matrix) if matrix is not None else None,
            alignment_rx=time.monotonic())

    subscriptions = [
        node.create_subscription(String, '/louti/session_id', session, latched),
        node.create_subscription(Odometry, '/louti/body_odom', body, qos_profile_sensor_data),
        node.create_subscription(Bool, '/louti/localization_valid', live, 10),
        node.create_subscription(Bool, '/louti/armed', armed, 10),
        node.create_subscription(String, '/louti/patrol/localization_status', status, 10)]
    # Only the existing localizer runs alongside the recorder. No mission,
    # follower, arm client or velocity publisher is started in this container.
    localizer = subprocess.Popen([sys.executable, '-m', 'louti_bringup.patrol_localization',
        '--map', opts.map, '--initial-pose-mode', 'saved-start', '--runtime-profile', 'replay'])
    last_print, started, journal_stamp = -math.inf, time.monotonic(), None
    audit_exit_reported = False
    last_audit_warning = None
    saved = False
    print('仅遥控录制，不发送自主运动指令。保持原地图起点和朝向，等待“录制已开始”再推摇杆。', flush=True)
    print('到终点先用遥控停稳，再输入 q 回车保存；Ctrl+C 结束并保留采集记录，不生成可复走轨迹。', flush=True)
    print('起点地图对齐后固定坐标锚点；沿途地图复核只报告，不再因 4 秒等待退出。', flush=True)
    if opts.resilient:
        print('宽容录制：初始化不限时；位姿无效先等待。恢复源时间间隔允许 2 秒，其中超过 0.8 秒的漏采段位移需在 15 厘米内；真实跳变/长断流会标明断点，采集日志继续保留。', flush=True)
    if opts.optimize_stairs:
        print('保存时自动整理：局部退回再前进的小段＋最多 2 厘米平滑；保留平台转弯、楼梯高度与原始录制。', flush=True)
    print(f'实时采集记录：{journal.path}（每帧写入，包含原始位姿和地图复核结果）。', flush=True)
    try:
        while rclpy.ok():
            rclpy.spin_once(node, timeout_sec=.02)
            now = time.monotonic()
            ros_now = node.get_clock().now().nanoseconds*1e-9
            if localizer.poll() is not None:
                if capture.anchor is None:
                    raise ValueError(f'起点尚未确认，地图定位进程退出：{localizer.returncode}')
                if not audit_exit_reported:
                    print(f'地图复核进程退出（{localizer.returncode}）；已确认起点锚点保留，继续记录实时 LIO。', flush=True)
                    journal.write(kind='audit_exit', returncode=localizer.returncode)
                    audit_exit_reported = True
                state['status_rx'] = -math.inf
            if state['body'] is not None and journal_stamp != state['body_stamp']:
                journal.write(kind='raw', source_stamp=state['body_stamp'], session_id=state['session'],
                    world_body=state['body'].tolist(), live_valid=state['live'],
                    map_valid=bool(state['status'].get('valid')), reason=state['status'].get('reason'),
                    map_from_world=state['alignment'].tolist() if state['alignment'] is not None else None,
                    map_status=state['status'], map_status_age_sec=now-state['status_rx']
                    if math.isfinite(state['status_rx']) else None)
                journal_stamp = state['body_stamp']
            before = len(recorder.positions)
            label = capture.step(state, now, ros_now)
            if before == 0 and recorder.positions:
                print('录制已开始：现在用遥控器走新路线，沿途自动连续采样，无需点位。', flush=True)
            if not opts.resilient and not recorder.positions and now-started > 90.:
                raise ValueError('等待初始化超过 90 秒：'+label)
            if capture.anchor is not None and capture.map_warning != last_audit_warning:
                journal.write(kind='map_audit', warning=capture.map_warning or None,
                              map_status=state['status'])
                last_audit_warning = capture.map_warning
            if now-last_print >= 1.:
                print(time.strftime('[%H:%M:%S] ')+label, flush=True)
                last_print = now
            if select.select([sys.stdin], [], [], 0)[0]:
                command = sys.stdin.readline()
                if command == '':
                    raise ValueError('输入终端已断开，取消录制')
                if command.strip().lower() == 'q':
                    try:
                        replay = capture.save(destination, optimize_stairs=opts.optimize_stairs)
                    except ValueError as exc:
                        if not opts.resilient:
                            raise
                        print('尚不能保存完整复走路线：'+str(exc)+'。记录仍保留，程序未退出；可继续采集或 Ctrl+C 结束。', flush=True)
                        continue
                    saved = True
                    journal.write(kind='saved', destination=destination.name, length_m=replay.length_m)
                    print(f'新轨迹已保存：{destination.name}｜执行长度 {replay.length_m:.2f} 米｜合并短折返 {replay.small_backtracks_removed} 处。原地图未修改。', flush=True)
                    if opts.optimize_stairs:
                        report = json.loads(destination.read_text())['prepared_route']['report']
                        print(f'优化报告｜{report["before_length_m"]:.2f} → {report["after_length_m"]:.2f} 米'
                              f'｜新增合并回摆 {report["local_pockets_removed"]} 处'
                              f'｜短缺段插值补齐 {len(report["source_gap_repairs"])} 处'
                              f'｜最大平滑位移 {report["max_smoothing_shift_m"]*100:.1f} 厘米'
                              f'｜采样 {report["point_count"]} 点。原始位姿与优化点分别保存在同一 JSON 中。', flush=True)
                        for edit in report['edits']:
                            print(f'  合并局部回摆：整理前 {edit["start_arc_m"]:.2f}–{edit["end_arc_m"]:.2f} 米。', flush=True)
                        if report['remaining_sharp_turns']:
                            print('  保留的急转弯（可能为平台真实转向，未直接拉直）：'+
                                  ', '.join(f'{x["arc_m"]:.2f}m/{x["turn_deg"]:.0f}°' for x in report['remaining_sharp_turns']), flush=True)
                    print(f'沿途地图未确认 {capture.audit["map_unconfirmed_samples"]} 帧；路线按起点锚定的真实 LIO 保存，不代表全程地图匹配通过。自主复走仍需在线定位检查。', flush=True)
                    return
        raise RuntimeError('ROS 上下文已关闭，结束录制并保留采集记录')
    except BaseException as exc:
        journal.write(kind='interrupted', reason=str(exc), accepted_frames=len(recorder.positions),
                      map_unconfirmed_frames=capture.audit['map_unconfirmed_samples'] if capture.audit else 0)
        raise
    finally:
        try:
            localizer.terminate()
            try:
                localizer.wait(timeout=5)
            except subprocess.TimeoutExpired:
                localizer.kill()
                localizer.wait()
        finally:
            try:
                node.destroy_node()
                if rclpy.ok():
                    rclpy.shutdown()
            finally:
                journal.close()
                if not saved:
                    print(f'采集记录已保留：{journal.path}；尚未生成完整可复走路线。', flush=True)


if __name__ == '__main__':
    try:
        main()
    except KeyboardInterrupt:
        print('录制已结束，采集记录保留；机器狗仍由遥控器控制。', flush=True)
        sys.exit(130)
    except Exception as exc:
        print('录制失败：'+str(exc), file=sys.stderr, flush=True)
        sys.exit(1)
