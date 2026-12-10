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

from louti_bringup.geometry import matrix_quaternion, transform
from louti_bringup.patrol_map import PatrolMap
from louti_bringup.patrol_localization import checked_transform
from louti_bringup.taught_route import TeachingRoute, recording_blocker


def main():
    import rclpy
    from rclpy.node import Node
    from rclpy.qos import QoSProfile, DurabilityPolicy, qos_profile_sensor_data
    from nav_msgs.msg import Odometry
    from std_msgs.msg import Bool, String

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--map', required=True)
    parser.add_argument('--output', required=True)
    opts = parser.parse_args()
    destination = Path(opts.output)
    if destination.exists():
        raise ValueError('轨迹名称已经存在，请换一个名称；旧轨迹不会覆盖')
    archive = PatrolMap(opts.map)
    recorder = TeachingRoute(archive)
    rclpy.init()
    node = Node('louti_manual_teaching_recorder')
    state = dict(session=None, body=None, body_rx=-math.inf, body_stamp=0.,
        live=False, live_rx=-math.inf, armed=True, armed_rx=-math.inf,
        status={}, status_rx=-math.inf, alignment=None, alignment_rx=-math.inf)
    latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)

    def session(msg):
        if recorder.session and msg.data != recorder.session:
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
    last_print, started, warmup = -math.inf, time.monotonic(), None
    print('仅遥控录制，不发送自主运动指令。保持原地图起点和朝向，等待“录制已开始”再推摇杆。', flush=True)
    print('到终点先用遥控停稳，再输入 q 回车保存；Ctrl+C 取消，不会保存为可复走轨迹。', flush=True)
    try:
        while rclpy.ok():
            rclpy.spin_once(node, timeout_sec=.02)
            now = time.monotonic()
            ros_now = node.get_clock().now().nanoseconds*1e-9
            if localizer.poll() is not None:
                raise ValueError(f'地图定位进程退出：{localizer.returncode}')
            reason = recording_blocker(state, archive.map_id, now, ros_now)
            if reason:
                warmup = None
                if recorder.positions:
                    recorder.fail(reason+'；录制中止，未生成可复走文件，请用遥控停车')
                if now-started > 90.:
                    raise ValueError('等待初始化超过 90 秒：'+reason)
            else:
                if warmup is None:
                    warmup = now
                if recorder.stamps and state['body_stamp'] < recorder.stamps[-1]:
                    recorder.fail('机身位姿源时间倒退，取消录制')
                if now-warmup >= 1. and (not recorder.stamps or state['body_stamp'] > recorder.stamps[-1]):
                    pose = state['alignment'] @ state['body']
                    recorder.append(pose[:3,3], matrix_quaternion(pose[:3,:3]), state['body_stamp'], state['session'])
                    if len(recorder.positions) == 1:
                        print('录制已开始：现在用遥控器走新路线，沿途自动连续采样，无需点位。', flush=True)
            if now-last_print >= 1.:
                label = f'录制中｜{len(recorder.positions)} 帧｜累计 {recorder.length:.1f} 米' if recorder.positions else '等待｜'+(reason or '定位稳定确认中')
                print(time.strftime('[%H:%M:%S] ')+label, flush=True)
                last_print = now
            if select.select([sys.stdin], [], [], 0)[0]:
                command = sys.stdin.readline()
                if command == '':
                    raise ValueError('输入终端已断开，取消录制')
                if command.strip().lower() == 'q':
                    replay = recorder.save(destination)
                    print(f'新轨迹已保存：{destination.name}｜执行长度 {replay.length_m:.2f} 米｜合并短折返 {replay.small_backtracks_removed} 处。原地图未修改。', flush=True)
                    return
    finally:
        localizer.terminate()
        try:
            localizer.wait(timeout=5)
        except subprocess.TimeoutExpired:
            localizer.kill()
            localizer.wait()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    try:
        main()
    except KeyboardInterrupt:
        print('录制已取消，未保存可复走轨迹；机器狗仍由遥控器控制。', flush=True)
        sys.exit(130)
    except Exception as exc:
        print('录制失败：'+str(exc), file=sys.stderr, flush=True)
        sys.exit(1)
