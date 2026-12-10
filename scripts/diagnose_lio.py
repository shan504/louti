#!/usr/bin/env python3
"""Read-only, bounded LIO timing/pose probe; deliberately subscribes to no cloud.

Run on the indoor container with:
docker exec -i louti-indoor /usr/local/bin/louti-entrypoint python3 - < scripts/diagnose_lio.py
"""
import argparse
import json
import math
import statistics
import time


NS = 1_000_000_000


def rounded(value):
    return round(value, 6) if value is not None and math.isfinite(value) else None


def summary(values):
    return ({"min": rounded(min(values)), "median": rounded(statistics.median(values)),
             "max": rounded(max(values))} if values else None)


def timing(rows, common_window=None):
    """Rows are (monotonic receipt seconds, original stamp ns, ROS age seconds)."""
    gaps = [(b[1] - a[1]) / NS for a, b in zip(rows, rows[1:])]
    positive = [gap for gap in gaps if gap > 0]
    common_rate = None
    if common_window is not None:
        start, end = common_window
        common_rate = sum(start < row[0] <= end for row in rows) / (end - start)
    return {
        "接收包数": len(rows),
        "公共接收窗口_Hz": rounded(common_rate),
        "源戳正向间隔秒": {"mean": rounded(statistics.mean(positive)) if positive else None,
                           "max": rounded(max(positive)) if positive else None},
        "源戳重复数": sum(gap == 0 for gap in gaps),
        "源戳倒序数": sum(gap < 0 for gap in gaps),
        "源戳年龄秒": summary([row[2] for row in rows]),
    }


def pose_summary(poses):
    """Summarize the original FAST-LIO world pose without spatial transforms."""
    if not poses:
        return None
    steps, angles = [], []
    for (old_p, old_q), (new_p, new_q) in zip(poses, poses[1:]):
        steps.append(math.sqrt(sum((a - b) ** 2 for a, b in zip(old_p, new_p))))
        dot = abs(sum(a * b for a, b in zip(old_q, new_q)))
        angles.append(math.degrees(2 * math.acos(min(1.0, max(0.0, dot)))))
    return {
        "有效位姿数": len(poses),
        "XYZ各轴范围米": [rounded(max(p[0][axis] for p in poses) -
                                 min(p[0][axis] for p in poses)) for axis in range(3)],
        "首尾位移米": rounded(math.sqrt(sum((a - b) ** 2
                                            for a, b in zip(poses[0][0], poses[-1][0])))),
        "相邻接收位姿最大位移米": rounded(max(steps)) if steps else None,
        "相邻接收位姿最大转角度": rounded(max(angles)) if angles else None,
    }


def main():
    parser = argparse.ArgumentParser(description="只读检查室内 LIO；不订阅点云，不发布任何消息")
    parser.add_argument("--seconds", type=float, default=6.0)
    args = parser.parse_args()
    if not math.isfinite(args.seconds) or not 1.0 <= args.seconds <= 30.0:
        parser.error("--seconds 必须为 1 到 30 秒")

    import rclpy
    from nav_msgs.msg import Odometry
    from sensor_msgs.msg import Imu
    from std_msgs.msg import Bool, String
    from rclpy.qos import qos_profile_sensor_data

    print(f"请保持机器狗静止 {args.seconds:g} 秒。此检查只读 IMU、里程计和状态，不发送运动指令。", flush=True)
    rclpy.init(args=[])
    node = rclpy.create_node("louti_lio_diagnostic")
    rows = {name: [] for name in ("raw_imu", "gated_imu", "odometry")}
    frames = {name: set() for name in rows}
    poses, statuses, subscriptions = [], {}, []
    invalid_poses = 0

    def record(name, message):
        receipt = time.monotonic()
        source = message.header.stamp.sec * NS + message.header.stamp.nanosec
        age = (node.get_clock().now().nanoseconds - source) / NS
        rows[name].append((receipt, source, age))
        frames[name].add(message.header.frame_id)

    def odometry(message):
        nonlocal invalid_poses
        record("odometry", message)
        p, q = message.pose.pose.position, message.pose.pose.orientation
        xyz, xyzw = (p.x, p.y, p.z), (q.x, q.y, q.z, q.w)
        norm = math.sqrt(sum(value * value for value in xyzw))
        if not all(math.isfinite(value) for value in xyz + xyzw) or not .99 <= norm <= 1.01:
            invalid_poses += 1
            return
        poses.append((xyz, tuple(value / norm for value in xyzw)))

    def status(topic, message):
        statuses[topic] = (message.data, time.monotonic())

    for name, topic in (("raw_imu", "/louti/raw/imu"), ("gated_imu", "/louti/livox/imu")):
        subscriptions.append(node.create_subscription(
            Imu, topic, lambda message, name=name: record(name, message), qos_profile_sensor_data))
    subscriptions.append(node.create_subscription(
        Odometry, "/louti/lio/odometry", odometry, qos_profile_sensor_data))
    for topic, message_type in (("/louti/sensor_clock_valid", Bool),
                                ("/louti/localization_valid", Bool),
                                ("/louti/localization_status", String)):
        subscriptions.append(node.create_subscription(
            message_type, topic, lambda message, topic=topic: status(topic, message), 10))

    started = time.monotonic()
    deadline = started + args.seconds
    try:
        while rclpy.ok() and time.monotonic() < deadline:
            rclpy.spin_once(node, timeout_sec=min(.05, max(0.0, deadline - time.monotonic())))
    except KeyboardInterrupt:
        pass
    finally:
        finished = time.monotonic()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()

    common = None
    if rows["raw_imu"] and rows["gated_imu"]:
        start = max(rows[name][0][0] for name in ("raw_imu", "gated_imu"))
        end = min(rows[name][-1][0] for name in ("raw_imu", "gated_imu"))
        if end > start:
            common = start, end
    result = {
        "采样持续秒": rounded(finished - started),
        "两路IMU公共接收窗口秒": rounded(common[1] - common[0]) if common else None,
        "raw_imu": timing(rows["raw_imu"], common),
        "gated_imu": timing(rows["gated_imu"], common),
        "odometry": timing(rows["odometry"]),
        "里程计位姿": pose_summary(poses),
        "无效位姿数": invalid_poses,
        "实际frame_id": {name: sorted(values) for name, values in frames.items()},
        "最后状态": {topic: {"值": value, "接收后秒": rounded(finished - receipt)}
                     for topic, (value, receipt) in statuses.items()},
    }
    print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)
    missing = [name for name, values in rows.items() if not values]
    if missing:
        print("本次窗口未收到：" + "、".join(missing) + "。未收包不等于消息内容正常。")
    print("Hz 是本次订阅实际接收率；源戳间隔可辅助识别漏收。相邻位姿变化仅在保持静止时用于判断漂移或跳变。")
    print("本次未读取大点云，也未改变任何时间戳、参数、地图或运行状态。")


if __name__ == "__main__":
    main()
