# Go2 室内运动命令门控

入口为 ROS 2 节点 `louti_control_gate`，可执行程序 `control_gate`。默认不向机器人发送任何 sport API 请求，启动、录制路线和未使能状态的正常退出都不会发送 `Move` 或 `StopMove`。

## 接口

| 接口 | 类型 | 用途 |
| --- | --- | --- |
| `/louti/cmd_vel` | `geometry_msgs/Twist` | 规划跟踪器的机体系速度；仅接收 x、y 和 yaw rate |
| `/louti/body_odom` | `nav_msgs/Odometry` | 机身在 `louti_world` 中的当前位姿 |
| `/louti/lio/cloud_world` | `sensor_msgs/PointCloud2` | 适配器发布的 `louti_world` 点云 |
| `/louti/localization_valid` | `std_msgs/Bool` | 定位及传感器时钟有效性心跳 |
| `/louti/route_valid` | `std_msgs/Bool` | 当前会话路线及实际/预测走廊检查心跳 |
| `/louti/arm` | `std_srvs/SetBool` | `true` 请求使能，`false` 停止并撤销使能 |
| `/louti/armed` | `std_msgs/Bool` | 当前使能状态，5 Hz |
| `/louti/gate_status` | `std_msgs/String` | JSON 状态、拒绝原因及是否满足使能前提，5 Hz |
| `/api/sport/request` | `unitree_api/Request` | 共享的真实 Go2 执行接口，只在门控拥有使能时写入 |

`arm=true` 不会复用此前收到的速度。服务成功后还必须收到一条新速度消息；新消息超时则撤销使能。已使能状态下任何输入失效、超时、非有限值、坐标系错误或控制冲突都会停止并锁定为未使能，恢复消息不能自动恢复运动。

使能还要求 ROS 图中只有本节点一个 sport API 发布者、至少一个 sport API 订阅者、没有 `/cmd_vel` 发布者，且没有重复门控节点。检查在使能请求时立即进行，运行中每 100 ms 重查。实际 Go2 与项目使用的 ROS/DDS 域和网卡必须匹配；图检查不能替代机器人遥控器接管或厂商运动模式确认。

## 默认约束

| 参数 | 默认值 |
| --- | --- |
| `odom_timeout_sec` | 0.30 s |
| `cloud_timeout_sec` | 0.50 s |
| `cmd_timeout_sec` | 0.25 s |
| `validity_timeout_sec` | 0.50 s，两种有效性心跳都必须持续更新 |
| `future_stamp_tolerance_sec` | 0.10 s |
| `max_vx` | 0.20 m/s |
| `max_vy` | 0.08 m/s |
| `max_yaw` | 0.35 rad/s |
| `max_linear_accel` | x、y 每轴 0.30 m/s² |
| `max_yaw_accel` | 0.60 rad/s² |

里程计和点云同时检查源时间戳年龄与本机单调时钟新鲜度，拒绝倒序/重复时间戳。已经在传输中消耗的时间不会获得第二段完整超时宽限。模拟时钟不能用于此真实运动桥。

零速度和停止平移的命令立即清零，不经过缓慢减速；其他速度变化受每轴加速度限制。失效与显式撤销使能各安排三次有界 `StopMove`，持续撤销使能不会无限追加请求。Ctrl-C/SIGTERM 退出会在销毁 ROS 上下文之前尽力发送有界停止请求；进程被强杀、主机断电、网络断开等情况仍依赖 Go2 自身的命令超时和现场接管。没有收到执行器确认时，日志中的“停止”表示发送了停止请求，不能宣称机体已经停止。

## 宇树 API 范围

仅实现 `1008 Move`（JSON `{x, y, z}`，其中 z 为 yaw rate）及 `1003 StopMove`。不执行站起、不自动选择步态，也不宣称具备楼梯接触点或下落边缘判断。室内场景路线与定位校验由独立节点负责；低层运动能力仍由 Go2 当前模式提供。

实现参考已核实的农场项目通信协议，但未导入或修改农场源码、配置、地图或启动流程。

## 已完成验证与边界

`python3 -m unittest discover -s tests -p test_safety.py -v` 覆盖默认静默、使能前提、禁止旧命令重放、各输入超时、无效/非有限速度、冲突门控、故障锁定、有界重复停止、速度和加速度上限、立即停止及时间戳检查。ROS 图发现、Unitree DDS 通信和真机停止效果必须另行实测；纯 Python 测试不代表已通过真机爬楼测试。

另提供 `tests/ros_gate_smoke.py`，使用真正的 ROS 节点、服务、QoS 与 `unitree_api/Request` 消息，但接收端是测试代码中的假机器人。它检查默认启动/退出静默、缺少输入时拒绝使能、新命令才可执行、里程计中断后恰好三次停止且不自动恢复，以及安装后的 console entrypoint 能启动并响应 SIGTERM。文件名特意不匹配普通 `test_*.py`，只应在已构建的 ROS 容器内运行：

```bash
docker run --rm --network none \
  -e ROS_DOMAIN_ID=197 -e ROS_LOCALHOST_ONLY=1 \
  -e RMW_IMPLEMENTATION=rmw_fastrtps_cpp \
  -e HOME=/tmp/louti-home -e ROS_HOME=/tmp/louti-ros \
  -e ROS_LOG_DIR=/tmp/louti-ros/log \
  -v "$PWD/tests:/tests:ro" \
  louti:ci bash -c 'mkdir -p "$HOME" "$ROS_LOG_DIR"; python3 /tests/ros_gate_smoke.py'
```

测试程序会拒绝存在非 loopback 网卡的运行环境，并固定 DDS domain 为 197；不要把此测试改成 host 网络，也不应挂载任何机器人设备。该测试的通过仅验证 ROS 软件通信链，不代表真实 Go2 已连接或已经完成爬楼测试。
