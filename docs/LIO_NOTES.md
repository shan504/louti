# 独立 LiDAR / FAST-LIO 接入记录

本工程使用独立 Humble 容器内的官方 Livox ROS Driver 2、Livox SDK2 和 FAST-LIO ROS2。所有版本在 `docker/dependencies.lock.json` 固定；`scripts/fetch_dependencies.py` 只获取自己的依赖目录，不执行上游会删除工作区 build/install 的 `build.sh`，不使用农场源码或已安装驱动做可写 overlay。

## 依赖与构建

| 组件 | 来源 | 固定 commit |
| --- | --- | --- |
| FAST-LIO ROS2 | https://github.com/Ericsii/FAST_LIO_ROS2 | `2fffc570a25d0df172720bac034fbdb6a13d2162` |
| ikd-Tree 子模块 | https://github.com/hku-mars/ikd-Tree | `e2e3f4e9d3b95a9e66b1ba83dc98d4a05ed8a3c4` |
| Livox ROS Driver 2 | https://github.com/Livox-SDK/livox_ros_driver2 | `21445540f0d100dc86a7e6df312dd70bbdb4afdf` |
| Livox SDK2 | https://github.com/Livox-SDK/Livox-SDK2 | `c0796f04c143143899c87a773d9f6b7136453c0b` |
| Unitree ROS2（只取 unitree_api） | https://github.com/unitreerobotics/unitree_ros2 | `668d1ec5a05d1c38d3306bdca7d59f2ba3581a88` |

官方 Livox 当前版本明确提供 `MID360s_config.json` 与 `msg_MID360s_launch.py`；对应设备键为大小写敏感的 `Mid360s`。配置中的主机和设备 IP 必须从实机已有配置读取，示例文件故意保留占位符，不能直接作为运行配置。驱动 extrinsic_parameter 必须为单位变换，实际机身安装外参在后续适配层单独使用。

构建 SDK2 仅发生在新容器的 `/usr/local` 内；没有写入宿主机 SDK 或 farm Docker 镜像。Livox driver 需要 `-DROS_EDITION=ROS2 -DDISTRO_ROS=humble`；取 `package_ROS2.xml` 为构建用 package.xml。FAST-LIO 包名为 `fast_lio`，可执行文件为 `fastlio_mapping`；Unitree 消息包名为 `unitree_api`。

## 坐标、时间与内外参

FAST-LIO 上游 `/Odometry` 表示世界到 **IMU** 的位姿，`body` 这个上游名称并不表示 Go2 机身。接入层将其独立命名为 `louti_world → louti_imu`，并依据实际 `base_link ← lidar` 安装标定计算机身位姿。

FAST-LIO 内参 `mapping.extrinsic_R/T` 的定义为 `p_IMU = R * p_LiDAR + T`。本配置暂以原项目 MID360 的 `T = [-0.011, -0.02329, 0.04412] m`、`R = I` 为传感器内部标定；这与农场旧配置中相反方向的杠杆臂一致，但不是机身安装外参，仍需确认实际 MID360S 标定。在线估计默认关闭，避免传感器安装和弱激励场景下的标定漂移。

官方 Livox 驱动直接输出 SDK 加速度数值，FAST-LIO 的 IMU 初始化会按静止平均模长归一化为重力加速度；本链路不再插入农场的 Madgwick 或 SI 倍乘节点。

本工程固定版本的驱动在未开启 PTP/GPS 同步时，已经用主机时间为两路数据打戳；开启同步时使用设备收到的 PTP/GPS 时间，仍须与 ROS 主机时钟同步。因此时钟校验层使用 **零偏移，原样保留两路 header.stamp、CustomMsg timebase 和点内 offset_time**。点云 header 对应扫描首点，早于接收时刻；不能用首帧接收时间重新定基，否则会把扫描积累和启动排队延迟加到后续 IMU 时间上。设备启动相对时间等其他纪元不自动转换。

驱动的点云和 IMU 发布线程启动时先等待 3 秒，再处理接收队列，启动积压不能作为运行中的故障处理。`StartupSensorClock` 在任何传感器输出之前进行有界预热：两路收到的样本都必须新鲜、递增，连续至少 `startup_warmup_sec=1.0` 秒，并累计至少 `startup_min_lidar=3`、`startup_min_imu=5` 个合格样本；此时有效标志一直为 false。启动期间丢弃过期、重复、倒序或超前样本，并重新计算连续稳定窗口，不改变时间戳。整个等待不超过 `startup_timeout_sec=10.0` 秒；未满足条件会锁定故障，并报告两路接收数、丢弃原因和最近源戳年龄。主机 ROS/monotonic 时钟跳变从启动起就立即锁定故障。

首次释放由最新合格 LiDAR 帧触发，只输出这一帧和覆盖其首点时间的近期 IMU 前缀；释放前按当前 ROS 时间复检整批数据，不回放整段启动扫描。开始输出后，原严格时钟校验接管全部样本：源戳过期、超前、重复、倒退及断流仍锁定故障，不会自动回到预热。须处理原因后重启建图会话，不能暗中把旧路线接到新坐标系。预热未放宽 `max_age_sec=0.5`、`max_future_sec=0.15` 或 `stream_timeout_sec=0.5` 的运行限制。

| FAST-LIO 上游话题 | 室内重映射 |
| --- | --- |
| `/Odometry` | `/louti/lio/odometry` |
| `/cloud_registered`（世界系扫描） | `/louti/lio/cloud_world` |
| `/cloud_registered_body`（IMU 系） | `/louti/lio/cloud_imu` |
| `/Laser_map` | `/louti/lio/map` |
| `/path` | `/louti/lio/path` |
| `map_save` | `/louti/lio/map_save` |
| `/tf`、`/tf_static` | `/louti/tf`、`/louti/tf_static` |

原始传感器先发布到 `/louti/raw/lidar` 与 `/louti/raw/imu`；FAST-LIO 只消费经时钟校验后的 `/louti/livox/lidar` 与 `/louti/livox/imu`。真机发布端为可靠 QoS，与 FAST-LIO CustomMsg/IMU 的默认可靠订阅兼容。

## 对固定上游的补丁

获取脚本检查 commit 和原始 Git blob 后，才应用确定性补丁；已有人工修改会报错并保留。补丁摘要及修改后 SHA256 保存在依赖目录 `PREPARED.json`。

1. **世界坐标重力对齐。** 原版以初始 IMU 方向作为世界方向并保存任意方向的重力向量；雷达倾斜安装时，这不能直接用于楼梯的 Z 高度规划。现在令初始旋转把静止平均加速度方向转向世界 +Z，重力设为 -Z。在初始化每次更新中同时更新两者，保持 `R × a + g = 0`。无效或近零重力输入直接报错。航向仍为局部任意零点；此功能不提供绝对航向或重定位。
2. **独立 frame ID。** 固定上游的 `camera_init`、`body` 分别改为 `louti_world`、`louti_imu`，避免与其他工程 TF 名称重合。
3. **真实地图保存结果。** 原版保存接口依赖可无限增长的可视化累积点云，关闭地图可视化时还可能保存空图。补丁从当前 ikd-tree 导出有效点，检查空图和文件写入结果；默认关闭累积地图可视化。保存的是当前 LIO 地图窗口，不宣称完整全局建图、回环优化或重新开机后的自动重定位。

首次启动时保持机器人静止，待 LIO/时钟健康后再观察水平地面是否为水平、走廊与楼梯是否没有翻转或倾斜。实际机身外参、雷达网络、IMU 状态、点频及楼梯能力都必须在这台 Go2 上确认。
