# 室内楼梯建图的独立复用副本

来源为 [shan504/liosam](https://github.com/shan504/liosam/tree/3e983595610eb91096babf836774110aa48463ff)，固定提交 `3e983595610eb91096babf836774110aa48463ff`。`SOURCE_MANIFEST.json` 记录每个源文件路径、源 SHA256、副本 SHA256 和隔离改动。农场检出仅被读取；这里没有复制原 `start.sh` 或导航 shell。

新启动入口是本仓库 `scripts/stairs_mapping.sh`。它使用独立 ROS1 master、配置副本与归档目录。保留原有 ROS1 话题名称仅用于这一个独立 master 内部连接，不连接农场建图 master。

实际链路仍为外置 MID360S IMU 经 SI 转换/Madgwick完成 LIO-SAM 去畸变，Go2 原生完整六自由度位姿通过安装标定提供 LIO-SAM 配准初值。`go2_lio_nodes.launch` 仅启动原先使用的 imageProjection、featureExtraction、mapOptimization 三节点；不会重编译或替换已安装的农场二进制。

| 模块 | 本地依赖 |
| --- | --- |
| `native_odom` | `native_sensor_clock`, `native_mount`, `status_input` |
| `native_lio_seed` | `native_cloud`, `native_inspect_tf`, `native_mount`, `mount_setup` |
| `native_cloud` | `check_returns`, `dense_map`, `native_inspect_tf`, `native_mount`, `obstacle_view` |
| `dense_map` | `corridor_recorder`, `surveyed_corridor`, `corridor_export`（兼容定义，楼梯路径禁用通行带） |
| `corridor_export` | `dense_map`, `surveyed_corridor`, `prepare_map`（条件导入） |
| `prepare_map` | `obstacle_view`（保留传递依赖，不作为楼梯导航入口） |
| `lio_alignment`, `mount_setup` | `native_inspect_tf` |

运行约定：

- `LOUTI_NATIVE_LEASE` 必须指向本次室内启动的只读生命周期文件；DDS读取器只订阅原生硬件输入，不创建控制接口。
- `GO2_BODY_FROM_LIDAR` 必须明确指向导入的安装标定。标定工具必须显式指定 `--output`，没有共享目录默认写入路径。
- `LOUTI_NATIVE_STATUS` 默认关闭，避免带入农场导航/操作面板状态；与原生里程计读取无关。
- `dense_map` 必须传 `~archive_dir`，且其解析路径必须在本仓库 `runtime/stairs/` 的运行子目录中。禁止 `surveyed_corridor=true`。没有前半场裁剪、贴地变形或全高度清空。原始输入、优化关键帧及点云保持完整 XYZ/四元数；显示体素采样不改高程。
- 稠密显示输出原名 `/go2_visual/dense_map`，由独立启动器重映射到 `/louti/visualization/dense_cloud`。LIO输入为 `/lio_sam/mapping/cloud_registered_raw` 和 `/lio_sam/mapping/path`。

外部运行依赖为机器狗已安装的 ROS1 Noetic、`livox_ros_driver2`、`lio_sam`、`imu_filter_madgwick`、NumPy，以及只读原生数据桥使用的 ROS2 Humble `nav_msgs`/`tf2_msgs` 环境。这里的复制和纯代码测试不证明目标机器的已编译包存在；启动器须在运行前检查实际安装包及配置。`paramsLivoxIMU.yaml`、内部 IMU 外参及 LIO-SAM 的高度/倾角约束来自实际安装，不能用本副本猜测覆盖。
