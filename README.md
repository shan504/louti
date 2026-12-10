# Go2 室内楼梯导航 · louti

基于 SCAN-Planner 的独立室内工程，面向现有 Go2 EDU + Livox MID-360S。D435i 本阶段不参与主定位链路。**农场项目 `shan504/liosam` 的源文件与配置只读；经过验证的核心复制进本仓库，复用机载已安装程序，所有室内配置、日志与地图独立保存。**

## 当前入口：Elevator-LIO + SCAN-Planner

### 按已有建图轨迹连续复走

已建好图、每次放回原起点时，使用 `bash scripts/replay.sh start indoor_stairs_nav2cm`。自动加载原始三维 BODY 轨迹、轻量实时定位和整楼地图，启动后持续显示日志；明确点击原面板“开始巡检”或执行 `bash scripts/replay.sh run` 后才会运动。无需重新选楼层或目标，中间没有预设停留点，终点停车。此模式使用连续 Python 轨迹跟随器，经原运动门控执行；原 SCAN 多点入口保留。完整命令、暂停方式和限制见 [连续复走](docs/CONTINUOUS_REPLAY.md)，简化面板为 [foxglove_replay.json](visualization/foxglove_replay.json)。

### 保存地图后跨楼层巡检

新增 `scripts/patrol.sh` 入口，直接导入已有 Elevator-LIO `runtime/elevator/run_*` 点云和轨迹，生成独立的室内地图版本。原始地图不覆盖，不要求重新示教。原 Go2 布局保留左侧全楼三维图，右侧增加一楼/二楼切换、二维位置与朝向点击；目标高度由所选楼层的实测地面和机身高度解析。跨楼层路径沿已采集的三维楼梯轨迹连接，不按上下楼层相同 XY 直连。

```bash
bash scripts/patrol.sh deps                          # 首次仅安装 SciPy，并跑断网 ROS 测试；不编译 C++
bash scripts/patrol.sh prepare runtime/elevator/run_日期时间_编号 indoor_stairs
bash scripts/patrol.sh start indoor_stairs           # 加载地图、启动定位和界面；不启动运动
```

在 `ws://192.168.1.230:8766` 导入 [室内巡检 Go2 布局](visualization/foxglove_patrol.json)。先选机器狗当前所在楼层，用右侧 **2D pose estimate** 点击当前位置并拖动朝向；定位通过后，用 **2D pose** 依次添加一楼、二楼目标，明确点击“开始巡检”才会请求使能运动。队列可保存、加载、暂停、继续，地图 ID 防止混用不同地图。详见 [启动与保存地图巡检](docs/PATROL.md) 和 [面板操作](docs/PATROL_PANEL.md)。

定位采用以初始位姿为约束的完整三维 ICP，连续检测匹配质量；路径执行仍使用 SCAN，运动仍通过原有 Go2 门控。自动跨会话全局位置猜测、自动切换 Go2 爬楼步态不在此入口内。软件与隔离测试不等于已在实际楼梯上验证自主巡检；真实地图的可通行覆盖、定位匹配与运动通过性须在 Go2 上确认。下文 `record/navigate` 是保留的同会话示教入口。

按多楼层框架要求，主定位后端改为 [Elevator-LIO](https://github.com/xiaofan4122/Elevator-LIO)，固定版本 `48687967aaf20d5fa5f66195dd4e4e9b85849bc1`。它为 SCAN-Planner 提供定位支持，支持 ROS2 Humble。**楼梯使用标准完整三维 LIO，关闭电梯轿厢模式**，避免将上楼运动解释为轿厢运动。

```bash
bash scripts/elevator.sh build   # 首次仅增量编译新 lio 包，沿用已完成的驱动/SCAN
bash scripts/elevator.sh start   # 默认不使能运动
bash scripts/elevator.sh view    # 原 Go2 面板，8766 端口
bash scripts/elevator.sh logs
```

实际硬件配置继续从 `config/local` 读取，安装标定自动求逆为 Elevator-LIO 的 LiDAR←机身变换；保留原始 IMU/雷达时间戳，原始 Livox IMU 不额外乘 9.8。沿用现有室内 Go2 控制与 SCAN 接口，稠密显示复用农场独立副本的累积方法：1.5 cm 体素、局部初始精细体素 7.5 mm、显示上限 45 万点，每 3.5 秒刷新；完整三维姿态和阶梯高度不压平。

新镜像 `louti:elevator`，仍使用独立室内容器 `louti-indoor`。每次地图、处理后扫描帧、配置快照、轨迹和日志保存至 `runtime/elevator/run_*`。Python、标定和面板修改从仓库只读挂载，后续无需反复编译；仅修改 C++/依赖时才需重建该增量镜像。

完整命令见 [室内楼梯测试](docs/STAIRS_MAPPING.md)。原 Go2 面板布局保留，Elevator 显示/固定坐标系选择 `louti_ground`、关闭跟随，点云 `/louti/visualization/dense_cloud`，模型 `/louti/visualization/go2_model`。地面参考把模型、点云和轨迹一起对齐网格，保留真实三维高度，按建图会话保存；更新显示只执行 `bash scripts/elevator.sh view`，不用编译或重启建图。旧面板中的农场导航按钮还未映射到本工程，不能把保留布局视为已完成按钮适配。通过静止建图与遥控楼梯验证后，当前会话的 `scripts/louti record/navigate/arm` 接口可用于后续 SCAN 适配测试；默认不自动导航，不自动切步态。

农场 LIO-SAM 核心的独立复制入口 `scripts/stairs_mapping.sh` 保留为备用对照，来源见 [副本清单](vendor/farm_noetic/README.md)；不要与 Elevator-LIO 同时占用雷达。原 ROS2 FAST-LIO 入口也保留，下面旧安装章节主要描述该入口。**源码测试不等同于目标 Go2 上完成编译或爬楼实测。**

此版本完成独立环境和代码集成；真实标定/IP 需从 Go2 只读导入。仓库测试通过不能代表已在你的机器人上验证爬楼。首次路线须由操作者实地确认并示教，底层爬楼运动能力仍由 Go2 当前运动模式提供；本工程不自动切步态或站起。

## 保留的 FAST-LIO 入口组成

| 部分 | 实现 |
| --- | --- |
| 环境 | 独立 `louti:humble` 镜像、`louti-indoor` 容器；不改主机 ROS、农场镜像或服务 |
| 传感器 | 固定版本官方 MID360S 驱动、SDK2；保留驱动的 ROS 时间戳，检查两路数据是否过期、超前或重置 |
| 建图定位 | FAST-LIO ROS2；增加重力对齐初始化，避免倾斜雷达造成“楼层倾斜” |
| 机身位姿 | 真实 `base_link ← LiDAR` 标定与内部 LiDAR→IMU 外参分别组合，不重复变换 |
| 规划 | 固定版本 SCAN-Planner ROS2 核心；三维关键点序列、三维占据避障 |
| 控制 | Go2 Sport API，默认禁用；数据过期、控制冲突、路线失配立即锁定停机，恢复数据不自动恢复运动 |
| 路线 | XYZ **机身中心**位置；绑定当前建图会话，导航不重启 LIO |

代码来源和补丁见 [UPSTREAM.md](UPSTREAM.md)、[LIO_NOTES.md](docs/LIO_NOTES.md)、[SCAN_PATCHES.md](docs/SCAN_PATCHES.md)。

## 在 Go2 上安装（只做一次）

使用同一台已有 Docker 的 Go2。选择新的目录；不要在农场目录中执行。

```bash
cd ~
git clone https://github.com/shan504/louti.git go2_indoor_louti
cd ~/go2_indoor_louti
bash scripts/setup.sh
```

镜像第一次会下载 Humble、固定版本源码并编译，网络或机载算力较慢时需要较长时间，建议测试前完成。可用 `LOUTI_BUILD_JOBS=1 scripts/louti build` 降低编译内存。不会自动安装 Docker、升级主机包或修改 `.bashrc`。

已构建旧镜像且启动时出现 `imu stamp is in the future after fixed alignment` 或 `imu stamp is stale in ROS time`：更新仓库后可用 `docker build --network none -t louti:humble -f docker/Dockerfile.clock-fix .` 更新时钟模块。该补丁沿用本机现有室内镜像，不重新编译 C++，构建时会运行时钟回归测试；成功后用 `scripts/louti stop`、`scripts/louti start` 重建室内容器。启动阶段先丢弃驱动积压的旧包，等两路数据连续新鲜 1 秒后再输出；正常日志为 `Sensor startup settled`。源时间戳保持不变，10 秒不能就绪或运行后数据异常仍会锁定故障。时钟修复会开启新的建图会话，旧会话路线不能复用。

若原始 IMU 接收约 200 Hz、转发后却只有约 8 Hz，且里程计延迟约 0.4 秒，优先使用不编译 C++ 的 Python 更新：`docker build --network none -t louti:humble -f docker/Dockerfile.clock-fix .`。它将传感器改为原始 CDR 字节透传，避免 Python 逐点转换阻塞 IMU，并给初始里程计最多 15 秒的稳定窗口；源龄限制仍为 0.3 秒。`Dockerfile.fastlio-fix` 是另行选择的 FAST-LIO C++ 防护更新，日常 Python/显示调整不需要执行。成功后重启室内建图，并在静止状态运行 `docker exec -i louti-indoor /usr/local/bin/louti-entrypoint python3 - < scripts/diagnose_lio.py` 检查两路 IMU、里程计年龄和位姿变化。实际恢复情况以新实测为准。

然后只读复制现有硬件配置。`--livox-config` 必须替换成**当前实机驱动实际使用的 MID360S JSON 文件路径**，不能用本仓库示例 IP；网卡也使用实际连 Go2 的网卡。

```bash
python3 scripts/import_hardware.py \
  --body-from-lidar ~/.config/go2/body_from_lidar.json \
  --livox-config /实际路径/MID360S配置.json \
  --network-interface eth0
scripts/louti doctor
```

源文件只读，新副本在 `config/local/`，不上传 GitHub。重复导入会拒绝覆盖已有配置。驱动必须输出原始雷达坐标，导入器拒绝非零驱动外参。安装内参沿用同设备原工程与上游一致的 LiDAR→IMU 杠杆臂，见 `config/fastlio.yaml`；它与机身安装标定不是同一个变换。

## 当天测试流程

先按原工程正常流程停止农场运行任务与旧雷达驱动，保留其文件、容器镜像和服务配置。不要同时运行两个运动控制来源。Go2 保持可随时用遥控器接管，先在平地确认方向与停机，再测试一段楼梯。

**1. 启动建图，静止等待初始化。**

```bash
cd ~/go2_indoor_louti
scripts/louti start
scripts/louti logs
# 另一个终端可汇总查看状态
scripts/louti check
```

此时不会发送运动命令。可在另一个终端用 `scripts/louti shell` 进入独立 ROS 环境检查：

```bash
ros2 topic hz /louti/body_odom
ros2 topic echo /louti/localization_status --once
ros2 topic echo /louti/gate_status --once
```

`localization_status` 应为 `ready`；gate 尚无路线时不能启用属于正常情况。确认三维点云和机身方向、上楼时高度变化正确。传感器时钟故障需排除原因后重启建图并重新录路线。

需要 Foxglove 时执行 `bash scripts/foxglove.sh`，再用 `bash scripts/foxglove.sh logs` 查看桥接启动日志。首次会在已有室内镜像上安装官方 `ros-humble-foxglove-bridge`，生成独立 `louti:foxglove` 镜像；下载使用当前 shell 的代理变量，不重新编译 C++ 或重启建图。更新已有显示用 `bash scripts/foxglove.sh restart`，只替换室内可视化容器。Foxglove 选择 **Foxglove WebSocket**，连接 `ws://机器狗无线IP:8766`，继续使用现有 Go2 面板，保留导航区域；3D 的坐标系设为 `louti_world`、关闭跟随，点云选 `/louti/visualization/dense_cloud`，模型选 `/louti/visualization/go2_model`，状态选 `/louti/localization_status`。无需导入新布局；另附的 [`visualization/foxglove.json`](visualization/foxglove.json) 仅供独立诊断选用。显示 Go2 固定站姿模型和最近 3 秒、最多 10 万点的稠密实测点云；保留真实安装外参和完整三维姿态，模型不代表实时关节状态。红色模型与状态文字表示定位尚不可用。它是有界显示窗口，不是保存的完整地图。桥接只提供室内话题查看和连接图，不提供运动指令或服务调用。停止可视化用 `bash scripts/foxglove.sh stop`，建图继续运行。

**2. 遥控示教并记录路线。**

```bash
scripts/louti record stairs01
```

在起点按 Enter 记录第一点；遥控前进，每隔约 0.3–0.5 m、楼梯入口/出口和转向平台记录一点。相邻点不得超过 1.5 m。`u` 撤销，`q` 保存。记录的是实时机身高度，不要手工统一改成楼层地面高度。

记录后**保持 `louti-indoor` 和 LIO 运行**，遥控回到第一个点附近，机身朝向第一段路线（偏差不超过约 29°）。当前版本不包含旧地图重定位：重启 LIO 后旧路线会被拒绝，不能通过改 session_id 绕过。

**3. 启动路线规划，再启用运动。**

终端 A（保持运行）：

```bash
scripts/louti navigate stairs01
```

终端 B：

```bash
scripts/louti arm
```

`arm` 只有在当前路线、实时位姿/点云/时钟、控制命令和机器人 DDS 接口均有效且无其他控制来源时才成功。默认速度上限前进 0.20 m/s、横移 0.08 m/s、偏航 0.35 rad/s；这些是初测配置，不是已测最优参数。故障会锁定禁用，需要先查看原因，再明确重新启用。

**4. 保存当前地图窗口并停止。**

```bash
scripts/louti disarm
scripts/louti save-map
# 结束当天建图时再执行；这会结束当前路线坐标会话
scripts/louti stop
```

中止导航终端也会使命令超时并停机；物理遥控接管仍应始终可用。

## 范围与当前限制

- SCAN 的未知空间不是完整的负障碍/悬崖检测。路线走廊约束能限制明显偏离，但不证明楼梯边沿有足端支撑；首次只测已检查、已示教的路线，禁止任意向未知楼梯区域点击目标。
- 这是实时 LIO + SCAN + 同会话路线版本，不声称已实现多层全局回环、跨次重定位或完整足端规划。地图保存为当前 FAST-LIO 局部窗口，不等于完整全楼地图。
- 驱动和运动网络最终共用同一台 Go2，软件项目独立不代表能同时抢占雷达 UDP 端口或 Sport API。
- CI 验证 x86_64 Humble 编译及无硬件 ROS 测试；arm64/实际网卡、SDK 停机响应、标定精度和楼梯通过率需实机验证。

## 开发验证

```bash
python3 -m unittest discover -s tests -v
bash -n scripts/louti scripts/setup.sh scripts/doctor.sh docker/entrypoint.sh
```

[GitHub Actions](https://github.com/shan504/louti/actions) 另执行完整 Humble 镜像构建和隔离 ROS 控制器/规划器测试。测试不启动真实运动桥接。所有室内地图、路线和日志写入 `runtime/`；真实硬件配置只写入 `config/local/`。

显示进程以较低 CPU 优先级运行，点云只取最新输入并限为 5 Hz 解码、1 Hz 输出；机器人网格只在状态变化或订阅刷新时发送，平时仅更新小型位姿 TF。初始化必须连续至少 20 条、持续 1 秒新鲜里程计后才报告 ready；运行后的故障保护保持有效。
