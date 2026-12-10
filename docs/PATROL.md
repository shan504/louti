# 使用已有室内地图进行跨楼层巡检

本入口只使用 `shan504/louti` 的保存地图和运行目录；农场工程保持只读。地图的楼层高度、机身轨迹、外参和地图身份一起保存，重新启动后不要求重新录制同会话路线。无法从已保存数据确认的通道会被拒绝，不以直线替代缺失的楼梯连接。

## 你已保存的地图

```text
/home/unitree/go2_indoor_louti/runtime/elevator/run_20261210_114827_kxQo
```

导入使用该目录下 `pcd/` 的已处理世界点云、`logs/**/post_state.csv` 的实际轨迹、`config/sensors/go2.yaml` 的外参快照。新地图写入 `runtime/patrol/maps/indoor_stairs`；源文件不修改。默认选择最低/最高稳定层作为一楼/二楼，中间楼梯平台保留为三维连接。导入会打印识别到的地面高度；超过两层的场景需要显式配置楼层，不能套用两层标签。

## 首次启动

在 Go2 SSH 终端执行：

```bash
(
set -e
cd ~/go2_indoor_louti
sudo -v
export PATH="$HOME/go2_indoor_louti/runtime/bin:$PATH"
export http_proxy=http://127.0.0.1:17890
export https_proxy="$http_proxy" HTTP_PROXY="$http_proxy" HTTPS_PROXY="$http_proxy"
git -c http.proxy="$http_proxy" pull --ff-only
bash scripts/patrol.sh deps
bash scripts/patrol.sh prepare \
  "$HOME/go2_indoor_louti/runtime/elevator/run_20261210_114827_kxQo" indoor_stairs
bash scripts/patrol.sh start indoor_stairs
)
```

`deps` 复用已有 `louti:foxglove`，只安装 SciPy 二进制包，随后在 `--network none` 的容器运行合成地图 ROS 测试；不编译 Elevator-LIO/SCAN，不连接机器狗运动接口。`prepare` 是一次离线数据处理，点云多时需要等待，不能中途断电。地图名已存在时拒绝覆盖。

`start` 复用或启动独立 Elevator-LIO，并启动 `louti-patrol`；已有室内可视化会被停止以释放 8766。加载与添加目标不会使能运动。仅在明确点击开始/继续、地图匹配和路线检查通过后，任务管理器才向原有门控申请使能。

启动后终端会持续显示中文操作回执、当前目标进度、地图定位、实时里程计和运动门控状态，每 5 秒输出心跳。再次执行同一地图的 `start` 会接回日志，保留当前会话及全部目标。`Ctrl+C` 只退出日志查看；停止运动使用面板暂停或下面的 `disarm`。需要继续执行后续命令时，使用 `start MAP_NAME --detach`。

Elevator 启动会根据室内 Livox 配置，为已验证的雷达网口 `eth0` 补齐接收地址和单雷达 `/32` 路由。当前设备需要 `192.168.1.5/32` 与到 `192.168.1.156/32` 的路由；保留 `eth0` 的 `192.168.123.18`、无线地址和默认路由。地址配置为临时运行设置，下次启动会幂等检查和恢复。命令前的 `sudo -v` 用于该网络设置和 Docker 权限，不修改农场代码或网络配置文件。

## 原 Go2 面板操作

1. Foxglove 连接 `ws://192.168.1.230:8766`，导入 `visualization/foxglove_patrol.json`。这是原 Go2 布局的室内副本；旧农场面板文件不修改。
2. 在运行 Foxglove 的**同一台电脑**打开 `http://192.168.1.230:8767`，等页面显示点击时钟校准成功。Foxglove 点击使用电脑时间；此步骤只校准点击消息，不改变机器狗系统、雷达或里程计时间。巡检容器重启后重新打开一次。
3. 每次把机器狗放在保存地图的**原始起点、保持原朝向**并静止。启动入口自动使用保存的起点位姿进行地图匹配，不再要求手动初始点位；仍须等连续扫描匹配通过。位置改变时，可选用右图 **2D pose estimate** 手动校正。定位失效时隐藏全楼视图中的机器人模型，避免误读旧变换。
4. 在右图激活 **2D pose**，选择目标楼层，在**浅色可通行地面**点击目标并拖动朝向。灰色点云只提供环境参照，不等于可通行区域。目标自动取得该层的机身高度；左侧显示全楼目标和准备好的路线。
5. 按顺序添加多点，然后明确点击“开始巡检”。暂停后需明确点击继续；定位恢复、重启、加载队列都不会自动恢复运动。

可用“保存队列/加载队列”复用默认 `patrol` 队列；队列按地图 ID 分目录保存在 `runtime/patrol/queues/`。不同地图之间不复用坐标；已完成索引也被保存，加载后仍需确认定位并明确继续。点位目标受实测支持、净空和连通性限制，不能点击未知区域或把墙后目标吸附成跨墙路线。

浅色区域是叠加在点云上的可选落点提示，没有改变保存点云。它只显示当前所选楼层的平面区域，楼梯中段不按一楼或二楼平面铺格。跨层规划使用保存轨迹和点云支持的三维楼梯连接；只有实际连接检查通过才能执行，不能以楼上和楼下的两个目标推断楼梯已经连通。原绿色方格仍可作为诊断图层手动打开。

## 以后使用同一张地图

```bash
cd ~/go2_indoor_louti
sudo -v
export PATH="$HOME/go2_indoor_louti/runtime/bin:$PATH"
bash scripts/patrol.sh start indoor_stairs
```

无需再次 `deps`、`prepare` 或重新建图。每次重新启动后，机器狗位于原始起点并保持原朝向时会自动匹配；匹配通过后加载队列并开始/继续。

## 已有地图的二楼地面修复

现场旧地图一楼有 1118 个可选格，二楼只有 13 个；二楼地面被选为 Z=2.933，而实际点云另有约 Z=3.20 的候选平面。修复使用已缓存的点云、原始机身轨迹，以及一楼实测的机身离地高度重新评估上层平面，保留一楼参数和原足迹/障碍检查。只有得到更多实测支撑格、原目标在新图中仍有效时才保存新的地图。不会把所有彩色点云当成自由地面。

```bash
(
set -e
cd ~/go2_indoor_louti
sudo -v
export PATH="$HOME/go2_indoor_louti/runtime/bin:$PATH"
git -c http.proxy=http://127.0.0.1:17890 pull --ff-only
bash scripts/patrol.sh shutdown
bash scripts/patrol.sh repair indoor_stairs indoor_stairs_fixed
bash scripts/patrol.sh start indoor_stairs_fixed --detach
docker exec louti-patrol bash /project-code/docker/elevator-entrypoint.sh \
  ros2 topic pub --once /louti/patrol/action std_msgs/msg/String "{data: 'load:recovered'}"
bash scripts/patrol.sh logs
)
```

旧地图和旧队列保留；新地图在 `runtime/patrol/maps/indoor_stairs_fixed`，通过逐点验证的原目标保存为新图的 `recovered` 队列。修复只处理缓存数据，不重新采图或编译。新图的点选吸附范围为 0.50 米，最终落点仍必须是同层已有支撑格。导入更新后的面板并打开点击时钟校准页；以后启动使用 `bash scripts/patrol.sh start indoor_stairs_fixed`。

已有地图和巡检镜像，仅更新 Python/面板时：

```bash
(
set -e
cd ~/go2_indoor_louti
sudo -v
export PATH="$HOME/go2_indoor_louti/runtime/bin:$PATH"
git -c http.proxy=http://127.0.0.1:17890 pull --ff-only
bash scripts/patrol.sh restart indoor_stairs
)
```

此命令正常禁用运动并重启巡检容器，保留正在运行的 Elevator-LIO 和已保存地图，不运行 `deps`、`prepare` 或编译。重新导入更新的面板文件，并打开点击时钟校准页面。尚未主动保存的队列不要假定会自动恢复；加载已保存队列也不会启动运动。

## 起点接入与 2 厘米额外障碍余量

现场地图保存起点为 `[-0.209, -0.040, -0.200]`，第一条保留的轨迹节点相距约 0.651 米；旧版统一的 0.40 米接入限制会在定位有效时仍拒绝规划。新版本允许沿保存的、实际走过的短距离起步轨迹接入目标所在的连通路线，保留三维高度及沿途障碍检查。不会将起点直接连到墙后或另一楼层，也不把未观测空洞填成自由地面。

下面从已经修复楼层的缓存地图生成新导航图，不重新采图、不编译，也不重启已经健康的雷达/LIO。额外障碍余量设置为 0.02 米；它加在物理机身占地外，并不是把机器狗半径改为 2 厘米。生成地图及 SCAN 局部规划使用同一项水平余量，局部栅格仍按自身分辨率离散化。

```bash
(
set -e
cd ~/go2_indoor_louti
sudo -v
export PATH="$HOME/go2_indoor_louti/runtime/bin:$PATH"
git -c http.proxy=http://127.0.0.1:17890 pull --ff-only
bash scripts/patrol.sh stop
bash scripts/patrol.sh refine indoor_stairs_fixed indoor_stairs_nav2cm
bash scripts/patrol.sh start indoor_stairs_nav2cm
)
```

原地图保留，新图首次启动后重新选点。后续直接使用 `start indoor_stairs_nav2cm`，不要重复 `refine`。更新面板 JSON 后，绿色诊断方格默认隐藏，已有可通行地面改为浅蓝灰色连续区域；这只是显示方式，未知区域仍透明。

## 停止与日志

```bash
bash scripts/louti disarm          # 立即请求软件停止运动
bash scripts/patrol.sh stop        # 停止巡检和界面；保留实时 LIO 运行
bash scripts/patrol.sh shutdown    # 停止巡检，并正常结束/保存本次实时 LIO
bash scripts/patrol.sh logs        # 持续显示中文状态、操作回执和阻塞原因
bash scripts/patrol.sh status      # 采样 2 秒后输出状态并返回
bash scripts/patrol.sh raw-logs    # 原始巡检容器日志（含 Python 异常）
docker logs --follow --tail 100 louti-indoor  # 上游雷达及 Elevator-LIO 原始日志
```

日志入口只读，不重启容器或发送运动指令。若里程计一直显示 `waiting for first LIO odometry`，表示本次上游建图会话尚未向机身适配器提供第一帧里程计；手动设置初始点或重复点击开始不能补足实时位置，应从 `louti-indoor` 日志查雷达、时钟接入和 LIO 初始化。

已确认的一次故障是接收地址 `192.168.1.5` 缺失，导致 Livox `bind failed`，继而两路传感器收到零包、时钟启动超时。更新后执行 `shutdown` 再 `start indoor_stairs_fixed`：启动入口恢复雷达网络，并启动新的传感器会话清除旧超时状态。仅重启巡检界面无法恢复已锁定的上游会话；无需编译或重新建图。

继续使用遥控建图时，停止 patrol 后可用 `bash scripts/elevator.sh view` 恢复建图显示。农场的导航按钮、路线与运动输出不能与此入口同时运行。

## 验证范围

已提供源代码回归、合成上下楼层地图的端到端坐标/规划测试，以及断网 ROS 节点联通测试。它们验证软件几何、消息、队列和禁用行为，不证明现场楼梯具有足端支撑，也不证明 Go2 已选择合适的爬楼运动模式。此入口不调用站起、步态切换或低层关节控制；需沿用已遥控验证可爬该楼梯的 Go2 模式，首次自主运行验证单段楼梯及停止响应。
