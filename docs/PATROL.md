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

## 原 Go2 面板操作

1. Foxglove 连接 `ws://192.168.1.230:8766`，导入 `visualization/foxglove_patrol.json`。这是原 Go2 布局的室内副本；旧农场面板文件不修改。
2. 在运行 Foxglove 的**同一台电脑**打开 `http://192.168.1.230:8767`，等页面显示点击时钟校准成功。Foxglove 点击使用电脑时间；此步骤只校准点击消息，不改变机器狗系统、雷达或里程计时间。巡检容器重启后重新打开一次。
3. 选择机器狗**当前**所在楼层。在右侧窗口选择发布工具的 **2D pose estimate**，点机器狗当前位置、拖动指明朝向。此操作提供地图定位初值，不会移动机器狗。等待顶部状态显示地图定位就绪；如果初值被拒绝，顶部反馈显示原因。定位失效时隐藏全楼视图中的机器人模型，避免误读旧变换。
4. 切换为 **2D pose**，选择目标楼层，点击目标并拖动朝向。右侧显示被选楼层的实测可通行区域，目标自动取得该层的机身高度；左侧显示全楼目标和准备好的路线。
5. 按顺序添加多点，然后明确点击“开始巡检”。暂停后需明确点击继续；定位恢复、重启、加载队列都不会自动恢复运动。

可用“保存队列/加载队列”复用默认 `patrol` 队列；队列按地图 ID 分目录保存在 `runtime/patrol/queues/`。不同地图之间不复用坐标；已完成索引也被保存，加载后仍需确认定位并明确继续。点位目标受实测支持、净空和连通性限制，不能点击未知区域或把墙后目标吸附成跨墙路线。

## 以后使用同一张地图

```bash
cd ~/go2_indoor_louti
sudo -v
export PATH="$HOME/go2_indoor_louti/runtime/bin:$PATH"
bash scripts/patrol.sh start indoor_stairs
```

无需再次 `deps`、`prepare` 或重新建图。每次重新启动后，在当前所在楼层设置初始位姿，匹配通过后加载队列并开始/继续。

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

## 停止与日志

```bash
bash scripts/louti disarm          # 立即请求软件停止运动
bash scripts/patrol.sh stop        # 停止巡检和界面；保留实时 LIO 运行
bash scripts/patrol.sh shutdown    # 停止巡检，并正常结束/保存本次实时 LIO
bash scripts/patrol.sh logs        # 巡检、地图定位及界面日志
```

继续使用遥控建图时，停止 patrol 后可用 `bash scripts/elevator.sh view` 恢复建图显示。农场的导航按钮、路线与运动输出不能与此入口同时运行。

## 验证范围

已提供源代码回归、合成上下楼层地图的端到端坐标/规划测试，以及断网 ROS 节点联通测试。它们验证软件几何、消息、队列和禁用行为，不证明现场楼梯具有足端支撑，也不证明 Go2 已选择合适的爬楼运动模式。此入口不调用站起、步态切换或低层关节控制；需沿用已遥控验证可爬该楼梯的 Go2 模式，首次自主运行验证单段楼梯及停止响应。
