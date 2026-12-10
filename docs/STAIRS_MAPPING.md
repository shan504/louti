# Elevator-LIO 室内楼梯测试

主链为 MID360S → 原始字节时钟转发 → Elevator-LIO → 机身位姿/SCAN/Go2 控制接口。农场仓库只读，实际标定复用其已导入室内的副本；地图、日志、配置快照保存在本仓库。

在机器狗 `unitree@192.168.1.230` 的终端执行：

```bash
(
set -e
cd ~/go2_indoor_louti
sudo -v
export PATH="$HOME/go2_indoor_louti/runtime/bin:$PATH"
export http_proxy=http://127.0.0.1:17890
export https_proxy="$http_proxy" HTTP_PROXY="$http_proxy" HTTPS_PROXY="$http_proxy"
git -c http.proxy="$http_proxy" pull --ff-only
if docker inspect louti-foxglove >/dev/null 2>&1; then bash scripts/foxglove.sh stop; fi
if docker inspect louti-indoor >/dev/null 2>&1; then bash scripts/elevator.sh stop; fi
bash scripts/elevator.sh build
bash scripts/elevator.sh start
bash scripts/elevator.sh view
bash scripts/elevator.sh logs
)
```

17890 是已经建立的代理转发，仅用于下载。新增 Elevator-LIO 首次需要编译一次，只构建新 `lio` 包；沿用本机 `louti:humble` 中已有 Livox SDK/驱动、SCAN 和 Humble。不会重编这套基础环境，也不修改农场镜像。后续正常启动省略 `build`。

如果编译日志出现 `c++: fatal error: Killed signal terminated program cc1plus`，说明编译进程被系统杀掉，并行编译内存压力是常见原因。构建默认已改为单任务，同时设置 `MAKEFLAGS` 与 `CMAKE_BUILD_PARALLEL_LEVEL`，避免 colcon 按 CPU 核数另加并行参数。旧 legacy Docker 失败容器保留时，用日志中 Step 13 的真实容器 ID 续编：

```bash
bash scripts/resume_elevator_build.sh 9ae05f1185d2
```

脚本核对停止状态、编译命令和固定源码/补丁版本，保留已完成的对象文件，离线续编并完成镜像收尾。不会启动原失败容器的高并行命令，不清除构建缓存，不修改农场或主机交换分区。

启动先保持静止，完成约 200 条 IMU 初始化和初始雷达地图。确认累积点云、机身方向和高度稳定，再用 Go2 原遥控器/已有运动模式进行楼梯采集。该入口不自动站起、切爬楼步态或使能运动。

Foxglove 保持 `ws://192.168.1.230:8766`，继续使用原 Go2 面板：

| 设置 | 值 |
| --- | --- |
| 固定坐标系 | `louti_world`，关闭视角跟随 |
| 累积稠密点云 | `/louti/visualization/dense_cloud` |
| 机器狗模型 | `/louti/visualization/go2_model` |
| 路径 | `/louti/lio/path` |
| 定位状态 | `/louti/localization_status` |

原面板中的农场运动/导航按钮没有重新接线，当前桥仅提供查看；保留导航区域不代表按钮已经适配。显示每 3.5 秒更新，沿用农场的真实点体素保留算法，保留完整高度。模型位置姿态为估计值，腿部仍为固定站姿。

`scripts/louti record/navigate/arm` 使用同一室内容器及会话接口。只有在新后端建图稳定、姿态方向正确并完成遥控楼梯验证后，才进入 SCAN 导航测试；不是直接启动旧农场 Nav2 或复用旧路线。

停止并保存：

```bash
bash scripts/elevator.sh stop
```

查看日志时按 Ctrl+C 只退出日志跟随，停止建图必须执行上述 stop。本次保存目录在启动终端打印，也可在 `runtime/elevator/run_*` 查看：`pcd/` 保存逐处理帧点云和正常退出时合并的 PCD，`logs/` 为轨迹和日志，`config/` 为本次配置快照。逐帧点云经过近距/点序筛选与去畸变；上游默认合并地图为有效匹配点的 10 cm 体素结果，不能当作完整稠密地图。稠密显示的 45 万点上限不截断逐帧文件。日志会明确报告保存情况；进程被强杀时不能假定最终合并 PCD 已生成。

楼梯配置关闭电梯轿厢模式；这不关闭三维估计，也不压平 Z。以后实际乘电梯需要单独启用并验证电梯模式，不应在狭窄楼梯间开启自动轿厢检测。

备用对照入口 `bash scripts/stairs_mapping.sh` 复用已安装的 Noetic LIO-SAM/Go2 原生里程计，独立 master 11331，保存到 `runtime/stairs`。该备用入口不使用 Elevator-LIO，不能与主入口同时运行。
