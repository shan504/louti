# 重新录制并整理楼梯路线

基于原版 9855c21 的跟随器和运动参数。本功能仅由新录制命令显式启用；旧路线不自动优化。保存地图、原始建图轨迹、标定、平地跟随和底盘控制不变。

## 录制

先暂停自主任务，把机器狗放回原地图起点并摆正原朝向。执行：

```bash
(
set -e
cd ~/go2_indoor_louti
sudo -v
export PATH="$HOME/go2_indoor_louti/runtime/bin:$PATH"
git -c http.proxy=http://127.0.0.1:17891 pull --ff-only
bash scripts/teach.sh indoor_stairs_nav2cm stairs_v4 --resilient --optimize-stairs
)
```

等待“录制已开始”再推摇杆。沿期望路线缓慢通过楼梯，在平台上完成实际转弯后再上下一段。无需手工打点，可以停下来调整。到终点遥控停稳，输入 `q` 回车：保存原始位姿、优化后连续路径和报告到 `runtime/patrol/taught/stairs_v4.json`。名字已存在时必须换新名字，旧文件不会覆盖。

录制不发送运动指令；遥控器负责走、停。终端每秒显示采样状态。Ctrl+C 保留逐帧采集日志，不会生成完整复走文件。

## 录制恢复和短缺段补齐

- 起点匹配成功后固定地图坐标锚点。沿途旧地图匹配失败仅记录，不再设置地图复核退出倒计时。
- `--resilient` 取消录制器的 90 秒初始化退出时间；实时位姿无效时先等恢复，终端继续显示状态。
- 在同一 LIO 会话内，恢复前后的真实源时间间隔允许最多 2 秒。超过原有 0.8 秒的短缺段，仅当端点位移不超过 15 厘米才允许连接。原时间戳不改写，补齐段单独记入报告；它是短段插值，并非补回真实传感器观测。
- 非单调源时间、会话切换、单步超过 35 厘米，或更长/更大的缺口，不会拼接成“已完成路线”。录制器仍留在终端、保留采集日志，明确提示断点；`q` 保存检查失败也不会直接退出。整段未观测的楼梯转角不能凭两端点确定形状。
- 这些是遥控录制的恢复策略，未修改自主复走的实时定位、命令超时或会话检查。

## 自动几何整理

先使用现有轨迹提取（2 厘米有界简化），然后对新路线执行固定版本 `stairs-local-v1`：

1. 合并局部“退回—重新前进”的小段。只检查原顺序中的首次向前重接，局部弧长最多 1.2 米、后退最多 50 厘米、横向残差最多 10 厘米、高度范围最多 25 厘米、垂向残差最多 14 厘米；必须重回原行进方向。较大的绕行、真实平台 U 形转弯和两条不同楼梯不按折返删除。
2. 对其余路线进行有界局部平滑，每个采样点偏离整理后的原折线最多 2 厘米。锁住端点、明显平台转角和坡度变化附近的点，避免全局样条切角。
3. 保留幸存转折点并将每段采样到不超过 7.5 厘米；短缺段在允许的端点之间插值，不添加中间停留点。
4. JSON 中 `positions/orientations/source_stamps` 保留全部已接收原始位姿；`prepared_route.points` 是实际复走几何；`prepared_route.report` 列出每处回摆处理、短缺段和残留急转弯。逐帧 `.partial.jsonl` 同时保留未采用的采样。

加载时从原始位姿重新计算并校验已保存的优化路径，不悄悄退回旧路线。剩余急转弯会提示，不会一律拉直：它可能是楼梯平台必须保留的转弯。

新配置保存为 `louti-taught-route-v2`；旧版软件会拒绝这个格式，避免忽略优化结果后误用原始回摆路线。新版仍兼容已有 v1 路线。

几何平滑不等于足端控制验证；楼梯最终仍需实机确认。当前代码不改变 Go2 原厂步态。

## 复走

录制保存成功后，遥控回起点和原朝向，再执行：

```bash
(
set -e
cd ~/go2_indoor_louti
sudo -v
export PATH="$HOME/go2_indoor_louti/runtime/bin:$PATH"
bash scripts/replay.sh restart indoor_stairs_nav2cm --route stairs_v4 --supervised-no-collision
)
```

终端先显示新路线校验和优化摘要，再持续显示运行日志。定位就绪后点击面板“开始巡检”。`--supervised-no-collision` 是此前人工监护模式；启动服务不会自动发送运动指令。Ctrl+C 仅退出运行日志，停车使用暂停。

## 参考和验证范围

- SCAN-Planner 作者建议固定跨楼层任务先遥控走一遍录包，再提取关键点：[issue 16](https://github.com/wuyi2121/SCAN-Planner/issues/16#issuecomment-6343138267)；楼梯入口、出口和目标关键点需保留：[作者回复](https://github.com/wuyi2121/SCAN-Planner/issues/16#issuecomment-5675413859)。其 [录点工具](https://github.com/wuyi2121/SCAN-Planner/blob/main/tools/README.md) 直接读取里程计。
- Open Navigation 的 [Teach and Repeat](https://github.com/open-navigation/opennav_teach_and_repeat) 提供保存前路径平滑以降低定位噪声。这里借鉴保存前整理的流程，未导入其二维控制器或无约束全局样条。
- 本仓库实现是独立的有界三维处理，不是 SCAN-Planner 论文算法的复现或实机效果保证。回归覆盖用户提供的 21.8 米回摆片段、双楼梯与平台转弯、真正台阶高度、横向绕行、短时位姿无效恢复、断点留存、优化缓存核验、原始数据和旧路线保留。
