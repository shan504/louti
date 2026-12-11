#!/usr/bin/env python3
"""Validate the complete saved map and continuous replay, without ROS or writes."""
import argparse
import json
from pathlib import Path

from louti_bringup.patrol_map import PatrolMap
from louti_bringup.stair_landing import landing_sections
from louti_bringup.taught_optimization import arc_length
from louti_bringup.taught_route import load_replay_route


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('map_directory', type=Path)
    parser.add_argument('--route', type=Path)
    args = parser.parse_args()
    # Mission startup uses PatrolMap too. Validate its schema, all arrays,
    # indices and identity *before* replay.sh stops the existing live session.
    # This loads existing graph data only; extraction does not search or snap it.
    saved = PatrolMap(args.map_directory)
    replay = load_replay_route(saved, args.route, forward_stairs=True)
    if args.route:
        print(f'本次复走使用新录轨迹：{args.route.name}；保存地图不变。', flush=True)
        alignment = json.loads(args.route.read_text()).get('recording_alignment')
        if alignment:
            print(f'录制坐标：起点地图锚定＋连续 LIO；沿途地图未确认 {alignment["map_unconfirmed_samples"]} 帧。'
                  '这不代替复走时的实时定位检查。', flush=True)
        preparation = json.loads(args.route.read_text()).get('prepared_route')
        if preparation:
            report = preparation['report']
            print(f'已校验保存的楼梯优化路线：{report["local_pockets_removed"]} 处局部回摆合并；'
                  f'最大平滑位移 {report["max_smoothing_shift_m"]*100:.1f} 厘米。', flush=True)
            print(f'楼梯滑退向前整理：{len(replay.stair_slip_repairs)} 处；原始录制文件保留。', flush=True)
            for edit in replay.stair_slip_repairs:
                print(f'  保存路线 {edit["start_arc_m"]:.2f}–{edit["end_arc_m"]:.2f} 米：'
                      f'回退 {edit["retreat_m"]*100:.1f} 厘米、回落 {edit["vertical_drop_m"]*100:.1f} 厘米；'
                      '改为连接同向上行的重接点。', flush=True)
    print(f'已生成连续复走路线：{replay.length_m:.2f} 米，{len(replay.points)} 个连续路径采样。', flush=True)
    print(f'局部短折返已合并：{replay.small_backtracks_removed} 处；'
          f'整理前 {replay.length_before_cleanup_m:.2f} 米 → 执行 {replay.length_m:.2f} 米。', flush=True)
    sections = landing_sections(replay.points, arc_length(replay.points))
    print(f'上楼后转弯：识别到 {len(sections)} 段直线爬升及水平平台入口。', flush=True)
    for section in sections:
        print(f"  执行路线 {section['start_arc_m']:.2f}–{section['gate_arc_m']:.2f} 米："
              f"平台入口高度 {section['gate_position'][2]:.2f} 米；到平台入口后放开转向。", flush=True)
    if not sections:
        print('未识别到可靠的平台入口，沿用普通跟随；不能据此确认三个楼梯段已处理。', flush=True)
    print(f'起点 XYZ：{replay.points[0].round(3).tolist()}；终点 XYZ：{replay.points[-1].round(3).tolist()}。', flush=True)
    print('保留原始先后顺序与楼梯高度，中间不设停留点；此检查未启动运动。', flush=True)


if __name__ == '__main__':
    main()
