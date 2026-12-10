#!/usr/bin/env python3
"""Adapt a copied Go2 layout to a clear indoor patrol operator view.

Original Go2 panel copy: shan504/liosam@3e983595610eb91096babf836774110aa48463ff,
 navigation/original_go2/docs/foxglove_go2_navigation.json (read-only).
Native Publish and Markdown config fields verified against the official SDK:
https://github.com/foxglove/foxglove-sdk/blob/main/python/foxglove-sdk/python/foxglove/layouts/__init__.py
MarkdownConfig uses renderMode/messagePath/fontSize; PublishConfig uses
advancedView=false for a button without the JSON editor. No extension is needed.
"""
import argparse
import copy
import json
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[1]
PREFIX = '/louti/patrol/'


def publish(topic, value, label, color='#326bb7'):
    return {'topicName': topic, 'datatype': 'std_msgs/msg/String',
            'value': json.dumps({'data': value}, ensure_ascii=False),
            'advancedView': False, 'buttonText': label,
            'buttonTooltip': label, 'buttonColor': color,
            'foxglovePanelTitle': label}


def split(first, second, direction='row', percentage=50):
    return {'first': first, 'second': second, 'direction': direction,
            'splitPercentage': percentage}


def row(items):
    if not items:
        return None
    if len(items) == 1:
        return items[0]
    return split(items[0], row(items[1:]), percentage=100/len(items))


def layout_leaves(tree):
    if isinstance(tree, str):
        return [tree]
    if isinstance(tree, dict):
        return layout_leaves(tree.get('first')) + layout_leaves(tree.get('second'))
    return []


def cloud_style():
    return {'visible': True, 'pointSize': 1.2, 'colorMode': 'colormap',
            'colorField': 'z', 'colorMap': 'turbo', 'decayTime': 0}


def markdown_message(topic, title, size):
    return {'renderMode': 'message', 'messagePath': topic+'.data',
            'fontSize': size, 'foxglovePanelTitle': title}


INSTRUCTIONS = '''**固定起点启动：无需手点初始位姿**

1. **放回起点**：机器狗放在本次地图的建图起点，朝向与建图开始时一致，保持静止。
2. **校准点位时钟**：[点击打开校准页](http://192.168.1.230:8767)。用 Foxglove 所在电脑的浏览器打开；服务重启后重新校准。
3. **等待自动定位**：确认顶部状态已显示定位有效，再开始巡检。
4. **选楼层、加目标**：点蓝色楼层按钮，确认“当前楼层”已改变。激活右图发布箭头，选择 **2D 位姿**，在**浅色可通行地面**点击并拖出朝向。地图出现编号且队列增加，才算成功；失败原因看“操作反馈”。
5. **开始巡检**：点绿色按钮，查看上方是否接受或说明尚未满足的条件。

浅色地面表示地图已有的可通行区域；灰色点云用于辨认现场，未确认地面不作通行显示。普通选择工具不会添加目标。

**可选校正**：位置改变时可手动校正。右键或长按发布箭头，选 **2D 位姿估计**，在实际位置拖出朝向。
'''


def patch_layout(source, floors=None):
    out = copy.deepcopy(source)
    panels = out.get('configById')
    if not isinstance(panels, dict) or 'layout' not in out:
        raise ValueError('Expected a Foxglove layout export')
    original_leaves = list(dict.fromkeys(layout_leaves(out['layout'])))
    views = [k for k in original_leaves if k.startswith('3D!')]
    if len(views) < 2:
        raise ValueError('The original Go2 layout must contain two 3D panels')
    floors = floors or [{'id':'floor_1','label':'一楼'}, {'id':'floor_2','label':'二楼'}]
    floor_ids = [str(f['id']) for f in floors]
    if not floor_ids or len(set(floor_ids)) != len(floor_ids) or any(not re.fullmatch(r'floor_[1-9][0-9]*', f) for f in floor_ids):
        raise ValueError('Expected distinct floor_N identifiers')
    left, right = views[:2]
    generated = {k for k in panels if k.startswith('Publish!louti_floor_') or k in {
        'Publish!louti_undo','Publish!louti_clear','Publish!louti_save','Publish!louti_load',
        'RawMessages!louti_floor','Markdown!louti_state','Markdown!louti_feedback',
        'Markdown!louti_queue','Markdown!louti_help'}}
    for key in generated:
        del panels[key]
    for key in (left,right):
        panels[key].setdefault('cameraState', {})
        panels[key]['followMode'] = 'follow-none'
        panels[key]['transforms'], panels[key]['layers'] = {}, {}
        panels[key]['topics'] = {}
    panels[left].update(fixedFrame='louti_map_ground', followTf='louti_map_ground',
                        foxglovePanelTitle='全楼三维地图 · 机器人与巡检路线')
    panels[left]['cameraState'].update(perspective=True, phi=55, distance=12)
    panels[left].pop('publish', None)
    panels[left]['topics'] = {
        PREFIX+'map_cloud': cloud_style(),
        '/louti/visualization/dense_cloud': {'visible': False},
        '/louti/visualization/go2_model': {'visible': True},
        PREFIX+'goals': {'visible': True}, PREFIX+'route': {'visible': True,'lineWidth':.04},
    }
    panels[right].update(fixedFrame='louti_selected_floor', followTf='louti_selected_floor',
                         foxglovePanelTitle='楼层导航 · 点击地面并拖出朝向')
    panels[right]['cameraState'].update(perspective=False, phi=0, thetaOffset=0)
    panels[right]['topics'] = {
        # Native OccupancyGrid custom colors render adjacent known free cells
        # as one surface. Unknown (-1) cells stay fully transparent.
        PREFIX+'floor_grid': {'visible':True,'colorMode':'custom',
                             'minColor':'#9fb9caa6','maxColor':'#c34f4f99',
                             'unknownColor':'#00000000','invalidColor':'#f59e0b99'},
        PREFIX+'floor_cloud': {'visible':True,'pointSize':.7,'colorMode':'flat',
                              'flatColor':'#8f9aa066','decayTime':0},
        PREFIX+'floor_walkable': {'visible':False}, PREFIX+'floor_goals': {'visible':True},
        PREFIX+'floor_live_cloud': {'visible':True,'pointSize':2.,'colorMode':'flat',
                                    'flatColor':'#36e5ffff','decayTime':0},
        PREFIX+'floor_robot': {'visible':True},
    }
    panels[right]['publish'] = {
        'type':'pose','poseTopic':PREFIX+'goal','pointTopic':PREFIX+'unused_point',
        'poseEstimateTopic':PREFIX+'initialpose','poseEstimateXDeviation':.3,
        'poseEstimateYDeviation':.3,'poseEstimateThetaDeviation':.26179939,
    }
    actions = {
        'start': ('开始巡检','#227b3a'),
        'pause': ('暂停运动','#c52430'),
        'resume': ('继续巡检','#326bb7'),
        'cancel': ('取消巡检','#b76b12'),
    }
    action_keys = {}
    for key, panel in list(panels.items()):
        if not key.startswith('Publish!'):
            continue
        topic, value = panel.get('topicName'), None
        try:
            value = json.loads(panel.get('value', '{}')).get('data')
        except (TypeError,ValueError):
            pass
        action = None
        if topic == '/control/enable':
            action = 'start' if value is True else 'pause'
        elif topic == '/navigation/cancel':
            action = 'cancel'
        elif topic == '/navigation/resume':
            action = 'resume'
        elif topic == PREFIX+'action' and isinstance(value, str) and value in actions:
            action = value
        if action and action not in action_keys:
            action_keys[action] = key
            panels[key] = publish(PREFIX+'action',action,*actions[action])
    for action, (label,color) in actions.items():
        if action not in action_keys:
            key = 'Publish!louti_'+action
            action_keys[action] = key
            panels[key] = publish(PREFIX+'action',action,label,color)
    for action,title in [('start','开始'),('pause','暂停'),('resume','继续'),('cancel','取消')]:
        panels[action_keys[action]]['foxglovePanelTitle']=title
    panels[action_keys['start']]['buttonTooltip']='开始巡检（会运动）'
    old_status = set()
    for key, panel in panels.items():
        if key.startswith('RawMessages!'):
            topic = panel.get('topicPath')
            if topic in {'/localization/valid','/localization/status','/operator/status',
                         PREFIX+'localization_valid',PREFIX+'localization_status',PREFIX+'status',
                         PREFIX+'display_status'}:
                old_status.add(key)
    floor_buttons=[]
    for floor in floors:
        key='Publish!louti_'+str(floor['id'])
        panels[key]=publish(PREFIX+'floor',str(floor['id']),str(floor.get('label',floor['id'])))
        panels[key]['foxglovePanelTitle']='切换楼层'
        floor_buttons.append(key)
    extras=[]
    for suffix,action,label in [('undo','undo','撤销末点'),('clear','clear','清空目标'),
                               ('save','save:patrol','保存路线'),('load','load:patrol','加载路线')]:
        key='Publish!louti_'+suffix
        panels[key]=publish(PREFIX+'action',action,label,'#607d8b')
        panels[key]['foxglovePanelTitle']={'undo':'撤销','clear':'清空','save':'保存','load':'加载'}[suffix]
        extras.append(key)
    panels['Markdown!louti_state']=markdown_message(PREFIX+'ui_state','当前状态 · 先确认定位',18)
    panels['Markdown!louti_feedback']=markdown_message(PREFIX+'ui_feedback','操作反馈 · 添加点位 / 开始巡检',17)
    panels['Markdown!louti_queue']=markdown_message(PREFIX+'ui_queue','已接受的巡检点 · 按编号执行',17)
    panels['Markdown!louti_help']={'renderMode':'static','markdown':INSTRUCTIONS,
                                  'fontSize':14,'foxglovePanelTitle':'选点与定位操作'}
    reserved=set(generated)|set(old_status)|set(action_keys.values())|{left,right}
    # Keep original camera/custom panels as a small auxiliary strip. Detailed
    # JSON diagnostics remain in configById but no longer consume the main view.
    auxiliary=[k for k in original_leaves if k in panels and k not in reserved
               and not k.startswith('Publish!louti_') and not k.startswith('Markdown!louti_')]
    # Native Publish has a title bar plus body padding and a button. A compact
    # row can show only the title even with advancedView=false. Reserve actual
    # height: at a 768px screen minus 96px chrome, floors get ~132px and each
    # action gets ~153px. Keep all actions in one row, never two short rows.
    floor_view=split(row(floor_buttons),right,'column',37)
    map_views=split(left,floor_view,'row',48)
    side_bottom='Markdown!louti_help'
    if auxiliary:
        side_bottom=split(side_bottom,row(auxiliary),'column',80)
    side=split('Markdown!louti_queue',side_bottom,'column',52)
    workspace=split(map_views,side,'row',77)
    controls=row([action_keys[a] for a in ('start','pause','resume','cancel')]+extras)
    body=split(workspace,controls,'column',70)
    header=split('Markdown!louti_state','Markdown!louti_feedback','row',52)
    out['layout']=split(header,body,'column',24)
    out.pop('loutiPatrolLayout',None)
    return out


def main(argv=None):
    parser=argparse.ArgumentParser(description='Adapt original Go2 layout for clear indoor floor navigation')
    parser.add_argument('--input',type=Path,default=ROOT/'visualization/foxglove_patrol.json')
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--map',type=Path,help='Prepared patrol map directory, for actual floor buttons')
    parser.add_argument('--force',action='store_true')
    args=parser.parse_args(argv)
    if args.output.resolve()==args.input.resolve():
        parser.error('Choose a different output; source layouts are read-only')
    if args.output.exists() and not args.force:
        parser.error('Output exists; choose a new file or explicitly use --force')
    floors=None
    if args.map:
        floors=json.loads((args.map/'metadata.json').read_text())['floors']
    out=patch_layout(json.loads(args.input.read_text()),floors)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(out,ensure_ascii=False,indent=2)+'\n')
    print(args.output)


if __name__=='__main__':
    main()
