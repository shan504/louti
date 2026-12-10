#!/usr/bin/env python3
"""Adapt a Go2 Foxglove layout without changing the farm's exported layout.

Default template is the indoor copy derived from shan504/liosam commit
3e983595610eb91096babf836774110aa48463ff, navigation/original_go2/docs/
foxglove_go2_navigation.json. Only the chosen output is written.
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
            'advancedView': True, 'buttonText': label,
            'buttonTooltip': label, 'buttonColor': color}


def row(items):
    if len(items) == 1:
        return items[0]
    return {'first': items[0], 'second': row(items[1:]), 'direction': 'row',
            'splitPercentage': 100 / len(items)}


def replace_leaf(tree, old, replacement):
    if tree == old:
        return copy.deepcopy(replacement)
    if isinstance(tree, dict):
        return {k: replace_leaf(v, old, replacement) if k in ('first','second') else copy.deepcopy(v)
                for k,v in tree.items()}
    return copy.deepcopy(tree)


def layout_leaves(tree):
    if isinstance(tree, str):
        return [tree]
    if isinstance(tree, dict):
        return layout_leaves(tree.get('first')) + layout_leaves(tree.get('second'))
    return []


def prune_leaves(tree, removed):
    if isinstance(tree, str):
        return None if tree in removed else tree
    if not isinstance(tree, dict):
        return tree
    first, second = prune_leaves(tree.get('first'), removed), prune_leaves(tree.get('second'), removed)
    if first is None:
        return second
    if second is None:
        return first
    return {**tree, 'first':first, 'second':second}


def cloud_style(color='z'):
    return {'visible': True, 'pointSize': 1.5, 'colorMode': 'colormap',
            'colorField': color, 'colorMap': 'turbo', 'decayTime': 0}


def patch_layout(source, floors=None):
    out = copy.deepcopy(source)
    panels = out.get('configById')
    if not isinstance(panels, dict) or 'layout' not in out:
        raise ValueError('Expected a Foxglove layout export')
    views = list(dict.fromkeys(k for k in layout_leaves(out['layout']) if k.startswith('3D!')))
    generated = {k for k in panels if k.startswith('Publish!louti_floor_') or k in
                 {'Publish!louti_undo','Publish!louti_clear','Publish!louti_save','Publish!louti_load','RawMessages!louti_floor'}}
    out['layout'] = prune_leaves(out['layout'], generated)
    for key in generated:
        del panels[key]
    if len(views) < 2:
        raise ValueError('The original Go2 layout must contain two 3D panels')
    floors = floors or [{'id':'floor_1','label':'一楼'}, {'id':'floor_2','label':'二楼'}]
    floor_ids = [str(f['id']) for f in floors]
    if not floor_ids or len(set(floor_ids)) != len(floor_ids) or any(not re.fullmatch(r'floor_[1-9][0-9]*', f) for f in floor_ids):
        raise ValueError('Expected distinct floor_N identifiers')
    left, right = views[:2]
    for key in (left,right):
        panels[key].setdefault('cameraState', {})
        panels[key]['followMode'] = 'follow-none'
        panels[key]['transforms'] = {}
        panels[key]['layers'] = {}
        # Explicitly remove legacy navigation topics. The preserved camera panel
        # and unrelated custom panels are untouched.
        panels[key]['topics'] = {}
    panels[left].update(fixedFrame='louti_map_ground', followTf='louti_map_ground',
                        foxglovePanelTitle='整栋楼三维地图 / Go2 / 巡检路线')
    panels[left]['cameraState'].update(perspective=True, phi=55, distance=12)
    panels[left].pop('publish', None)
    panels[left]['topics'] = {
        PREFIX+'map_cloud': cloud_style(),
        '/louti/visualization/dense_cloud': {'visible': False},
        '/louti/visualization/go2_model': {'visible': True},
        PREFIX+'goals': {'visible': True}, PREFIX+'route': {'visible': True,'lineWidth':.04},
    }
    panels[right].update(fixedFrame='louti_selected_floor', followTf='louti_selected_floor',
                         foxglovePanelTitle='实时扫描 / 多点导航（先选楼层）')
    panels[right]['cameraState'].update(perspective=False, phi=0, thetaOffset=0)
    panels[right]['topics'] = {
        PREFIX+'floor_grid': {'visible':True, 'colorMode':'map', 'alpha':.45},
        PREFIX+'floor_cloud': cloud_style(), PREFIX+'floor_goals': {'visible':True},
        PREFIX+'floor_live_cloud': {'visible':True,'pointSize':2.,'colorMode':'flat','flatColor':'#36e5ffff','decayTime':0},
        PREFIX+'floor_robot': {'visible':True},
    }
    panels[right]['publish'] = {
        'type':'pose','poseTopic':PREFIX+'goal','pointTopic':PREFIX+'unused_point',
        'poseEstimateTopic':PREFIX+'initialpose','poseEstimateXDeviation':.3,
        'poseEstimateYDeviation':.3,'poseEstimateThetaDeviation':.26179939,
    }
    action_mapping = {
        '/control/enable': None,
        '/navigation/cancel': ('cancel','取消巡检','#c52430'),
        '/navigation/resume': ('resume','继续巡检','#326bb7'),
    }
    for key, panel in list(panels.items()):
        if not key.startswith('Publish!'):
            continue
        topic = panel.get('topicName')
        if topic == '/control/enable':
            value = json.loads(panel.get('value', '{}')).get('data', False)
            action = ('start','开始巡检（会运动）','#227b3a') if value else ('pause','暂停运动','#c52430')
            panels[key] = publish(PREFIX+'action', *action)
        elif topic in action_mapping:
            panels[key] = publish(PREFIX+'action', *action_mapping[topic])
    for key, panel in panels.items():
        if key.startswith('RawMessages!'):
            topic = panel.get('topicPath')
            replacement = {'/localization/valid':PREFIX+'localization_valid',
                           '/localization/status':PREFIX+'localization_status',
                           '/operator/status':PREFIX+'status'}.get(topic)
            if replacement:
                panel['topicPath'] = replacement
    buttons = []
    for floor in floors:
        key = 'Publish!louti_'+str(floor['id'])
        panels[key] = publish(PREFIX+'floor',str(floor['id']),str(floor.get('label', floor['id'])))
        buttons.append(key)
    extras = []
    for suffix,action,label in [('undo','undo','撤销末点'),('clear','clear','清空目标'),
                                ('save','save:patrol','保存路线'),('load','load:patrol','加载路线')]:
        key = 'Publish!louti_'+suffix
        panels[key] = publish(PREFIX+'action', action, label, '#607d8b')
        extras.append(key)
    panels['RawMessages!louti_floor'] = {
        'topicPath':PREFIX+'display_status','diffEnabled':False,
        'foxglovePanelTitle':'当前楼层 / 点位反馈'}
    out.pop('loutiPatrolLayout', None)
    right_group = {'first': row(buttons), 'second': {
        'first':right,'second':row(extras), 'direction':'column','splitPercentage':88},
        'direction':'column','splitPercentage':12}
    out['layout'] = replace_leaf(out['layout'],right,right_group)
    # Keep the original camera and its bottom status stack. Add current floor
    # status next to the existing mission status, if present; otherwise beside
    # the floor view itself.
    status_keys=[k for k,v in panels.items() if k.startswith('RawMessages!') and v.get('topicPath')==PREFIX+'status']
    if status_keys:
        out['layout']=replace_leaf(out['layout'],status_keys[0],{
            'first':status_keys[0],'second':'RawMessages!louti_floor',
            'direction':'column','splitPercentage':55})
    return out


def main(argv=None):
    parser=argparse.ArgumentParser(description='Copy/adapt original Go2 layout for indoor multi-floor patrol')
    parser.add_argument('--input',type=Path,default=ROOT/'visualization/foxglove_patrol.json')
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--map',type=Path,help='Prepared patrol map directory, for its actual floor buttons')
    parser.add_argument('--force',action='store_true')
    args=parser.parse_args(argv)
    if args.output.resolve()==args.input.resolve():
        parser.error('Choose a different output; source layouts are read-only')
    if args.output.exists() and not args.force:
        parser.error('Output exists; choose a new file or explicitly use --force')
    floors=None
    if args.map:
        metadata=json.loads((args.map/'metadata.json').read_text())
        floors=metadata['floors']
    out=patch_layout(json.loads(args.input.read_text()),floors)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(out,ensure_ascii=False,indent=2)+'\n')
    print(args.output)


if __name__=='__main__':
    main()
