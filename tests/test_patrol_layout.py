import copy
import importlib.util
import json
from pathlib import Path
import unittest

ROOT=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location('patch_layout',ROOT/'scripts/patch_go2_layout.py')
module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)


class PatrolLayoutTests(unittest.TestCase):
    def setUp(self):
        self.source=json.loads((ROOT/'visualization/foxglove_patrol.json').read_text())

    def test_two_views_and_pose_tool_with_explicit_floor_frame(self):
        panels=self.source['configById']
        self.assertEqual(panels['3D!g2initial']['fixedFrame'],'louti_map_ground')
        self.assertEqual(panels['3D!g2goal']['fixedFrame'],'louti_selected_floor')
        self.assertEqual(panels['3D!g2goal']['publish']['poseTopic'],'/louti/patrol/goal')
        self.assertEqual(panels['3D!g2goal']['publish']['poseEstimateTopic'],'/louti/patrol/initialpose')
        self.assertEqual(panels['3D!g2goal']['followMode'],'follow-none')
        self.assertTrue(panels['3D!g2goal']['topics']['/louti/patrol/floor_grid']['visible'])

    def test_repatch_is_idempotent_and_preserves_camera_and_user_panel(self):
        self.source['configById']['RawMessages!custom']={'topicPath':'/my_sensor'}
        self.source['layout']={'first':self.source['layout'],'second':'RawMessages!custom','direction':'row'}
        original=copy.deepcopy(self.source)
        once=module.patch_layout(self.source)
        twice=module.patch_layout(once)
        self.assertEqual(once,twice)
        self.assertEqual(self.source,original)
        self.assertEqual(once['configById']['Image!g2camera'],original['configById']['Image!g2camera'])
        self.assertIn('RawMessages!custom',module.layout_leaves(once['layout']))

    def test_actual_map_floor_buttons_and_bounded_indoor_action_topics(self):
        floors=[{'id':'floor_1','label':'地下层'},{'id':'floor_2','label':'大厅'},
                {'id':'floor_3','label':'上层'}]
        result=module.patch_layout(self.source,floors)
        panels=result['configById']
        for floor in floors:
            panel=panels['Publish!louti_'+floor['id']]
            self.assertEqual(json.loads(panel['value']),{'data':floor['id']})
            self.assertEqual(panel['buttonText'],floor['label'])
        for key,panel in panels.items():
            if key.startswith('Publish!'):
                self.assertIn(panel['topicName'],('/louti/patrol/action','/louti/patrol/floor'))
        self.assertEqual(json.loads(panels['Publish!g2enable']['value']),{'data':'start'})
        self.assertEqual(json.loads(panels['Publish!g2stop']['value']),{'data':'pause'})
        leaves=module.layout_leaves(result['layout'])
        self.assertEqual(len(leaves),len(set(leaves)))
        self.assertTrue(set(leaves)<=set(panels))

    def test_single_floor_map_does_not_offer_nonexistent_second_floor(self):
        result=module.patch_layout(self.source,[{'id':'floor_1','label':'首层'}])
        self.assertNotIn('Publish!louti_floor_2',result['configById'])
        self.assertNotIn('Publish!louti_floor_2',module.layout_leaves(result['layout']))

    def test_operator_summaries_show_string_data_without_collapsed_json(self):
        panels=self.source['configById']
        leaves=module.layout_leaves(self.source['layout'])
        for suffix,topic in [('state','ui_state'),('feedback','ui_feedback'),('queue','ui_queue')]:
            key='Markdown!louti_'+suffix
            self.assertIn(key,leaves)
            self.assertEqual(panels[key]['renderMode'],'message')
            self.assertEqual(panels[key]['messagePath'],'/louti/patrol/'+topic+'.data')
            self.assertGreaterEqual(panels[key]['fontSize'],16)
        self.assertFalse(any(key.startswith('RawMessages!') for key in leaves))
        for key in leaves:
            if key.startswith('Publish!'):
                # Native Publish's editing view would expose a JSON editor and
                # squeeze the operator's actual button out of short panels.
                self.assertIs(panels[key]['advancedView'],False)

    def test_publish_controls_have_usable_height_after_browser_chrome_and_splitters(self):
        # Area percentages missed a real failure: short Publish panels showed
        # only titles, so clicking "二楼" did not activate the hidden button.
        # Budget 96px for browser/app chrome and 4px for every split divider.
        def dimensions(tree,width,height,out):
            if isinstance(tree,str):
                out[tree]=(width,height)
                return
            fraction=tree.get('splitPercentage',50)/100
            if tree['direction']=='column':
                dimensions(tree['first'],width,(height-4)*fraction,out)
                dimensions(tree['second'],width,(height-4)*(1-fraction),out)
            else:
                dimensions(tree['first'],(width-4)*fraction,height,out)
                dimensions(tree['second'],(width-4)*(1-fraction),height,out)
        for screen_height,min_height in [(768,120),(900,150)]:
            sizes={}
            # A 1024px-wide screen with the settings sidebar open still has
            # room for eight four-character action buttons in one tall row.
            dimensions(self.source['layout'],760,screen_height-96,sizes)
            for key,(width,height) in sizes.items():
                if key.startswith('Publish!'):
                    self.assertGreaterEqual(height,min_height,(screen_height,key,height))
                    self.assertGreaterEqual(height-36-32,36,(key,'header/padding/button budget'))
                    self.assertGreaterEqual(width,88,(key,width))
            for key in ('Markdown!louti_state','Markdown!louti_feedback'):
                self.assertGreaterEqual(sizes[key][1],155)
            for key in ('3D!g2initial','3D!g2goal'):
                self.assertGreaterEqual(sizes[key][1],210)
                self.assertGreaterEqual(sizes[key][0],250)
            self.assertLess(sizes['Image!g2camera'][1],sizes['3D!g2goal'][1]/3)
        self.assertTrue(self.source['configById']['3D!g2initial']['topics']['/louti/patrol/goals']['visible'])
        self.assertTrue(self.source['configById']['3D!g2goal']['topics']['/louti/patrol/floor_goals']['visible'])

    def test_action_buttons_are_short_and_motion_warning_remains(self):
        panels=self.source['configById']
        self.assertEqual(panels['Publish!g2enable']['buttonText'],'开始巡检')
        self.assertIn('会运动',panels['Publish!g2enable']['buttonTooltip'])
        for key in module.layout_leaves(self.source['layout']):
            if key.startswith('Publish!'):
                self.assertLessEqual(len(panels[key]['buttonText']),4)
        self.assertEqual(panels['Publish!louti_floor_2']['foxglovePanelTitle'],'切换楼层')

    def test_contiguous_free_floor_surface_keeps_unknown_transparent_and_cells_optional(self):
        panels=self.source['configById']
        right=panels['3D!g2goal']['topics']
        self.assertFalse(right['/louti/patrol/floor_walkable']['visible'])
        surface=right['/louti/patrol/floor_grid']
        self.assertTrue(surface['visible'])
        self.assertEqual(surface['colorMode'],'custom')
        self.assertEqual(surface['minColor'],'#9fb9caa6')
        self.assertEqual(surface['unknownColor'],'#00000000')
        self.assertNotEqual(surface['minColor'],surface['maxColor'])
        context=right['/louti/patrol/floor_cloud']
        self.assertTrue(context['visible'])
        self.assertEqual(context['colorMode'],'flat')
        self.assertEqual(context['flatColor'],'#8f9aa066')
        self.assertLess(context['pointSize'],1)
        self.assertEqual(panels['3D!g2initial']['topics']['/louti/patrol/map_cloud']['colorMode'],'colormap')
        self.assertIn('浅色可通行地面',panels['Markdown!louti_help']['markdown'])
        self.assertIn('未确认地面不作通行显示',panels['Markdown!louti_help']['markdown'])
        self.assertNotIn('绿色可选区域',panels['Markdown!louti_help']['markdown'])

    def test_instructions_distinguish_selecting_publishing_and_acceptance(self):
        help_panel=self.source['configById']['Markdown!louti_help']
        self.assertEqual(help_panel['renderMode'],'static')
        text=help_panel['markdown']
        self.assertIn('http://192.168.1.230:8767',text)
        self.assertIn('2D 位姿估计',text)
        self.assertIn('2D 位姿',text)
        self.assertIn('普通选择工具不会添加目标',text)
        self.assertIn('地图出现编号且队列增加',text)
        self.assertIn('操作反馈',text)

    def test_normal_start_uses_saved_start_and_manual_pose_is_optional(self):
        text=self.source['configById']['Markdown!louti_help']['markdown']
        normal,optional=text.split('**可选校正**',1)
        self.assertIn('无需手点初始位姿',normal)
        self.assertIn('本次地图的建图起点',normal)
        self.assertIn('朝向与建图开始时一致',normal)
        self.assertIn('保持静止',normal)
        self.assertLess(normal.index('放回起点'),normal.index('校准点位时钟'))
        self.assertLess(normal.index('校准点位时钟'),normal.index('等待自动定位'))
        self.assertLess(normal.index('等待自动定位'),normal.index('选楼层、加目标'))
        self.assertNotIn('2D 位姿估计',normal)
        self.assertIn('位置改变时可手动校正',optional)
        self.assertIn('2D 位姿估计',optional)


if __name__=='__main__':unittest.main()
