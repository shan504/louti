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


if __name__=='__main__':unittest.main()
