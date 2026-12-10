"""Patrol command isolation and real gate callback ownership, without a robot."""
import ast
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
from types import SimpleNamespace
import unittest

ROOT = Path(__file__).resolve().parents[1]


class PatrolRuntimeTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        for name in ('scripts', 'bin', 'runtime', 'docker'):
            (self.root/name).mkdir()
        shutil.copy2(ROOT/'scripts/patrol.sh', self.root/'scripts/patrol.sh')
        self.log = self.root/'calls.jsonl'
        (self.root/'bin/docker').write_text('''#!/usr/bin/env python3
import json,os,sys
with open(os.environ['CALL_LOG'],'a') as f: f.write(json.dumps(sys.argv[1:])+'\\n')
if sys.argv[1]=='inspect' and 'Labels' in ' '.join(sys.argv):
 print(os.environ.get('OWNER','shan504/louti'))
''')
        (self.root/'bin/docker').chmod(0o755)
        self.env = dict(os.environ, PATH=str(self.root/'bin')+':'+os.environ['PATH'], CALL_LOG=str(self.log))

    def run_command(self, *args, **env):
        result = subprocess.run(['bash', str(self.root/'scripts/patrol.sh'), *args],
                                env=dict(self.env, **env), text=True, capture_output=True, timeout=5)
        calls = [json.loads(line) for line in self.log.read_text().splitlines()]
        return result, calls

    def test_foreign_patrol_container_not_stopped_or_disarmed(self):
        result, calls = self.run_command('stop', OWNER='farm')
        self.assertNotEqual(result.returncode, 0)
        self.assertTrue(all(call[0] in ('info', 'inspect') for call in calls))

    def test_missing_map_blocks_start_before_any_motion_or_container_start(self):
        result, calls = self.run_command('start', 'absent_map')
        self.assertNotEqual(result.returncode, 0)
        self.assertEqual([call[0] for call in calls], ['info'])

    def test_restart_missing_map_preserves_existing_session(self):
        result, calls = self.run_command('restart', 'absent_map')
        self.assertNotEqual(result.returncode, 0)
        self.assertEqual([call[0] for call in calls], ['info'])

    def test_map_path_cannot_escape_indoor_runtime(self):
        result, calls = self.run_command('prepare', '/tmp', 'my_map')
        self.assertNotEqual(result.returncode, 0)
        self.assertEqual([call[0] for call in calls], ['info'])

    def test_transport_test_explicitly_has_no_network_and_only_readonly_code(self):
        result, calls = self.run_command('self-test')
        self.assertEqual(result.returncode, 0, result.stderr)
        run = next(call for call in calls if call[0] == 'run')
        self.assertEqual(run[run.index('--network')+1], 'none')
        self.assertIn('ROS_LOCALHOST_ONLY=1', run)
        self.assertTrue(all(value.endswith(',readonly') for value in run if value.startswith('type=bind')))
        self.assertNotIn('/api/sport/request', ' '.join(run))

    def test_real_gate_rejects_two_indoor_velocity_or_route_writers(self):
        parsed = ast.parse((ROOT/'src/louti_bringup/louti_bringup/control_gate.py').read_text())
        cls = next(item for item in parsed.body if isinstance(item, ast.ClassDef))
        method = next(item for item in cls.body if isinstance(item, ast.FunctionDef) and item.name == 'check_graph')
        namespace = {}
        exec(compile(ast.Module(body=[method], type_ignores=[]), '<real-gate-graph-check>', 'exec'), namespace)
        counts = {'/cmd_vel': 0, '/louti/cmd_vel': 1, '/louti/route_valid': 1}
        node = SimpleNamespace(count_publishers=lambda name: counts[name],
            get_name=lambda: 'gate', get_namespace=lambda: '/',
            get_node_names_and_namespaces=lambda: [('gate', '/')],
            get_publishers_info_by_topic=lambda _: [SimpleNamespace(node_name='gate', node_namespace='/')],
            count_subscribers=lambda _: 1)
        self.assertEqual(namespace['check_graph'](node), '')
        for topic in ('/louti/cmd_vel', '/louti/route_valid'):
            counts[topic] = 2
            self.assertIn(topic, namespace['check_graph'](node))
            counts[topic] = 1


if __name__ == '__main__':
    unittest.main()
