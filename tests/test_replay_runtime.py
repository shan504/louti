"""Exercise the real replay launcher with Docker and patrol process doubles."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'src/louti_bringup'))
from louti_bringup.patrol_map import write_map


class ReplayRuntimeTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        for name in ('scripts', 'bin', 'runtime', 'docker'):
            (self.root/name).mkdir()
        shutil.copy2(ROOT/'scripts/replay.sh', self.root/'scripts/replay.sh')
        self.log = self.root/'calls.jsonl'
        (self.root/'bin/docker').write_text('''#!/usr/bin/env python3
import json,os,sys
args=sys.argv[1:]
with open(os.environ['CALL_LOG'],'a') as stream:
 stream.write(json.dumps({'tool':'docker','args':args})+'\\n')
containers=json.loads(os.environ.get('CONTAINERS','{}'))
if args[0]=='inspect':
 name=args[-1]
 if name not in containers: sys.exit(1)
 if '-f' in args:
  template=args[args.index('-f')+1]
  row=containers[name]
  if template=='{{.State.Running}}': print(str(row.get('running',True)).lower())
  else:
   for field in ('project','execution','map','backend','profile','collision','route'):
    if 'io.louti.'+field in template:
     print(row.get(field,'')); break
elif args[0]=='run':
 if os.environ.get('INVALID_MAP')=='1':
  print('invalid saved trajectory',file=sys.stderr); sys.exit(7)
elif args[0]=='image' and os.environ.get('MISSING_IMAGE')=='1': sys.exit(1)
''')
        (self.root/'bin/docker').chmod(0o755)
        (self.root/'scripts/patrol.sh').write_text('''#!/usr/bin/env bash
set -euo pipefail
python3 - "$@" <<'PY'
import json,os,sys
with open(os.environ['CALL_LOG'],'a') as stream:
 stream.write(json.dumps({'tool':'patrol','args':sys.argv[1:],
  'execution':os.environ.get('LOUTI_EXECUTION_MODE'),
  'collision':os.environ.get('LOUTI_REPLAY_COLLISION_MODE'),
  'route':os.environ.get('LOUTI_REPLAY_ROUTE'),
  'profile':os.environ.get('LOUTI_RUNTIME_PROFILE')})+'\\n')
if sys.argv[1:] == ['shutdown'] and os.environ.get('SHUTDOWN_FAIL') == '1':
 sys.exit(17)
PY
''')
        self.env = dict(os.environ, PATH=str(self.root/'bin')+':'+os.environ['PATH'],
                        CALL_LOG=str(self.log))
        self.env.pop('LOUTI_EXECUTION_MODE', None)
        self.env.pop('LOUTI_RUNTIME_PROFILE', None)

    def create_map(self):
        directory = self.root/'runtime/patrol/maps/saved_map'
        directory.mkdir(parents=True, exist_ok=True)
        (directory/'metadata.json').write_text('{"map_id":"unchanged-map"}\n')
        (directory/'map.npz').write_bytes(b'saved survey, immutable')
        return {path: (path.read_bytes(), path.stat().st_mtime_ns)
                for path in directory.iterdir()}

    def command(self, *args, containers=None, **environment):
        self.log.unlink(missing_ok=True)
        env = dict(self.env, CONTAINERS=json.dumps(containers or {}), **environment)
        result = subprocess.run(['bash', str(self.root/'scripts/replay.sh'), *args],
                                env=env, text=True, capture_output=True, timeout=5)
        calls = [json.loads(line) for line in self.log.read_text().splitlines()] if self.log.exists() else []
        return result, calls

    def assert_preserved(self, originals):
        for path, content in originals.items():
            self.assertEqual((path.read_bytes(), path.stat().st_mtime_ns), content)

    def assert_no_motion(self, calls):
        for call in calls:
            if call['tool'] == 'docker':
                self.assertNotIn('exec', call['args'])
                self.assertNotIn('ros2', call['args'])
                self.assertNotIn('build', call['args'])
                self.assertNotIn('rm', call['args'])
                self.assertNotIn('stop', call['args'])
            self.assertNotIn('arm', call['args'])

    @staticmethod
    def owned(**values):
        return dict(project='shan504/louti', **values)

    def test_missing_invalid_name_or_invalid_archive_never_stops_running_session(self):
        existing = {'louti-indoor': self.owned(backend='elevator', profile='mapping')}
        for action, name in [('start', 'absent'), ('restart', '../farm'), ('start', 'bad/name')]:
            with self.subTest(action=action, name=name):
                result, calls = self.command(action, name, containers=existing)
                self.assertNotEqual(result.returncode, 0)
                self.assertFalse(any(row['tool'] == 'patrol' for row in calls))
                self.assertFalse(any(row['args'][0] == 'run' for row in calls))
        originals = self.create_map()
        result, calls = self.command('start', 'saved_map', containers=existing, INVALID_MAP='1')
        self.assertNotEqual(result.returncode, 0)
        self.assertFalse(any(row['tool'] == 'patrol' for row in calls))
        self.assert_preserved(originals)
        self.assert_no_motion(calls)

    def test_foreign_patrol_or_mapping_container_is_never_stopped(self):
        self.create_map()
        for name in ('louti-patrol', 'louti-indoor'):
            with self.subTest(container=name):
                containers = {name: {'project': 'farm', 'backend': 'elevator'}}
                result, calls = self.command('start', 'saved_map', containers=containers)
                self.assertNotEqual(result.returncode, 0)
                self.assertIn('does not belong', result.stderr)
                self.assertFalse(any(row['tool'] == 'patrol' for row in calls))
                self.assert_no_motion(calls)

    def test_patrol_and_mapping_switch_via_shutdown_then_disarmed_replay_start(self):
        originals = self.create_map()
        scenarios = [
            {'louti-patrol': self.owned(execution='patrol', map='saved_map')},
            {'louti-indoor': self.owned(backend='elevator', profile='mapping')},
        ]
        for containers in scenarios:
            with self.subTest(containers=containers):
                result, calls = self.command('start', 'saved_map', '--detach', containers=containers)
                self.assertEqual(result.returncode, 0, result.stderr)
                actions = [row for row in calls if row['tool'] == 'patrol']
                self.assertEqual([row['args'] for row in actions],
                                 [['shutdown'], ['start', 'saved_map', '--detach']])
                self.assertEqual(actions[-1]['execution'], 'replay')
                self.assertEqual(actions[-1]['profile'], 'replay')
                inspect_index = next(i for i, row in enumerate(calls) if row['args'][0] == 'run')
                shutdown_index = next(i for i, row in enumerate(calls) if row['tool'] == 'patrol')
                self.assertLess(inspect_index, shutdown_index)
                self.assert_no_motion(calls)
                self.assert_preserved(originals)

    def test_same_replay_reattaches_without_shutdown_and_restart_is_explicit(self):
        self.create_map()
        containers = {
            'louti-patrol': self.owned(execution='replay', map='saved_map', running=True),
            'louti-indoor': self.owned(backend='elevator', profile='replay', running=True),
        }
        result, calls = self.command('start', 'saved_map', containers=containers)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual([row['args'] for row in calls if row['tool'] == 'patrol'],
                         [['start', 'saved_map']])
        self.assert_no_motion(calls)
        result, calls = self.command('restart', 'saved_map', containers=containers)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual([row['args'] for row in calls if row['tool'] == 'patrol'],
                         [['shutdown'], ['start', 'saved_map']])
        self.assert_no_motion(calls)

    def test_supervised_mode_is_explicit_and_switches_a_checked_session(self):
        originals = self.create_map()
        containers = {'louti-patrol':self.owned(execution='replay', map='saved_map', collision='checked'),
                      'louti-indoor':self.owned(backend='elevator', profile='replay')}
        result, calls = self.command('start', 'saved_map', '--supervised-no-collision', '--detach', containers=containers)
        self.assertEqual(result.returncode, 0, result.stderr)
        actions = [row for row in calls if row['tool'] == 'patrol']
        self.assertEqual([row['args'] for row in actions], [['shutdown'], ['start','saved_map','--detach']])
        self.assertEqual(actions[-1]['collision'], 'supervised')
        self.assert_no_motion(calls)
        self.assert_preserved(originals)
        containers['louti-patrol']['collision'] = 'supervised'
        result, calls = self.command('start', 'saved_map', '--supervised-no-collision', containers=containers)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual([row['args'] for row in calls if row['tool']=='patrol'], [['start','saved_map']])
        # Omitting the explicit flag restores the checked mode, even with an
        # ambient environment variable left over from a previous shell.
        result, calls = self.command('start', 'saved_map', containers=containers,
                                     LOUTI_REPLAY_COLLISION_MODE='supervised')
        self.assertEqual(result.returncode, 0, result.stderr)
        actions = [row for row in calls if row['tool']=='patrol']
        self.assertEqual(actions[-1]['collision'], 'checked')
        self.assertEqual(actions[0]['args'], ['shutdown'])
        self.assert_no_motion(calls)

    def test_invalid_supervised_options_do_not_stop_current_session(self):
        self.create_map()
        for flags in [('--supervised',), ('--detach','--detach'),
                      ('--supervised-no-collision','--supervised-no-collision')]:
            result, calls = self.command('restart','saved_map',*flags)
            self.assertNotEqual(result.returncode,0)
            self.assertFalse(any(row['tool']=='patrol' for row in calls))

    def test_run_only_publishes_start_to_owned_running_replay(self):
        valid = {'louti-patrol': self.owned(execution='replay', map='saved_map', running=True)}
        result, calls = self.command('run', containers=valid)
        self.assertEqual(result.returncode, 0, result.stderr)
        commands = [row['args'] for row in calls if row['tool'] == 'docker' and row['args'][0] == 'exec']
        self.assertEqual(len(commands), 1)
        self.assertEqual(commands[0][-1], '{data: start}')
        self.assertIn('/louti/patrol/action', commands[0])
        self.assertEqual([row['args'] for row in calls if row['tool'] == 'patrol'], [['logs']])

    def test_shutdown_failure_is_visible_and_cannot_continue_to_start(self):
        self.create_map()
        existing = {'louti-indoor': self.owned(backend='elevator', profile='mapping')}
        result, calls = self.command('start', 'saved_map', containers=existing, SHUTDOWN_FAIL='1')
        self.assertEqual(result.returncode, 17)
        self.assertIn('[2/3] 正在停止旧室内进程', result.stdout)
        self.assertIn('退出码 17', result.stderr)
        self.assertNotIn('[3/3]', result.stdout)
        self.assertEqual([row['args'] for row in calls if row['tool'] == 'patrol'], [['shutdown']])
        invalid_rows = [self.owned(execution='patrol', running=True),
                        self.owned(execution='replay', running=False),
                        {'project': 'farm', 'execution': 'replay', 'running': True}]
        for container in invalid_rows:
            with self.subTest(container=container):
                result, calls = self.command('run', containers={'louti-patrol': container})
                self.assertNotEqual(result.returncode, 0)
                self.assertFalse(any(row['tool'] == 'patrol' for row in calls))
                self.assert_no_motion(calls)

    def test_offline_inspection_has_no_network_and_only_readonly_mounts(self):
        self.create_map()
        result, calls = self.command('start', 'saved_map', '--detach')
        self.assertEqual(result.returncode, 0, result.stderr)
        runs = [row['args'] for row in calls if row['tool'] == 'docker' and row['args'][0] == 'run']
        self.assertEqual(len(runs), 1)
        run = runs[0]
        self.assertEqual(run[run.index('--network')+1], 'none')
        mounts = [value for value in run if value.startswith('type=bind')]
        self.assertEqual(len(mounts), 2)
        self.assertTrue(all(value.endswith(',readonly') for value in mounts))
        self.assertIn('--cap-drop=ALL', run)
        self.assertIn('--security-opt=no-new-privileges', run)
        self.assertIn('PYTHONDONTWRITEBYTECODE=1', run)
        self.assertIn('/project-code/scripts/inspect_replay.py', run)
        self.assert_no_motion(calls)

    def test_named_route_is_validated_and_passed_to_new_mission(self):
        self.create_map()
        folder = self.root/'runtime/patrol/taught'
        folder.mkdir(parents=True)
        (folder/'new_stairs.json').write_text('{}')
        containers = {'louti-patrol': self.owned(execution='replay', map='saved_map', route='old_stairs')}
        result, calls = self.command('start', 'saved_map', '--route', 'new_stairs', '--detach', containers=containers)
        self.assertEqual(result.returncode, 0, result.stderr)
        validation = next(row['args'] for row in calls if row['args'][0] == 'run')
        self.assertEqual(validation[-2:], ['--route', '/project-code/runtime/patrol/taught/new_stairs.json'])
        actions = [row for row in calls if row['tool'] == 'patrol']
        self.assertEqual([row['args'] for row in actions], [['shutdown'], ['start','saved_map','--detach']])
        self.assertTrue(all(row['route'] == 'new_stairs' for row in actions))

    def test_missing_named_route_or_active_teaching_never_stops_current_session(self):
        self.create_map()
        for args, containers in [(('--route','missing'), {}), (('--route','../bad'), {}),
                ((), {'louti-teach': self.owned()})]:
            result, calls = self.command('restart', 'saved_map', *args, containers=containers)
            self.assertNotEqual(result.returncode, 0)
            self.assertFalse(any(row['tool'] == 'patrol' for row in calls))

    def test_teaching_launches_only_localizer_and_recorder_after_stopping_mission(self):
        originals = self.create_map()
        shutil.copy2(ROOT/'scripts/teach.sh', self.root/'scripts/teach.sh')
        (self.root/'scripts/elevator.sh').write_text('''#!/usr/bin/env bash
python3 - "$@" <<'PY'
import json,os,sys
with open(os.environ['CALL_LOG'],'a') as stream:
 stream.write(json.dumps({'tool':'elevator','args':sys.argv[1:],
 'profile':os.environ.get('LOUTI_RUNTIME_PROFILE')})+'\\n')
PY
''')
        result = subprocess.run(['bash', str(self.root/'scripts/teach.sh'), 'saved_map', 'new_stairs',
                                 '--resilient', '--optimize-stairs'],
            env=self.env, text=True, capture_output=True, timeout=5)
        self.assertEqual(result.returncode, 0, result.stderr)
        calls = [json.loads(line) for line in self.log.read_text().splitlines()]
        self.assertEqual([r['args'] for r in calls if r['tool']=='patrol'], [['shutdown']])
        self.assertEqual([r['profile'] for r in calls if r['tool']=='elevator'], ['replay'])
        runs = [r['args'] for r in calls if r['tool']=='docker' and r['args'][0]=='run']
        self.assertEqual(len(runs), 2)
        self.assertIn('none', runs[0])
        self.assertIn('/project-code/scripts/teach_route.py', runs[1])
        self.assertIn('/runtime/patrol/taught/new_stairs.json', runs[1])
        self.assertIn('/runtime/navigation.lock', runs[1])
        self.assertIn('--resilient', runs[1])
        self.assertIn('--optimize-stairs', runs[1])
        for call in calls:
            self.assertNotIn('build', call['args'])
            self.assertNotIn('arm', call['args'])
            self.assertNotIn('ros2', call['args'])
        self.assert_preserved(originals)

    def test_teaching_existing_name_is_rejected_before_stopping_anything(self):
        self.create_map()
        shutil.copy2(ROOT/'scripts/teach.sh', self.root/'scripts/teach.sh')
        folder = self.root/'runtime/patrol/taught'
        folder.mkdir(parents=True)
        (folder/'old.json').write_text('saved route')
        result = subprocess.run(['bash', str(self.root/'scripts/teach.sh'), 'saved_map', 'old'],
            env=self.env, text=True, capture_output=True, timeout=5)
        self.assertNotEqual(result.returncode, 0)
        self.assertFalse(self.log.exists())
        self.assertEqual((folder/'old.json').read_text(), 'saved route')

    def create_valid_archive(self):
        directory = self.root/'map'
        points = np.column_stack((np.linspace(0, 2, 41), np.zeros(41), np.linspace(.3, 1.3, 41)))
        cloud = np.column_stack((points[:, :2], np.zeros(len(points)), np.ones(len(points))))
        nodes = points[::4]
        edges = np.column_stack((np.arange(len(nodes)-1), np.arange(1, len(nodes)))).astype(np.int32)
        floors = [{'id': 'floor_1', 'label': '一楼', 'z': 0., 'body_z': .3, 'body_height': .3}]
        write_map(directory, cloud, points, np.tile([0., 0., 0., 1.], (len(points), 1)),
                  floors, nodes, edges, np.full(len(nodes), -1, dtype=np.int16), {'name': 'map'})
        return directory

    def inspect_archive(self, directory):
        return subprocess.run([sys.executable, str(ROOT/'scripts/inspect_replay.py'), str(directory)],
            env=dict(self.env, PYTHONPATH=str(ROOT/'src/louti_bringup'), PYTHONDONTWRITEBYTECODE='1'),
            text=True, capture_output=True, timeout=5)

    def test_real_offline_inspector_reads_valid_saved_trajectory_without_writes(self):
        directory = self.create_valid_archive()
        originals = {path: (path.read_bytes(), path.stat().st_mtime_ns) for path in directory.iterdir()}
        result = self.inspect_archive(directory)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn('中间不设停留点', result.stdout)
        self.assert_preserved(originals)
        self.assertEqual(set(directory.iterdir()), set(originals))

    def test_real_inspector_rejects_bad_identity_with_otherwise_valid_survey(self):
        directory = self.create_valid_archive()
        metadata = json.loads((directory/'metadata.json').read_text())
        metadata['map_id'] = 'tampered-map-identity'
        (directory/'metadata.json').write_text(json.dumps(metadata))
        originals = {path: (path.read_bytes(), path.stat().st_mtime_ns) for path in directory.iterdir()}
        result = self.inspect_archive(directory)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn('integrity mismatch', result.stderr)
        self.assert_preserved(originals)
        self.assertEqual(set(directory.iterdir()), set(originals))


if __name__ == '__main__':
    unittest.main()
