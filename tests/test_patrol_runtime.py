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
        shutil.copy2(ROOT/'scripts/runtime_logs.py', self.root/'scripts/runtime_logs.py')
        self.log = self.root/'calls.jsonl'
        (self.root/'bin/docker').write_text('''#!/usr/bin/env python3
import fcntl,json,os,sys
args=sys.argv[1:]
with open(os.environ['CALL_LOG'],'a') as f: f.write(json.dumps(args)+'\\n')
if os.environ.get('REQUIRE_LOGIN_SESSION') and args[0] in ('logs','exec'):
 if os.getsid(0) != int(os.environ['REQUIRE_LOGIN_SESSION']):
  print('sudo: a terminal is required to read the password',file=sys.stderr); sys.exit(77)
 if os.getpgrp() != os.getpid():
  print('log reader needs a separate cleanup process group',file=sys.stderr); sys.exit(78)
if os.environ.get('FAIL_LOG_READERS') and args[0] in ('logs','exec'):
 print('sudo: a terminal is required to read the password',file=sys.stderr); sys.exit(1)
if args[0]=='inspect' and '-f' in args:
 template=args[args.index('-f')+1]
 if '|' in template: print(os.environ.get('OWNER','shan504/louti')+'|'+os.environ.get('RUNNING','true'))
 elif 'io.louti.project' in template: print(os.environ.get('OWNER','shan504/louti'))
 elif template=='{{.State.Running}}': print(os.environ.get('RUNNING','true'))
 elif 'io.louti.map' in template: print(os.environ.get('MAP_NAME','saved_map'))
 elif 'io.louti.execution' in template: print(os.environ.get('RUNNING_MODE','patrol'))
 elif 'io.louti.collision' in template: print(os.environ.get('RUNNING_COLLISION','checked'))
elif args[0]=='exec' and '/project-code/scripts/patrol_watch.py' in args:
 lock_path=os.environ['WATCH_START_LOCK']
 if os.path.exists(lock_path):
  with open(lock_path,'a') as lock:
   try: fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
   except BlockingIOError:
    print('patrol start lock remained held while following logs',file=sys.stderr)
    sys.exit(73)
 with open(os.environ['WATCH_OBSERVED'],'w') as f: f.write('watcher attached; start lock free')
 print('任务运行状态：等待开始')
elif args[0]=='logs':
 print('ERROR: simulated runtime fault from '+args[-1])
''')
        (self.root/'bin/docker').chmod(0o755)
        self.env = dict(os.environ, PATH=str(self.root/'bin')+':'+os.environ['PATH'], CALL_LOG=str(self.log),
                        WATCH_START_LOCK=str(self.root/'runtime/patrol/start.lock'),
                        WATCH_OBSERVED=str(self.root/'watch-observed'))

    def run_command(self, *args, **env):
        result = subprocess.run(['bash', str(self.root/'scripts/patrol.sh'), *args],
                                env=dict(self.env, **env), text=True, capture_output=True, timeout=5)
        calls = [json.loads(line) for line in self.log.read_text().splitlines()] if self.log.exists() else []
        return result, calls

    def existing_map(self, name='saved_map'):
        directory = self.root/'runtime/patrol/maps'/name
        directory.mkdir(parents=True)
        (directory/'metadata.json').write_text('{"map_id":"existing-map"}\n')
        (directory/'map.npz').write_bytes(b'existing map; never replace during attach')
        queue = self.root/'runtime/patrol/queues/existing-map_last_session.json'
        queue.parent.mkdir()
        queue.write_text('{"goals":[{"floor_id":"floor_2","position":[1,2,3.4]}]}\n')
        localization = self.root/'runtime/patrol/localization-session.json'
        localization.write_text('{"session":"existing-live-session","valid":true}\n')
        return {path: (path.read_bytes(), path.stat().st_mtime_ns)
                for path in (directory/'metadata.json', directory/'map.npz', queue, localization)}

    def assert_preserved(self, files):
        for path, original in files.items():
            self.assertEqual((path.read_bytes(), path.stat().st_mtime_ns), original, str(path))

    def assert_readonly_calls(self, calls):
        for call in calls:
            self.assertIn(call[0], ('info', 'image', 'inspect', 'exec', 'logs'), call)
            if call[0] == 'image':
                self.assertEqual(call[1], 'inspect', call)
            if call[0] == 'exec':
                self.assertIn('/project-code/scripts/patrol_watch.py', call)
            self.assertNotIn('disarm', call)

    def test_running_same_map_start_attaches_without_resetting_session_or_queue(self):
        files = self.existing_map()
        result, calls = self.run_command('start', 'saved_map')
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn('保留当前定位和全部点位', result.stdout)
        self.assert_preserved(files)
        self.assert_readonly_calls(calls)
        watchers = [call for call in calls if call[0] == 'exec']
        self.assertEqual(len(watchers), 1)
        self.assertNotIn('--once', watchers[0])
        # The mock checks the actual advisory lock from a distinct process;
        # following output must not keep future starts permanently blocked.
        self.assertTrue((self.root/'runtime/patrol/start.lock').exists())
        self.assertEqual((self.root/'watch-observed').read_text(), 'watcher attached; start lock free')

    def test_running_same_map_detach_returns_without_attaching_or_resetting(self):
        files = self.existing_map()
        result, calls = self.run_command('start', 'saved_map', '--detach')
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assert_preserved(files)
        self.assert_readonly_calls(calls)
        self.assertFalse(any(call[0] in ('exec', 'logs') for call in calls))
        self.assertFalse((self.root/'watch-observed').exists())

    def test_collision_mode_mismatch_cannot_silently_attach(self):
        files = self.existing_map()
        result, calls = self.run_command('start', 'saved_map', LOUTI_EXECUTION_MODE='replay',
            LOUTI_REPLAY_COLLISION_MODE='supervised', RUNNING_MODE='replay')
        self.assertNotEqual(result.returncode,0)
        self.assertIn('Collision mode differs',result.stderr)
        self.assert_readonly_calls(calls)
        self.assert_preserved(files)

    def test_supervised_mode_cannot_be_applied_to_normal_patrol(self):
        self.existing_map()
        result, calls = self.run_command('start','saved_map',LOUTI_REPLAY_COLLISION_MODE='supervised')
        self.assertNotEqual(result.returncode,0)
        self.assertIn('replay-only',result.stderr)
        self.assertEqual(calls, [])

    def test_running_other_map_is_preserved_and_never_attached_or_replaced(self):
        files = self.existing_map()
        result, calls = self.run_command('start', 'saved_map', MAP_NAME='different_map')
        self.assertNotEqual(result.returncode, 0)
        self.assertIn('Another patrol map is running', result.stderr)
        self.assert_preserved(files)
        self.assert_readonly_calls(calls)
        self.assertFalse(any(call[0] in ('exec', 'logs') for call in calls))

    def test_logs_and_status_only_attach_readonly_watcher_with_expected_lifetime(self):
        files = self.existing_map()
        for action in ('logs', 'status'):
            with self.subTest(action=action):
                self.log.unlink(missing_ok=True)
                result, calls = self.run_command(action)
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assert_preserved(files)
                self.assert_readonly_calls(calls)
                watchers = [call for call in calls if call[0] == 'exec']
                self.assertEqual(len(watchers), 1)
                self.assertEqual('--once' in watchers[0], action == 'status')
                self.assertIn('TZ=Asia/Shanghai', watchers[0])
                self.assertFalse((self.root/'runtime/patrol/start.lock').exists())

    def test_stopped_container_status_reads_logs_without_starting_anything(self):
        files = self.existing_map()
        result, calls = self.run_command('status', RUNNING='false')
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assert_preserved(files)
        self.assert_readonly_calls(calls)
        self.assertFalse(any(call[0] == 'exec' for call in calls))
        self.assertIn(['logs', '--tail', '60', 'louti-patrol'], calls)

    def test_logs_show_both_raw_failures_and_live_operator_status(self):
        result, calls = self.run_command('logs')
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn('[louti-indoor] ERROR: simulated runtime fault', result.stdout)
        self.assertIn('[louti-patrol] ERROR: simulated runtime fault', result.stdout)
        self.assertIn('[运行状态] 任务运行状态：等待开始', result.stdout)
        self.assertIn('Ctrl+C 只退出日志', result.stdout)
        for name in ('louti-indoor', 'louti-patrol'):
            self.assertIn(['logs', '--tail', '25', '--follow', name], calls)
        self.assert_readonly_calls(calls)

    def test_log_readers_share_login_session_but_own_cleanup_process_groups(self):
        result, calls = self.run_command('logs', REQUIRE_LOGIN_SESSION=str(os.getsid(0)))
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn('[运行状态] 任务运行状态：等待开始', result.stdout)
        self.assertNotIn('sudo: a terminal', result.stdout)
        self.assert_readonly_calls(calls)

    def test_failed_log_readers_return_failure_instead_of_success(self):
        result, calls = self.run_command('logs', FAIL_LOG_READERS='1')
        self.assertNotEqual(result.returncode, 0)
        self.assertIn('日志连接失败', result.stderr)
        self.assertIn('sudo: a terminal', result.stdout)
        self.assert_readonly_calls(calls)

    def test_console_has_no_ros_publishers_clients_or_mutating_subprocess(self):
        tree = ast.parse((ROOT/'scripts/patrol_watch.py').read_text())
        calls = [item.func for item in ast.walk(tree) if isinstance(item, ast.Call)]
        method_names = {call.attr for call in calls if isinstance(call, ast.Attribute)}
        self.assertIn('create_subscription', method_names)
        self.assertTrue({'create_publisher', 'create_client', 'create_service', 'call_async',
                         'Popen', 'run', 'system'}.isdisjoint(method_names))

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
        import importlib.util
        spec = importlib.util.spec_from_file_location('sport_ownership',
            ROOT/'src/louti_bringup/louti_bringup/sport_ownership.py')
        ownership = importlib.util.module_from_spec(spec); spec.loader.exec_module(ownership)
        parsed = ast.parse((ROOT/'src/louti_bringup/louti_bringup/control_gate.py').read_text())
        cls = next(item for item in parsed.body if isinstance(item, ast.ClassDef))
        method = next(item for item in cls.body if isinstance(item, ast.FunctionDef) and item.name == 'check_graph')
        namespace = {'time': SimpleNamespace(monotonic=lambda: 12.2)}
        exec(compile(ast.Module(body=[method], type_ignores=[]), '<real-gate-graph-check>', 'exec'), namespace)
        counts = {'/cmd_vel': 0, '/louti/cmd_vel': 1, '/louti/route_valid': 1}
        writer = SimpleNamespace(node_name='gate', node_namespace='/',endpoint_gid=bytes([1])+bytes(23))
        watcher = ownership.SportOwnership(10.)
        watcher.update_graph([writer],('gate','/'),10.)
        node = SimpleNamespace(count_publishers=lambda name: counts[name],
            get_name=lambda: 'gate', get_namespace=lambda: '/',
            get_node_names_and_namespaces=lambda: [('gate', '/')],
            get_publishers_info_by_topic=lambda _: [writer], sport_ownership=watcher,
            get_subscriptions_info_by_topic=lambda _: [SimpleNamespace(node_name='robot',node_namespace='/')])
        self.assertEqual(namespace['check_graph'](node), '')
        for topic in ('/louti/cmd_vel', '/louti/route_valid'):
            counts[topic] = 2
            self.assertIn(topic, namespace['check_graph'](node))
            counts[topic] = 1


if __name__ == '__main__':
    unittest.main()
