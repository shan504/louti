"""Exercise failed-build recovery without Docker, network, or robot access."""
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[1]
CHECKPOINT = '9ae05f1185d2'
FULL_ID = CHECKPOINT + '0' * 52
FAKE_DOCKER = r'''#!/usr/bin/env python3
import json, os, sys
args = sys.argv[1:]
with open(os.environ['FAKE_LOG'], 'a') as output:
    output.write(json.dumps(args) + '\n')
if args[0] == 'info':
    sys.exit(0)
if args[0] == 'inspect':
    case = os.environ.get('FAKE_CASE', 'valid')
    if case == 'absent':
        sys.exit(1)
    metadata = {
        'Id': '9ae05f1185d2' + '0' * 52,
        'State': {'Status': 'exited', 'Running': False, 'ExitCode': 2},
        'Config': {
            'WorkingDir': '/opt/louti_elevator',
            'Cmd': ['/bin/bash', '-o', 'pipefail', '-c',
                    'source /opt/louti/install/setup.bash && colcon build --packages-select lio'],
        },
        'Mounts': [],
    }
    if case == 'foreign_directory':
        metadata['Config']['WorkingDir'] = '/opt/farm'
    elif case == 'foreign_command':
        metadata['Config']['Cmd'] = ['bash', '-c', 'ros2 launch farm navigation.launch.py']
    elif case == 'running':
        metadata['State'].update(Status='running', Running=True)
    elif case == 'success':
        metadata['State']['ExitCode'] = 0
    elif case == 'mounted':
        metadata['Mounts'] = [{'Source': '/farm', 'Destination': '/workspace', 'RW': False}]
    print(json.dumps([metadata]))
    sys.exit(0)
if args[0] == 'commit':
    print('sha256:' + 'b' * 64)
    sys.exit(0)
if args[0] == 'build':
    sys.exit(int(os.environ.get('FAKE_BUILD_EXIT', '0')))
raise SystemExit('Unexpected Docker action in recovery: ' + repr(args))
'''


class ElevatorRecoveryTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory(prefix='louti-build-test-')
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        (self.root / 'scripts').mkdir()
        (self.root / 'bin').mkdir()
        shutil.copy2(ROOT / 'scripts/resume_elevator_build.sh',
                     self.root / 'scripts/resume_elevator_build.sh')
        docker = self.root / 'bin/docker'
        docker.write_text(FAKE_DOCKER)
        docker.chmod(0o755)
        self.log = self.root / 'docker.calls'
        self.log.write_text('')
        self.env = dict(os.environ, PATH=str(self.root / 'bin') + ':' + os.environ['PATH'],
                        FAKE_LOG=str(self.log))

    def invoke(self, case='valid', checkpoint=CHECKPOINT, **extra):
        result = subprocess.run(['bash', str(self.root / 'scripts/resume_elevator_build.sh'), checkpoint],
                                env=dict(self.env, FAKE_CASE=case, **extra), capture_output=True,
                                text=True, timeout=10)
        calls = [json.loads(line) for line in self.log.read_text().splitlines()]
        return result, calls

    def assert_rejected_without_mutation(self, case):
        result, calls = self.invoke(case)
        self.assertNotEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertTrue(calls)
        self.assertTrue(all(call[0] in ('info', 'inspect') for call in calls), calls)

    def test_valid_checkpoint_committed_and_resumed_offline_without_removal(self):
        result, calls = self.invoke()
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertEqual([call[0] for call in calls], ['info', 'inspect', 'commit', 'build'])
        cache = 'louti:elevator-cache-' + CHECKPOINT
        self.assertEqual(calls[2], ['commit', FULL_ID, cache])
        build = calls[3]
        self.assertEqual(build[build.index('--network') + 1], 'none')
        self.assertIn('LOUTI_ELEVATOR_CACHE=' + cache, build)
        self.assertIn('louti:elevator', build)
        self.assertIn(str(self.root / 'docker/Dockerfile.elevator-resume'), build)

    def test_foreign_workdir_rejected(self):
        self.assert_rejected_without_mutation('foreign_directory')

    def test_foreign_command_rejected(self):
        self.assert_rejected_without_mutation('foreign_command')

    def test_running_checkpoint_rejected(self):
        self.assert_rejected_without_mutation('running')

    def test_absent_checkpoint_rejected(self):
        self.assert_rejected_without_mutation('absent')

    def test_successful_or_mounted_container_not_used_as_failed_build(self):
        for case in ('success', 'mounted'):
            with self.subTest(case=case):
                self.log.write_text('')
                self.assert_rejected_without_mutation(case)

    def test_invalid_identity_rejected_before_docker(self):
        result, calls = self.invoke(checkpoint='farm-container')
        self.assertNotEqual(result.returncode, 0)
        self.assertEqual(calls, [])

    def test_resume_build_failure_propagates(self):
        result, calls = self.invoke(FAKE_BUILD_EXIT='23')
        self.assertEqual(result.returncode, 23, result.stdout + result.stderr)
        self.assertNotIn('image completed', result.stdout)
        self.assertEqual(calls[-1][0], 'build')
        self.assertFalse(any(call[0] in ('rm', 'stop', 'run', 'exec') for call in calls))


class ElevatorBuildConstraints(unittest.TestCase):
    def test_fresh_and_resume_use_same_single_job_cmake_contract(self):
        fresh = (ROOT / 'docker/Dockerfile.elevator').read_text()
        resume = (ROOT / 'docker/Dockerfile.elevator-resume').read_text()
        self.assertIn('ARG BUILD_JOBS=1', fresh)
        self.assertIn('MAKEFLAGS="-j${BUILD_JOBS} -l${BUILD_JOBS}"', fresh)
        self.assertIn('CMAKE_BUILD_PARALLEL_LEVEL="${BUILD_JOBS}"', fresh)
        self.assertIn('MAKEFLAGS="-j1 -l1" CMAKE_BUILD_PARALLEL_LEVEL=1', resume)
        self.assertIn('LOUTI_BUILD_JOBS:-1', (ROOT / 'scripts/elevator.sh').read_text())
        args = r'--cmake-args\s+(-D[^\n]+)'
        self.assertEqual(re.search(args, fresh).group(1), re.search(args, resume).group(1))
        for text in (fresh, resume):
            self.assertIn('--packages-select lio', text)
            self.assertIn('--executor sequential', text)

    def test_resume_verifies_existing_sources_without_install_or_clean(self):
        recipe = (ROOT / 'docker/Dockerfile.elevator-resume').read_text()
        commands = '\n'.join(line for line in recipe.splitlines() if not line.lstrip().startswith('#'))
        for prohibited in ('apt-get', 'rosdep', 'git clone', 'git fetch', 'pip install',
                           'rm -rf', '--cmake-clean-cache', '--clean-first', '--cmake-force-configure'):
            self.assertNotIn(prohibited, commands)
        self.assertIn('cmp /tmp/louti-elevator-resume.lock.json /opt/louti_elevator_build/docker/elevator.lock.json', commands)
        self.assertIn('test -s /opt/louti_elevator/build/lio/CMakeCache.txt', commands)
        self.assertLess(commands.index('cmp '), commands.index('fetch_elevator.py --dest /opt/louti_elevator'))
        self.assertLess(commands.index('fetch_elevator.py --dest /opt/louti_elevator'), commands.index('colcon build'))
        self.assertNotRegex(commands, r'(?m)^COPY\s+.*(?:src/|patches/)')


if __name__ == '__main__':
    unittest.main()
