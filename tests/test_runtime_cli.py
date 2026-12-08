"""Exercise command rejection without Docker, ROS, network or a robot."""
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[1]
MOCK_DOCKER = r'''#!/usr/bin/env python3
import json
import os
import sys

args = sys.argv[1:]
with open(os.environ['FAKE_LOG'], 'a') as out:
    out.write(json.dumps(args) + '\n')
if args[0] == 'info':
    sys.exit(0)
if args[0] == 'ps':
    print(os.environ.get('FAKE_FARM', ''))
    sys.exit(0)
if args[0] == 'image':
    sys.exit(0)
if args[0] == 'inspect':
    if len(args) > 2 and 'Labels' in args[2]:
        print(os.environ.get('FAKE_LABEL', 'shan504/louti'))
    elif len(args) > 2 and 'Running' in args[2]:
        print('true')
    sys.exit(0)
if args[0] == 'exec':
    sys.exit(int(os.environ.get('FAKE_ARM_EXIT', '0')))
if args[0] in ('run', 'stop', 'rm', 'build'):
    sys.exit(0)
'''


class RuntimeCliGuards(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix='louti-cli-test-')
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        for directory in ('scripts', 'bin', 'config/local', 'runtime/routes'):
            (self.root / directory).mkdir(parents=True, exist_ok=True)
        for name in ('louti', 'setup.sh', 'doctor.sh'):
            shutil.copy2(ROOT / 'scripts' / name, self.root / 'scripts' / name)
        mock = self.root / 'bin/docker'
        mock.write_text(MOCK_DOCKER)
        mock.chmod(0o755)
        ss = self.root / 'bin/ss'
        ss.write_text("#!/usr/bin/env python3\nimport os,sys\nprint(os.environ.get('FAKE_UDP',''))\nsys.exit(int(os.environ.get('FAKE_SS_EXIT','0')))\n")
        ss.chmod(0o755)
        self.log = self.root / 'calls'
        self.log.write_text('')
        self.env = dict(os.environ, PATH=str(self.root / 'bin') + ':' + os.environ['PATH'],
                        FAKE_LOG=str(self.log))

    def rejected(self, args, extra=None, forbidden=()):
        result = subprocess.run([str(self.root / 'scripts/louti'), *args],
                                env=dict(self.env, **(extra or {})),
                                capture_output=True, text=True)
        self.assertNotEqual(result.returncode, 0, result.stdout + result.stderr)
        calls = self.log.read_text()
        for command in forbidden:
            self.assertNotIn('"' + command + '"', calls)

    def test_route_path_traversal_rejected(self):
        self.rejected(['navigate', '../farm'], forbidden=('exec', 'run', 'stop', 'rm'))

    def test_foreign_container_never_stopped(self):
        self.rejected(['stop'], {'FAKE_LABEL': 'farm'}, forbidden=('exec', 'stop', 'rm'))

    def test_farm_runtime_blocks_start(self):
        self.rejected(['start'], {'FAKE_FARM': 'go2-lio-nav'}, forbidden=('run', 'rm'))

    def test_existing_lidar_socket_blocks_start_without_stopping_anything(self):
        self.rejected(['start'], {'FAKE_UDP': 'UNCONN 0 0 0.0.0.0:56301 0.0.0.0:*'},
                      forbidden=('run', 'stop', 'rm', 'exec'))

    def test_missing_config_blocks_start(self):
        self.rejected(['start'], forbidden=('run', 'rm'))

    def test_missing_route_blocks_navigate(self):
        self.rejected(['navigate', 'stair1'], forbidden=('exec',))

    def test_existing_route_not_overwritten(self):
        route = self.root / 'runtime/routes/stair1.yaml'
        route.write_text('existing route')
        self.rejected(['record', 'stair1'], forbidden=('exec',))
        self.assertEqual(route.read_text(), 'existing route')

    def test_farm_runtime_blocks_arm(self):
        self.rejected(['arm'], {'FAKE_FARM': 'go2-lio-nav'}, forbidden=('exec',))

    def test_arm_rejection_propagates(self):
        self.rejected(['arm'], {'FAKE_ARM_EXIT': '23'})

    def test_save_map_rejection_propagates(self):
        self.rejected(['save-map'], {'FAKE_ARM_EXIT': '24'})

    def test_extra_build_arguments_rejected(self):
        self.rejected(['build', '--anything'], forbidden=('build',))

    def test_setup_refuses_external_runtime_symlink(self):
        shutil.rmtree(self.root / 'runtime')
        with tempfile.TemporaryDirectory(prefix='louti-foreign-test-') as other:
            (self.root / 'runtime').symlink_to(other, target_is_directory=True)
            self.rejected(['setup', '--no-build'], forbidden=('build', 'run'))
            self.assertEqual(list(Path(other).iterdir()), [])


if __name__ == '__main__':
    unittest.main()
