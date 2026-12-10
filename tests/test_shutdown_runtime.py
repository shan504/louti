"""Real nested shutdown scripts against a stateful Docker double, no robot."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[1]
DOCKER = r'''#!/usr/bin/env python3
import json,os,pathlib,sys
args=sys.argv[1:]
with open(os.environ['CALLS'],'a') as out: out.write(json.dumps(args)+'\n')
path=pathlib.Path(os.environ['STATE'])
state=json.loads(path.read_text())
command=args[0]
if command=='info': sys.exit(0)
name=args[-1]
if name not in state:
 print('No such container: '+name,file=sys.stderr);sys.exit(1)
row=state[name]
if command=='inspect':
 if '-f' not in args: print(json.dumps([row]))
 else:
  template=args[args.index('-f')+1]
  if 'io.louti.project' in template: print(row.get('owner','shan504/louti'))
  elif '.State.Running' in template: print(str(row['running']).lower())
  elif '.State.ExitCode' in template: print(row.get('exit',0))
elif command=='logs':
 if name in os.environ.get('FAIL_LOGS','').split(','):
  print('simulated Docker logging failure for '+name,file=sys.stderr);sys.exit(1)
 print('archived runtime log for '+name)
elif command=='stop':
 if os.environ.get('FAIL_STOP')==name:
  print('simulated stop failure',file=sys.stderr);sys.exit(42)
 row.update(running=False,exit=0);path.write_text(json.dumps(state))
elif command=='rm':
 if row['running'] or os.environ.get('FAIL_RM')==name:
  print('simulated removal failure',file=sys.stderr);sys.exit(43)
 del state[name];path.write_text(json.dumps(state))
else:
 print('unexpected Docker operation '+repr(args),file=sys.stderr);sys.exit(44)
'''


class ShutdownRuntimeTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        for folder in ('scripts','bin','runtime/maps','runtime/elevator/saved/pcd'):
            (self.root/folder).mkdir(parents=True,exist_ok=True)
        for script in ('patrol.sh','elevator.sh','louti'):
            shutil.copy2(ROOT/'scripts'/script,self.root/'scripts'/script)
        (self.root/'bin/docker').write_text(DOCKER)
        (self.root/'bin/docker').chmod(0o755)
        self.state = self.root/'state.json'
        self.calls = self.root/'calls.jsonl'
        self.state.write_text(json.dumps({'louti-indoor':{'running':False,'exit':1},
                                         'louti-patrol':{'running':True,'exit':0}}))
        self.pcd = self.root/'runtime/elevator/saved/pcd/map.pcd'
        self.pcd.write_bytes(b'original saved cloud and route')
        self.env = dict(os.environ,PATH=str(self.root/'bin')+':'+os.environ['PATH'],
                        STATE=str(self.state),CALLS=str(self.calls),
                        LOUTI_EXECUTION_MODE='replay',LOUTI_REPLAY_COLLISION_MODE='supervised')

    def command(self, script='patrol.sh', action='shutdown', **extra):
        self.calls.unlink(missing_ok=True)
        result = subprocess.run(['bash',str(self.root/'scripts'/script),action],
            env=dict(self.env,**extra),text=True,capture_output=True,timeout=5)
        calls = [json.loads(row) for row in self.calls.read_text().splitlines()]
        self.assertEqual(self.pcd.read_bytes(),b'original saved cloud and route')
        self.assertFalse(any(row[0] in ('run','exec','build') for row in calls))
        return result, calls

    def test_log_failure_does_not_abort_real_patrol_elevator_louti_chain(self):
        result,calls = self.command(FAIL_LOGS='louti-patrol,louti-indoor')
        self.assertEqual(result.returncode,0,result.stderr)
        self.assertIn('simulated Docker logging failure for louti-indoor',result.stderr)
        self.assertIn('旧室内里程计已退出',result.stdout)
        self.assertEqual(json.loads(self.state.read_text()),{})
        self.assertEqual([row[-1] for row in calls if row[0]=='rm'],['louti-patrol','louti-indoor'])
        self.assertFalse(any(row[0]=='stop' and row[-1]=='louti-indoor' for row in calls))
        archives = list((self.root/'runtime').rglob('*.inspect.json'))
        self.assertEqual(len(archives),2)
        self.assertTrue(all(json.loads(path.read_text())[0]['running'] is False for path in archives))
        result,_ = self.command()
        self.assertEqual(result.returncode,0,result.stderr)

    def test_missing_elevator_and_generic_stop_are_idempotent(self):
        self.state.write_text('{}')
        for script in ('elevator.sh','louti'):
            result,calls = self.command(script,'stop')
            self.assertEqual(result.returncode,0,result.stderr)
            self.assertFalse(any(row[0] in ('stop','rm','logs') for row in calls))

    def test_actual_stop_or_remove_failure_is_still_fatal_and_visible(self):
        for extra,code in [({'FAIL_STOP':'louti-patrol'},42),({'FAIL_RM':'louti-indoor'},43)]:
            self.state.write_text(json.dumps({'louti-indoor':{'running':False,'exit':1},
                                             'louti-patrol':{'running':True,'exit':0}}))
            result,_ = self.command(**extra)
            self.assertEqual(result.returncode,code,result.stderr)
            self.assertIn('simulated',result.stderr)
            self.assertIn('退出码',result.stderr)
            self.assertIn('louti-indoor',json.loads(self.state.read_text()))

    def test_foreign_container_is_never_stopped_or_removed(self):
        self.state.write_text(json.dumps({'louti-indoor':{'running':False,'owner':'farm'},
                                         'louti-patrol':{'running':True}}))
        result,calls = self.command()
        self.assertNotEqual(result.returncode,0)
        self.assertFalse(any(row[0] in ('stop','rm','logs') for row in calls))


if __name__ == '__main__':
    unittest.main()
