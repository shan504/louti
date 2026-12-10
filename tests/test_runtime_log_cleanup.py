"""Log reader cleanup must handle sudo monitors without touching containers."""
import importlib.util
from pathlib import Path
import signal
import subprocess
from types import SimpleNamespace
from unittest.mock import Mock, patch
import unittest

path = Path(__file__).resolve().parents[1]/'scripts/runtime_logs.py'
spec = importlib.util.spec_from_file_location('runtime_logs', path)
logs = importlib.util.module_from_spec(spec)
spec.loader.exec_module(logs)


class LogCleanupTests(unittest.TestCase):
    def test_sudo_owned_reader_uses_only_its_known_group_with_noninteractive_kill(self):
        child = SimpleNamespace(pid=12345, poll=Mock(return_value=None))
        with patch.object(logs.os, 'killpg', side_effect=PermissionError), \
             patch.object(logs.subprocess, 'run', return_value=SimpleNamespace(returncode=0)) as run:
            self.assertTrue(logs.signal_reader(child, signal.SIGTERM))
        self.assertEqual(run.call_args.args[0], ['sudo','-n','/bin/kill','-s','SIGTERM','--','-12345'])
        self.assertEqual(run.call_args.kwargs['stdin'], subprocess.DEVNULL)

    def test_exited_reader_is_never_signalled_and_failed_privilege_does_not_raise(self):
        child = SimpleNamespace(pid=12345, poll=Mock(return_value=0))
        with patch.object(logs.os, 'killpg') as kill, patch.object(logs.subprocess, 'run') as run:
            self.assertTrue(logs.signal_reader(child, signal.SIGTERM))
            kill.assert_not_called(); run.assert_not_called()
        child.poll.return_value = None
        with patch.object(logs.os, 'killpg', side_effect=PermissionError), \
             patch.object(logs.subprocess, 'run', return_value=SimpleNamespace(returncode=1)):
            self.assertFalse(logs.signal_reader(child, signal.SIGKILL))


if __name__ == '__main__':
    unittest.main()
