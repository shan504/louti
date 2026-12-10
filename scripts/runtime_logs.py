#!/usr/bin/env python3
"""Follow indoor raw failures and operator status together; never control motion."""
import os
import selectors
import signal
import subprocess
import sys


def owned_state(name):
    result = subprocess.run(['docker', 'inspect', '-f',
        '{{index .Config.Labels "io.louti.project"}}|{{.State.Running}}', name],
        text=True, capture_output=True, timeout=10)
    if result.returncode:
        return None
    owner, separator, running = result.stdout.strip().partition('|')
    if owner != 'shan504/louti' or not separator:
        raise RuntimeError(name+' 不属于室内项目，未读取其日志')
    return running == 'true'


def commands(states):
    rows = []
    for name, running in states.items():
        if running is not None:
            rows.append((name, ['docker', 'logs', '--tail', '25']+
                         (['--follow'] if running else [])+[name]))
    if states.get('louti-patrol'):
        rows.append(('运行状态', ['docker', 'exec', '-e', 'TZ=Asia/Shanghai', 'louti-patrol',
            'bash', '/project-code/docker/elevator-entrypoint.sh', 'python3', '-u',
            '/project-code/scripts/patrol_watch.py']))
    return rows


def visible(label, text):
    # Hide bridge subscription bookkeeping, retaining bridge warnings/errors.
    if label != '运行状态' and '[foxglove_bridge' in text and '[INFO]' in text:
        return False
    return True


def signal_reader(child, signum):
    """Signal only a child log-reader group, including a sudo-owned monitor."""
    if child.poll() is not None:
        return True
    try:
        os.killpg(child.pid, signum)
        return True
    except ProcessLookupError:
        return True
    except PermissionError:
        # runtime/bin/docker execs sudo. Its monitor can be root-owned even
        # though we created the process group. Reuse terminal authorization;
        # never ask for a password from a pipe or signal a container/service.
        result = subprocess.run(['sudo', '-n', '/bin/kill', '-s', signum.name,
                                 '--', '-'+str(child.pid)],
                                stdin=subprocess.DEVNULL, capture_output=True, timeout=3)
        return result.returncode == 0 or child.poll() is not None


def main():
    states = {name: owned_state(name) for name in ('louti-indoor', 'louti-patrol')}
    rows = commands(states)
    if not rows:
        raise RuntimeError('没有室内运行进程；启动未完成')
    print('实时运行日志：定位、复走、运动门控与原始报错会直接显示。Ctrl+C 只退出日志，不会停车。', flush=True)
    selector, children, buffers, failures = selectors.DefaultSelector(), [], {}, []
    interrupted = False
    try:
        for label, command in rows:
            child = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                     preexec_fn=os.setpgrp)
            # Keep the SSH login session/controlling terminal: sudo's cached
            # authorization is tied to it. A separate process group still lets
            # cleanup stop only these log readers, never the login shell.
            children.append(child)
            selector.register(child.stdout, selectors.EVENT_READ, (label, child))
            buffers[child.stdout] = b''
        while selector.get_map():
            for key, _ in selector.select(timeout=1.):
                label, child = key.data
                data = os.read(key.fileobj.fileno(), 65536)
                if data:
                    lines = (buffers[key.fileobj]+data).split(b'\n')
                    buffers[key.fileobj] = lines.pop()
                else:
                    lines = [buffers.pop(key.fileobj)]
                    selector.unregister(key.fileobj)
                    code = child.wait(timeout=3)
                    if code:
                        failures.append(f'{label}（退出码 {code}）')
                    print(f'[{label}] 日志流已结束，进程退出码={code}', flush=True)
                for line in lines:
                    text = line.decode('utf-8', errors='replace').rstrip()
                    if text and visible(label, text):
                        print(f'[{label}] {text}', flush=True)
    except KeyboardInterrupt:
        interrupted = True
        print('\n已退出日志查看；停车请点暂停。', flush=True)
    finally:
        selector.close()
        for child in children:
            if child.poll() is None:
                signal_reader(child, signal.SIGTERM)
        for child in children:
            try:
                child.wait(timeout=2)
            except subprocess.TimeoutExpired:
                if signal_reader(child, signal.SIGKILL):
                    child.wait(timeout=2)
                else:
                    print(f'日志读取进程 {child.pid} 尚未退出；未停止任何导航容器。', file=sys.stderr)
            finally:
                if child.stdout is not None:
                    child.stdout.close()
    if failures and not interrupted:
        raise RuntimeError('日志连接失败：'+'、'.join(failures))


if __name__ == '__main__':
    try:
        main()
    except (RuntimeError, OSError, subprocess.SubprocessError) as exc:
        print('运行日志未连接：'+str(exc), file=sys.stderr, flush=True)
        raise SystemExit(1)
