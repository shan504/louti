#!/usr/bin/env python3
"""Fetch the exact Elevator-LIO revision and verify the two integration patches."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import subprocess

ROOT = Path(__file__).resolve().parents[1]


def run(*args, cwd=None):
    result = subprocess.run(args, cwd=cwd, check=True, stdout=subprocess.PIPE,
                            stderr=subprocess.PIPE, text=True)
    return result.stdout.strip()


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def fetch(dest, manifest, source_cache=None):
    spec = manifest['repository']
    if not re.fullmatch(r'[0-9a-f]{40}', spec['commit']):
        raise ValueError('Elevator-LIO must use a full immutable Git commit')
    if dest.is_symlink():
        raise ValueError('Destination cannot be a symlink')
    dest = dest.resolve()
    marker = dest / '.louti-elevator.json'
    if dest.exists() and any(dest.iterdir()) and not marker.is_file():
        raise ValueError('Refusing nonempty, unowned destination: ' + str(dest))
    dest.mkdir(parents=True, exist_ok=True)
    if marker.exists() and json.loads(marker.read_text()) != manifest:
        raise ValueError('Pinned manifest changed; use a fresh independent destination')
    for patch in manifest['patches']:
        if digest(ROOT / patch['path']) != patch['sha256']:
            raise ValueError('Patch SHA256 mismatch: ' + patch['path'])
    marker.write_text(json.dumps(manifest, indent=2) + '\n')
    repo = dest / spec['directory']
    if repo.is_symlink():
        raise ValueError('Checkout cannot be a symlink')
    if not repo.exists():
        repo.mkdir(parents=True)
        run('git', 'init', '-q', str(repo))
        run('git', 'remote', 'add', 'origin', spec['url'], cwd=repo)
    if run('git', 'remote', 'get-url', 'origin', cwd=repo) != spec['url']:
        raise ValueError('Existing checkout has another origin; left untouched')
    try:
        head = run('git', 'rev-parse', '--verify', 'HEAD', cwd=repo)
    except subprocess.CalledProcessError:
        head = None
    if head is None:
        run('git', 'fetch', '--depth=1', str(source_cache or 'origin'), spec['commit'], cwd=repo)
        run('git', 'checkout', '--detach', spec['commit'], cwd=repo)
    if run('git', 'rev-parse', 'HEAD', cwd=repo) != spec['commit']:
        raise ValueError('Existing checkout revision differs; left untouched')
    changed = run('git', 'diff', '--name-only', 'HEAD', cwd=repo).splitlines()
    untracked = run('git', 'ls-files', '--others', '--exclude-standard', cwd=repo)
    if untracked:
        raise ValueError('Untracked source files found; left untouched')
    expected = manifest['patched_files']
    if changed:
        if set(changed) != set(expected) or any(digest(repo / name) != value for name, value in expected.items()):
            raise ValueError('Local source edits differ from pinned integration; left untouched')
    else:
        for patch in manifest['patches']:
            path = str(ROOT / patch['path'])
            run('git', 'apply', '--check', path, cwd=repo)
            run('git', 'apply', path, cwd=repo)
    if any(digest(repo / name) != value for name, value in expected.items()):
        raise ValueError('Patched source SHA256 mismatch')
    if set(run('git', 'diff', '--name-only', 'HEAD', cwd=repo).splitlines()) != set(expected):
        raise ValueError('Unexpected modified file in pinned source')
    print('Verified Elevator-LIO ' + spec['commit'] + ' at ' + str(repo))
    return repo


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dest', type=Path, default=Path('/opt/louti_elevator'))
    parser.add_argument('--manifest', type=Path, default=ROOT / 'docker/elevator.lock.json')
    parser.add_argument('--source-cache', type=Path,
                        help='Optional read-only local Git checkout used instead of network fetch')
    args = parser.parse_args()
    try:
        fetch(args.dest, json.loads(args.manifest.read_text()), args.source_cache)
    except (OSError, ValueError, KeyError, subprocess.CalledProcessError) as exc:
        detail = getattr(exc, 'stderr', '')
        raise SystemExit(str(exc) + ('\n' + detail if detail else ''))


if __name__ == '__main__':
    main()
