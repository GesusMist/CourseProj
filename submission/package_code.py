#!/usr/bin/env python3
"""Build or inspect the strictly allowlisted code-only coursework ZIP."""
import argparse
import ast
import hashlib
import json
from pathlib import Path, PurePosixPath
import stat
import zipfile

ROOT = Path(__file__).resolve().parents[1]
PREFIX = 'CS689Zhengzhong_code/'
HELPERS = ('reproduce.py', 'test_reproduce.py', 'test_dependencies.py', 'fetch_dependencies.py', 'repair_decord.py', 'package_code.py', 'dependencies.json')
TESTS = ('test_cpu_foundations.py', 'test_guided.py')
MAX_FILE = 1_000_000
MAX_TOTAL = 5_000_000
CORE_SOURCE = ('src/causal_guidance/backbone/ctrl_world_adapter.py', 'src/causal_guidance/cli.py', 'src/causal_guidance/config.py', 'src/causal_guidance/data/actions.py', 'src/causal_guidance/data/cases.py', 'src/causal_guidance/data/pilot_inputs.py', 'src/causal_guidance/diagnostics/__init__.py', 'src/causal_guidance/diagnostics/gradient_modes.py', 'src/causal_guidance/diagnostics/guidance.py', 'src/causal_guidance/diagnostics/precision.py', 'src/causal_guidance/measurements/losses.py', 'src/causal_guidance/measurements/masks.py', 'src/causal_guidance/measurements/metrics.py', 'src/causal_guidance/sampling/decode_layout.py', 'src/causal_guidance/sampling/guided.py', 'src/causal_guidance/sampling/long_rollout.py', 'src/causal_guidance/sampling/native.py', 'src/causal_guidance/sampling/paired.py', 'src/causal_guidance/sampling/scheduler_adapter.py', 'src/causal_guidance/utils/provenance.py')


def allowed(name):
    p = PurePosixPath(name)
    if not p.parts or name != p.as_posix() or p.is_absolute() or '..' in p.parts or '\\' in name:
        return False
    if name in ('README.md', 'pyproject.toml', 'requirements-runtime.txt', 'requirements-lock.txt'):
        return True
    if len(p.parts) >= 3 and p.parts[0] == 'src' and p.suffix == '.py':
        return all(not part.startswith('.') and part != '__pycache__' for part in p.parts)
    if len(p.parts) == 2 and p.parts[0] == 'scripts' and p.suffix == '.py':
        return not p.name.startswith('.')
    if p.parts[0] == 'configs' and p.suffix == '.yaml' and p.name != 'local.yaml':
        return all(not part.startswith('.') for part in p.parts)
    return name in {'submission/' + n for n in HELPERS} | {'tests/unit/' + n for n in TESTS}


def selection(root):
    root = Path(root)
    mapping = {}
    for pattern in ('src/**/*.py', 'scripts/*.py', 'configs/**/*.yaml'):
        for p in sorted(root.glob(pattern)):
            name = p.relative_to(root).as_posix()
            if allowed(name):
                mapping[name] = p
    for name in ('pyproject.toml', 'requirements-runtime.txt'):
        mapping[name] = root / name
    for name in ('README.md', 'requirements-lock.txt'):
        source = root / 'submission' / name
        mapping[name] = source if source.is_file() else root / name
    for name in HELPERS:
        mapping['submission/' + name] = root / 'submission' / name
    for name in TESTS:
        mapping['tests/unit/' + name] = root / 'tests/unit' / name
    for name, path in mapping.items():
        if not allowed(name) or not path.is_file() or path.is_symlink():
            raise ValueError('Missing, forbidden, or symlink input: ' + name)
        if any(parent.is_symlink() for parent in path.parents if parent != root.parent):
            raise ValueError('Symlink ancestor: ' + name)
        if not 0 < path.stat().st_size <= MAX_FILE:
            raise ValueError('Empty or oversized input: ' + name)
        payload = path.read_bytes()
        check_text(name, payload)
    if sum(p.stat().st_size for p in mapping.values()) > MAX_TOTAL:
        raise ValueError('Code-only payload exceeds the fixed five-megabyte limit')
    return mapping


def check_text(name, payload):
    if not payload or len(payload) > MAX_FILE or b'\x00' in payload:
        raise ValueError('Empty, oversized, or binary input: ' + name)
    source = payload.decode('utf-8')
    if name.endswith('.py'):
        ast.parse(source, filename=name)
    elif name.endswith('.json'):
        json.loads(source)


def inspect(path):
    files = []
    with zipfile.ZipFile(path) as archive:
        names = archive.namelist()
        if len(names) != len(set(names)):
            raise ValueError('Duplicate archive member')
        if sum(e.file_size for e in archive.infolist()) > MAX_TOTAL:
            raise ValueError('Oversized declared payload')
        entries = archive.infolist()
        for entry in entries:
            if not 0 < entry.file_size <= MAX_FILE:
                raise ValueError('Empty or oversized archive member')
            if not entry.filename.startswith(PREFIX) or entry.is_dir():
                raise ValueError('Unexpected archive layout')
            name = entry.filename[len(PREFIX):]
            mode = stat.S_IFMT(entry.external_attr >> 16)
            if not allowed(name) or mode not in (0, stat.S_IFREG):
                raise ValueError('Forbidden archive member: ' + name)
        required = {'README.md', 'pyproject.toml', 'requirements-runtime.txt', 'requirements-lock.txt'} | {'submission/' + n for n in HELPERS} | {'tests/unit/' + n for n in TESTS} | set(CORE_SOURCE)
        if not required <= {e.filename[len(PREFIX):] for e in entries}:
            raise ValueError('Required core source, tests, or README missing')
        for entry in entries:
            name = entry.filename[len(PREFIX):]
            payload = archive.read(entry)
            check_text(name, payload)
            files.append({'path': name, 'bytes': len(payload), 'sha256': hashlib.sha256(payload).hexdigest()})
        if archive.testzip() is not None:
            raise ValueError('Failed ZIP CRC')

    total = sum(f['bytes'] for f in files)
    if total > MAX_TOTAL:
        raise ValueError('Oversized payload')
    return {'status': 'passed', 'kind': 'code_only', 'archive': Path(path).name,
            'archive_bytes': Path(path).stat().st_size, 'sha256': hashlib.sha256(Path(path).read_bytes()).hexdigest(),
            'file_count': len(files), 'uncompressed_bytes': total,
            'text_only': True, 'source_allowlist_passed': True, 'files': files}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--output', type=Path)
    group.add_argument('--verify', type=Path)
    group.add_argument('--list', action='store_true')
    args = parser.parse_args()
    if args.verify:
        result = inspect(args.verify)
    else:
        mapping = selection(ROOT)
        if args.list:
            print('\n'.join(sorted(mapping)))
            return
        if args.output.exists() or args.output.with_suffix(args.output.suffix + '.sha256').exists():
            raise FileExistsError('Refusing to replace an existing submission ZIP')
        args.output.parent.mkdir(parents=True, exist_ok=True)
        frozen = {n: p.read_bytes() for n, p in mapping.items()}
        with zipfile.ZipFile(args.output, 'x', compression=zipfile.ZIP_DEFLATED, compresslevel=9) as archive:
            for name, payload in sorted(frozen.items()):
                entry = zipfile.ZipInfo(PREFIX + name, (2026, 12, 8, 0, 0, 0))
                entry.compress_type = zipfile.ZIP_DEFLATED
                entry.external_attr = (stat.S_IFREG | (0o755 if name.endswith('.sh') else 0o644)) << 16
                archive.writestr(entry, payload)
        if any(p.read_bytes() != frozen[n] for n, p in mapping.items()):
            raise RuntimeError('Input changed during packaging; archive must not be submitted')
        result = inspect(args.output)
        sidecar = args.output.with_suffix(args.output.suffix + '.sha256')
        with sidecar.open('x') as stream:
            stream.write(result['sha256'] + '  ' + args.output.name + '\n')
    print(json.dumps({k: v for k, v in result.items() if k != 'files'}, indent=2))


if __name__ == '__main__':
    main()
