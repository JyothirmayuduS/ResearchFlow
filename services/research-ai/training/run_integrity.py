"""CPU-verifiable training records and fail-closed DPO reference checks.

A manifest describes this run, not the historical V0.1 adapter or model quality.
It is not a cryptographic signature; it detects accidental corruption/drift.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
from pathlib import Path

MANIFEST = 'run_integrity.json'


def sha_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for data in iter(lambda: f.read(1024 * 1024), b''):
            h.update(data)
    return h.hexdigest()


def require_empty_output(path: Path) -> None:
    if path.is_symlink() or (path.exists() and (not path.is_dir() or any(path.iterdir()))):
        raise ValueError('Training output must be a new or empty directory; protect existing checkpoints')


def snapshot_adapter(path: Path) -> dict:
    """Record only a complete, single safe adapter export (never pickle-load)."""
    if path.is_symlink() or not path.is_dir():
        raise ValueError('Adapter export directory missing or unsafe')
    for name in ('adapter_config.json', 'adapter_model.safetensors', 'tokenizer_config.json'):
        p = path / name
        if not p.is_file() or p.is_symlink() or p.stat().st_size == 0:
            raise ValueError(f'Incomplete adapter export: {name}')
    config = json.loads((path / 'adapter_config.json').read_text(encoding='utf-8'))
    if not isinstance(config, dict) or config.get('peft_type') != 'LORA':
        raise ValueError('Expected a LoRA adapter configuration')
    files = {}
    for p in sorted(path.iterdir()):
        if p.is_symlink() or not p.is_file() or p.suffix in {'.bin', '.pt', '.pth', '.pkl'}:
            raise ValueError(f'Unexpected adapter export entry: {p.name}')
        files[p.name] = {'sha256': sha_file(p), 'bytes': p.stat().st_size}
    return files


def write_manifest(root: Path, manifest: dict, *, initial: bool = False) -> None:
    path = root / MANIFEST
    # Exclusive initial reservation prevents two launchers using one directory.
    tmp = path if initial else path.with_suffix('.tmp')
    with tmp.open('x', encoding='utf-8') as f:
        json.dump(manifest, f, indent=2, sort_keys=True, allow_nan=False)
        f.write('\n')
        f.flush()
        os.fsync(f.fileno())
    if not initial:
        tmp.replace(path)


def verify_exports(root: Path) -> dict:
    manifest = json.loads((root / MANIFEST).read_text(encoding='utf-8'))
    if manifest.get('schema') != 1 or not isinstance(manifest.get('exports'), dict):
        raise ValueError('Invalid run integrity manifest')
    exports = manifest['exports']
    if not exports or not set(exports) <= {'sft_final', 'dpo_final'}:
        raise ValueError('No completed adapter export or unexpected path')
    if 'sft_final' not in exports:
        raise ValueError('SFT export is missing')
    for name, expected in exports.items():
        if snapshot_adapter(root / name) != expected:
            raise ValueError(f'Adapter export hash or file inventory mismatch: {name}')
    phase = manifest.get('phase')
    if phase not in {'sft_complete', 'dpo_running', 'dpo_complete'}:
        raise ValueError('Run phase has no recorded complete export')
    if phase == 'dpo_complete':
        if 'dpo_final' not in exports:
            raise ValueError('DPO completion without verified export')
        ref = manifest.get('dpo_reference', {})
        before, after = ref.get('before_sha256', ''), ref.get('after_sha256', '')
        if ref.get('kind') != 'frozen_sft_adapter' or not isinstance(before, str) or not re.fullmatch(r'[a-f0-9]{64}', before) or before != after:
            raise ValueError('DPO completion lacks unchanged reference digest')
    elif 'dpo_final' in exports:
        raise ValueError('DPO export recorded before verified completion')
    return {'phase': manifest.get('phase'), 'verified_exports': sorted(exports), 'release_eligible': False}


def dpo_reference_digest(model, *, equal, tensor_bytes, compare_initial: bool) -> str:
    """Require TRL's frozen `ref` copy of the SFT `default` adapter, not base.

    Call immediately before training to check initial equality and again after
    training to check reference integrity. Inject tensor operations for CPU tests.
    """
    if set(getattr(model, 'peft_config', {})) != {'default', 'ref'}:
        raise ValueError('DPO requires exactly the default policy and frozen SFT reference adapters')
    params = dict(model.named_parameters())
    policy = {n: p for n, p in params.items() if '.default.' in n}
    refs = {n: p for n, p in params.items() if '.ref.' in n}
    if not policy or set(refs) != {n.replace('.default.', '.ref.') for n in policy}:
        raise ValueError('DPO reference parameter inventory differs from policy')
    if not all(p.requires_grad for p in policy.values()) or any(p.requires_grad for n, p in params.items() if n not in policy):
        raise ValueError('DPO must train only the default adapter; base and reference must be frozen')
    digest = hashlib.sha256()
    for name, ref in sorted(refs.items()):
        p = policy[name.replace('.ref.', '.default.')]
        if compare_initial and not equal(p, ref):
            raise ValueError('DPO reference does not exactly match the initial SFT adapter')
        blob = tensor_bytes(ref)
        descriptor = json.dumps([name, list(ref.shape), str(ref.dtype), len(blob)], separators=(',', ':')).encode()
        digest.update(len(descriptor).to_bytes(8, 'big')); digest.update(descriptor); digest.update(blob)
    return digest.hexdigest()


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description='Verify saved adapter files against the run integrity manifest (CPU only)')
    parser.add_argument('run_directory', type=Path)
    args = parser.parse_args()
    try:
        print(json.dumps(verify_exports(args.run_directory), sort_keys=True))
    except (ValueError, OSError) as exc:
        raise SystemExit(str(exc)) from exc
