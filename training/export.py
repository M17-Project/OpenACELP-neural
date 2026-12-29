"""Verify a complete training snapshot and export only the inference generator."""
import argparse
import hashlib
import json
import os
from pathlib import Path

import torch


def digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def checked_model(checkpoint, phase, batch, epochs, steps, precision):
    checksum = digest(checkpoint)
    if checksum != checkpoint.with_suffix('.sha256').read_text().strip():
        raise ValueError(f'Bad checksum for {checkpoint}')
    obj = torch.load(checkpoint, weights_only=True, map_location='cpu')
    expected = dict(phase=phase, batch=batch, steps=steps, precision=precision,
                    seed=2026, deterministic=False,
                    dataset=digest(Path('data/tetra-v1/train-clean-100/SHA256SUMS')))
    if obj['version'] != 1 or any(obj['settings'][k] != v for k, v in expected.items()):
        raise ValueError(f'Unexpected checkpoint settings {obj["settings"]}')
    if obj['step'] != steps * epochs or not 0 <= obj['skipped'] < steps * epochs:
        raise ValueError('Phase incomplete or no successful updates')
    updates = {}
    for key in (['g', 'd'] if phase == 'adv' else ['g']):
        opt, schedule, _ = obj['optim'][key]
        updates[key] = schedule['last_epoch']
        if not opt['state'] or not updates[key] or any(
                int(v['step']) != updates[key] for v in opt['state'].values()):
            raise ValueError(f'Inconsistent optimizer state for {key}')
    for weights in (obj['state_dict'], obj['disc']):
        if weights is not None and not all(torch.isfinite(t).all() for t in weights.values()):
            raise ValueError('Non-finite model parameters')
    result = dict(settings=obj['settings'], step=obj['step'], skipped=obj['skipped'],
                  updates=updates, epochs=epochs, checkpoint=checkpoint.name,
                  checkpoint_sha256=checksum)
    weights = {k: obj[k] for k in ['model_args', 'model_kwargs', 'state_dict']}
    return weights, result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('checkpoint', type=Path)
    parser.add_argument('phase', choices=['reg', 'adv'])
    parser.add_argument('batch', type=int)
    parser.add_argument('epochs', type=int)
    parser.add_argument('steps', type=int)
    parser.add_argument('output', type=Path)
    parser.add_argument('--precision', choices=['amp', 'fp32'], default='amp')
    args = parser.parse_args()
    import fargan
    weights, info = checked_model(args.checkpoint, args.phase, args.batch, args.epochs,
                                  args.steps, args.precision)
    args.output.mkdir(parents=True, exist_ok=True)
    path = args.output / ('generator.pt' if args.phase == 'adv' else 'regression-generator.pt')
    temp = path.with_suffix('.pt.tmp')
    torch.save(weights, temp)
    loaded = torch.load(temp, weights_only=True, map_location='cpu')
    net = fargan.FARGAN(*loaded['model_args'], **loaded['model_kwargs'])
    net.load_state_dict(loaded['state_dict'], strict=True)
    net.eval()
    os.replace(temp, path)
    info.update(generator=path.name, generator_sha256=digest(path))
    path.with_suffix('.sha256').write_text(info['generator_sha256'] + '\n')
    meta = path.with_suffix('.json')
    temp = meta.with_suffix('.json.tmp')
    temp.write_text(json.dumps(info, indent=2) + '\n')
    os.replace(temp, meta)
    print(json.dumps(info), flush=True)


if __name__ == '__main__':
    main()
