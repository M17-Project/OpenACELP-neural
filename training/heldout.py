"""Generate aligned clean, decoder and (with a real checkpoint) FARGAN WAVs."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile

import numpy as np
from scipy import signal
import soundfile as sf


def load_generator(path, phase='reg'):
    import fargan
    import torch

    with path.open('rb') as f:
        digest = hashlib.file_digest(f, 'sha256').hexdigest()
    if digest != path.with_suffix('.sha256').read_text().strip():
        raise ValueError('Checkpoint digest mismatch')
    saved = torch.load(path, map_location='cpu', weights_only=True)
    if saved['settings']['phase'] != phase or saved['step'] < 1:
        raise ValueError(f'Expected a trained {phase} checkpoint')
    model = fargan.FARGAN(*saved['model_args'], **saved['model_kwargs'])
    model.load_state_dict(saved['state_dict'], strict=True)
    model.eval()
    fargan.n = lambda x: x.clamp(-1, 1)  # turn off training dither

    @torch.inference_mode()
    def generate(rows):
        # Output j aligns to feature j+3. Use only this utterance's edge context.
        x = np.pad(rows[:, :20], ((3, 1), (0, 0)), mode='edge')
        periods = np.rint(256. / np.exp2(x[:, 18]+1.5)).astype(np.int64)
        wave, _ = model(torch.from_numpy(x[None]), torch.from_numpy(periods[None]), len(rows))
        return deemphasize(wave.flatten().numpy())
    return generate, dict(checkpoint=path.name, step=saved['step'], phase=phase, sha256=digest,
                          dataset=saved['settings']['dataset'])


def deemphasize(y):
    return signal.lfilter([1.], [1., -.85], y)


def decode(frames):
    with tempfile.TemporaryDirectory() as tmp:
        bits, pcm = Path(tmp)/'bits', Path(tmp)/'pcm'
        bits.write_bytes(frames)
        subprocess.run(['oa_decode', '-p', bits, pcm], check=True, stderr=subprocess.PIPE)
        return signal.resample_poly(np.fromfile(pcm, '<i2').astype(float)/32768., 2, 1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('--checkpoint', type=Path)
    parser.add_argument('--adversarial', type=Path, help='Compare against this adversarial checkpoint')
    parser.add_argument('--speakers', type=int, default=3)
    parser.add_argument('--dev', type=Path, default=Path('data/tetra-v1/dev-clean'))
    args = parser.parse_args()
    if args.speakers < 1 or (args.adversarial and not args.checkpoint):
        parser.error('Choose at least one speaker and supply regression weights for a paired test')
    generate, run = load_generator(args.checkpoint) if args.checkpoint else (None, {})
    if args.adversarial:
        latest, adv = load_generator(args.adversarial, 'adv')
        if adv['dataset'] != run['dataset']:
            raise ValueError('Mismatched training splits')
        run = dict(models={'regression': run, 'adversarial': adv})
    dev = args.dev
    args.output.mkdir(exist_ok=False)
    (args.output/'ATTRIBUTION.txt').write_bytes((dev.parent/'ATTRIBUTION.txt').read_bytes())
    targets = np.memmap(dev/'target.s16', '<i2', 'r')
    features = np.memmap(dev/'features.f32', '<f4', 'r').reshape(-1, 36)
    packed = np.memmap(dev/'frames.bin', 'u1', 'r')
    speakers = set()
    with (dev/'manifest.jsonl').open() as manifest:
        for record in map(json.loads, manifest):
            uid = record['id']
            speaker = uid.split('-')[0]
            count = record['samples']
            if speaker in speakers or not 64000 <= count <= 96000:
                continue
            speakers.add(speaker)
            start = record['start_row']
            end = start + record['rows']
            waves = dict(clean=deemphasize(targets[start*160:end*160]/32768.),
                         acelp=decode(packed[start*6:end*6].tobytes()))
            if args.adversarial:
                waves['regression'] = generate(features[start:end])
                waves['adversarial'] = latest(features[start:end])
            elif generate:
                waves['fargan'] = generate(features[start:end])
            report = dict(id=uid, samples=count, **run)
            for name, wave in waves.items():
                samples = wave[80:80+count]
                if len(samples) != count or not np.isfinite(samples).all():
                    raise ValueError(f'Bad signal for {uid} {name}')
                report[name] = dict(peak=float(abs(samples).max()),
                                    clips=int(np.count_nonzero(abs(samples) >= 1)))
                sf.write(args.output/f'{uid}-{name}.wav', samples, 16000, subtype='PCM_16')
            print(json.dumps(report), flush=True)
            if len(speakers) == args.speakers:
                return
    raise ValueError('Insufficient distinct speakers')


if __name__ == '__main__':
    main()
