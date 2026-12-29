"""Decode one packed call using the C library and the corresponding PyTorch generator."""
import argparse
import hashlib
from pathlib import Path
import subprocess
import tempfile

import numpy as np
from scipy import signal
from scipy.io import wavfile
import torch
import fargan


def reference(model, rows):
    if hashlib.sha256(model.read_bytes()).hexdigest() != model.with_suffix('.sha256').read_text().strip():
        raise ValueError('Generator checksum mismatch')
    saved = torch.load(model, map_location='cpu', weights_only=True)
    net = fargan.FARGAN(*saved['model_args'], **saved['model_kwargs'])
    net.load_state_dict(saved['state_dict'], strict=True)
    net.eval()
    fargan.n = lambda x: x.clamp(-1, 1)
    x = np.pad(rows[:, :20], ((3, 1), (0, 0)), mode='edge')
    periods = np.rint(256. / np.exp2(x[:, 18]+1.5)).astype(np.int64)
    with torch.inference_mode():
        audio, _ = net(torch.from_numpy(x[None]), torch.from_numpy(periods[None]), len(rows))
    return signal.lfilter([1.], [1., -.85], audio.flatten().numpy())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('generator', type=Path)
    parser.add_argument('packed', type=Path)
    parser.add_argument('--build', type=Path, default=Path('build'))
    parser.add_argument('--features', type=Path, help='original .f32 rows for this utterance')
    args = parser.parse_args()
    raw = subprocess.check_output([args.build/'dump_features', args.packed])
    if args.features and raw != args.features.read_bytes():
        raise SystemExit('Features differ from stored training rows')
    rows = np.frombuffer(raw, '<f4').reshape(-1, 36)
    if len(rows) < 3:
        raise SystemExit('Supply at least one packed voice frame')
    torch.set_num_threads(1)
    p = reference(args.generator, rows)
    with tempfile.TemporaryDirectory() as tmp:
        wav = Path(tmp)/'out.wav'
        subprocess.run([args.build/'oaf_decode', args.packed, wav], check=True)
        rate, samples = wavfile.read(wav)
    if rate != 16000 or samples.shape != p.shape or samples.dtype != np.int16:
        raise SystemExit('Unexpected WAV geometry')
    c = samples.astype(float)/32768.
    lag = signal.correlation_lags(len(c),len(p))[signal.correlate(c,p).argmax()]
    a,b = [np.abs(signal.stft(x, 16000, nperseg=min(512,len(x)))[2]) for x in (c,p)]
    active = b.max(0) > b.max()*10**(-50/20)
    if not active.any():
        raise SystemExit('Supply a voiced test signal')
    diff = 20*np.log10((a[:,active]+1e-5)/(b[:,active]+1e-5))
    lsd = np.sqrt(np.mean(diff**2, axis=0)).mean()
    print(f'{len(rows)//3} frames, lag {lag} samples, log spectral distance {lsd:.3f} dB')
    if lag != 0 or not lsd < 2:
        raise SystemExit('Mismatch')


if __name__ == '__main__':
    main()
