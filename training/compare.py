"""Compare aligned 16 kHz WAVs with numpy, scipy, pystoi and praat-parselmouth."""
import argparse
import csv
from pathlib import Path
import sys

import numpy as np
import parselmouth
from scipy.io import wavfile
from pystoi import stoi


def read(path):
    fs, pcm = wavfile.read(path)
    if fs != 16000 or pcm.ndim != 1 or pcm.dtype != np.int16:
        raise ValueError(f'Unexpected format for {path}')
    return pcm.astype(np.float64) / 32768


def pitch(wave):
    sound = parselmouth.Sound(wave, sampling_frequency=16000)
    contour = sound.to_pitch_ac(time_step=.01, pitch_floor=65, pitch_ceiling=500)
    return contour.selected_array['frequency'].copy()


def measure(ref, audio):
    if ref.shape != audio.shape or not len(ref):
        raise ValueError('Mismatched or missing samples')
    rms = np.sqrt(np.mean(audio**2))
    if rms <= 1e-8:
        raise ValueError('Silent output')
    clean_hz, test_hz = pitch(ref), pitch(audio)
    voiced = clean_hz > 0
    both = voiced & (test_hz > 0)
    cents = 1200 * np.abs(np.log2(test_hz[both] / clean_hz[both]))
    return dict(stoi=round(float(stoi(ref, audio, 16000, extended=False)), 4),
                clean_voiced=int(voiced.sum()),
                missing_voiced=int((voiced & ~both).sum()),
                pitch_error_over_6_semitones=int(np.count_nonzero(cents > 600)),
                median_pitch_error_cents=round(float(np.median(cents)), 1) if len(cents) else '',
                rms_dBFS=round(20*np.log10(rms), 2),
                peak=round(float(np.max(abs(audio))), 5),
                rail_samples=int(np.count_nonzero((audio <= -1) | (audio >= 32767/32768))))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    args = parser.parse_args()
    rows = []
    for path in sorted(args.directory.glob('*-clean.wav')):
        uid = path.name.removesuffix('-clean.wav')
        ref = read(path)
        paired = path.with_name(f'{uid}-adversarial.wav').is_file()
        for label in (('acelp', 'regression', 'adversarial') if paired else ('acelp', 'fargan')):
            x = read(path.with_name(f'{uid}-{label}.wav'))
            rows.append(dict(utterance=uid, system=label, samples=len(ref), **measure(ref, x)))
    if not rows:
        parser.error('No held-out WAVs found')
    table = csv.DictWriter(sys.stdout, fieldnames=rows[0].keys())
    table.writeheader()
    table.writerows(rows)


if __name__ == '__main__':
    main()
