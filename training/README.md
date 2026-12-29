# Training the TETRA FARGAN model

Run the following from the repository root on Linux. For decoding alone,
use the [C library](../README.md). Training uses PyTorch and an NVIDIA GPU.
The source for the generator, discriminator and weight exporter must match
the [pinned Opus revision](../third_party/opus/UPSTREAM_COMMIT).

## Environment

The original training run used Python 3.12, PyTorch and torchaudio 2.8.0
with CUDA 12.8, and a 32 GB RTX 5090. The Python scripts require 3.11 or
newer. Install a matching CUDA build of PyTorch and torchaudio in your
environment, then install the remaining packages.

```sh
python3 -m pip install numpy scipy soundfile pyyaml matplotlib tqdm pystoi praat-parselmouth
git clone https://github.com/xiph/opus.git ../opus
export OPUS="$(cd ../opus && pwd)"
git -C "$OPUS" checkout --detach 503d81b138d76621aae4b12786e90de48aa8db3a
export PYTHONPATH="$OPUS/dnn/torch/fargan:$OPUS/dnn/torch/osce"
export PATH="$PWD/build:$PATH"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 NVIDIA_TF32_OVERRIDE=0
export CUBLAS_WORKSPACE_CONFIG=:4096:8
cmake -B build -DOAF_TRAINING=ON -DOAF_TOOLS=ON -DOAF_TESTS=ON
cmake --build build --parallel
python3 training/test_cpu.py
```

## Corpus

Place the original [LibriSpeech](https://www.openslr.org/12/) archives
`train-clean-100.tar.gz` and `dev-clean.tar.gz` in `corpus/`. Keep the
archives compressed. See [ATTRIBUTION.txt](ATTRIBUTION.txt). The prepared
training split alone takes about 16 GiB. Keep dev-clean for evaluation.

```sh
python3 training/prep.py dev-clean --jobs 6
python3 training/prep.py train-clean-100 --jobs 6
python3 training/check.py train-clean-100 dev-clean
```

Each utterance resets the encoder, decoder and filters. A high-pass filter
and peak control precede the 8 kHz conversion. The 16 kHz target includes
80 samples of encoder delay and 0.85 pre-emphasis. The manifest limits
training windows to one utterance. Each split in `data/tetra-v1/` contains
packed frames, feature rows, target samples, a manifest and checksums.

Each row covers 10 ms and contains 36 little-endian float32 values.
Column 0 gives log RMS, 1–10 describe LSP deviations, 11 indicates voicing,
12–17 contain LPC-derived cepstral terms, 18 encodes pitch and 19 gives
centered pitch correlation. Columns 20–35 are zero. The decoder and
training pipeline share [the same extractor](../src/tetra_feat.c).

## Two-stage training

The commands below use the original batch sizes and graph switch points.
The first command in each pair saves a warmed-up checkpoint. The second
restores it, prepares CUDA graphs and continues to the requested epoch.
For ordinary eager execution, omit the stop point and skip the resume
command. The graph path uses a CPU prefetch worker. Adversarial graphs
require batch 640 and a completed 400-step discriminator warm-up.

```sh
python3 training/train.py reg --phase reg --precision amp --batch 7680 --epochs 400 --stop-at 5352
python3 training/train.py reg --phase reg --precision amp --batch 7680 --epochs 400 --resume --graphs

export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
python3 training/train.py adv --phase adv --precision amp --batch 640 --epochs 50 \
    --init runs/reg/step-000000122800.pt --stop-at 7563
python3 training/train.py adv --phase adv --precision amp --batch 640 --epochs 50 --resume --graphs
```

Each run keeps two rolling checkpoints with SHA-256 sidecars. Save any
intermediate snapshots elsewhere before they rotate out. Interrupts request
a save after the current batch. Resume with the same arguments and
`--resume`, omitting `--init` and the old stopping point. Epochs count from
the beginning of the phase. The adversarial phase freezes the conditioning
network and gain predictor. AMP may skip individual optimizer updates.
Training is stochastic and reruns may produce different weights.

## Export and listen

For the unmodified corpus and batch sizes the two phases have 307 and 873
steps per epoch. The export validates the dataset digest, phase settings,
step count, optimizer state and finite weights, then reloads the generator.

```sh
python3 training/export.py runs/adv/step-000000043650.pt adv 640 50 873 runs/export
bash training/export_c.sh runs/export/generator.pt runs/export/c
OMP_NUM_THREADS=1 python3 training/heldout.py runs/voices --speakers 6 \
    --checkpoint runs/reg/step-000000122800.pt --adversarial runs/adv/step-000000043650.pt
python3 training/compare.py runs/voices > runs/metrics.csv
```

The Python evaluation removes the 80-sample encoder delay from all four
tracks. STOI estimates intelligibility and does not measure preference.
To build a new decoder, replace the C files and SHA256SUMS in `model/`
with the tested export, update MODEL.txt and rebuild.

## Testing against PyTorch

Use the generator and its matching .sha256 file from the same export as
the C weights. The original PyTorch checkpoints are kept outside Git.
Choose a packed file containing one complete spoken utterance.

```sh
python3 tests/compare_with_python.py runs/export/generator.pt speech.bin
```

The test compares complete, delay-compensated WAV output with PyTorch
synthesis from the same conditioning rows. It checks zero lag and a log
spectral distance below 2 dB. Add `--features utterance.f32` to check the
feature bytes independently. For a manifest entry, extract `6 * rows`
bytes at `6 * start_row` from frames.bin and `144 * rows` bytes at
`144 * start_row` from features.f32. Reset between utterances.
