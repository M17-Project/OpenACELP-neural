#!/usr/bin/env bash
# SPDX-License-Identifier: GPL-3.0-or-later
set -euo pipefail
weights=${1:?Usage: training/export_c.sh generator.pt [out-directory]}
out=${2:-model}
opus=${OPUS:-../opus}
expected=503d81b138d76621aae4b12786e90de48aa8db3a
test "$(git -C "$opus" rev-parse HEAD)" = "$expected" || { echo "Expected Opus $expected" >&2; exit 1; }
test "$(sha256sum "$weights" | cut -c1-64)" = "$(cat "${weights%.*}.sha256")"
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
python3 "$opus/dnn/torch/fargan/dump_fargan_weights.py" "$weights" "$tmp"
mkdir -p "$out"
cp "$tmp"/fargan_data.{c,h} "$out/"
(cd "$out" && sha256sum fargan_data.c fargan_data.h > SHA256SUMS)
