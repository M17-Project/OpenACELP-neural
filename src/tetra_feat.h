// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once
#include "openacelp.h"
#include <stddef.h>

typedef struct {
    oa_dec_t dec;
    int16_t tail[160];
} tetra_state;

void tetra_init(tetra_state *s);
// One 137-bit voice frame, packed MSB-first in 18 bytes. Reset at call start.
void tetra_frame(tetra_state *s, const uint8_t packed[18], float rows[3][36], int16_t pcm[240]);
// Batch helpers. Each call resets the codec, as for a new utterance.
void tetra_batch(size_t frames, const int16_t *input, uint8_t *packed, float *rows, int16_t *decoded);
void tetra_replay(size_t frames, const uint8_t *packed, float *rows, int16_t *decoded);
