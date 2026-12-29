// SPDX-License-Identifier: GPL-3.0-or-later
#include "oafargan.h"
#include "tetra_feat.h"
#include "fargan.h"
#include <math.h>
#include <stdlib.h>
#include <string.h>

_Static_assert(OAF_DELAY == FARGAN_FRAME_SIZE, "one feature row of lookahead");
_Static_assert(OAF_SAMPLES_PER_FRAME == 3 * OAF_DELAY, "three rows per frame");
_Static_assert(OAF_FRAME_BYTES == OA_FRAME_BYTES, "packed OpenACELP frame");

struct oaf_decoder {
    tetra_state tetra;
    FARGANState net;
    float last[NB_FEATURES];
    int started;
};

size_t oaf_size(void) { return sizeof(oaf_decoder); }

void oaf_reset(oaf_decoder *dec)
{
    tetra_init(&dec->tetra);
    fargan_init(&dec->net);
    dec->started = 0;
}

void oaf_init(oaf_decoder *dec) { oaf_reset(dec); }

oaf_decoder *oaf_create(void)
{
    oaf_decoder *dec = malloc(sizeof(*dec));
    if (dec) oaf_init(dec);
    return dec;
}

void oaf_destroy(oaf_decoder *dec) { free(dec); }

int oaf_decode_float(oaf_decoder *dec, float *pcm, const uint8_t *packed)
{
    float rows[3][36];
    int16_t narrow[OA_FRAME_SAMPLES];
    if (packed[OA_FRAME_BYTES - 1] & 0x7f) return -1;
    tetra_frame(&dec->tetra, packed, rows, narrow);
    if (!dec->started) {
        fargan_prime(&dec->net, rows[0]);
        memset(pcm, 0, OAF_DELAY * sizeof(*pcm));
        dec->started = 1;
    } else {
        fargan_synthesize(&dec->net, pcm, rows[0]);
    }
    for (int i = 1; i < 3; ++i)
        fargan_synthesize(&dec->net, pcm + i * OAF_DELAY, rows[i]);
    memcpy(dec->last, rows[2], sizeof(dec->last));
    return OAF_SAMPLES_PER_FRAME;
}

int oaf_flush_float(oaf_decoder *dec, float *pcm)
{
    if (!dec->started) return 0;
    fargan_synthesize(&dec->net, pcm, dec->last);
    oaf_reset(dec);
    return OAF_DELAY;
}

static int quantize(int16_t *pcm, const float *samples, int count)
{
    for (int i = 0; i < count; ++i) {
        const float x = roundf(32768.f * samples[i]);
        pcm[i] = (int16_t)fminf(32767.f, fmaxf(-32768.f, x));
    }
    return count;
}

int oaf_decode(oaf_decoder *dec, int16_t *pcm, const uint8_t *packed)
{
    float samples[OAF_SAMPLES_PER_FRAME];
    int count = oaf_decode_float(dec, samples, packed);
    return quantize(pcm, samples, count);
}

int oaf_flush(oaf_decoder *dec, int16_t *pcm)
{
    float samples[OAF_DELAY];
    int count = oaf_flush_float(dec, samples);
    return quantize(pcm, samples, count);
}
