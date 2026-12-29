// SPDX-License-Identifier: GPL-3.0-or-later
#include "oafargan.h"
#include "openacelp.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define CHECK(x) do { if (!(x)) { fprintf(stderr, "line %d: %s\n", __LINE__, #x); return 1; } } while (0)
int main(void)
{
    oaf_decoder *a = oaf_create(), *b = malloc(oaf_size());
    CHECK(a && b);
    oaf_init(b);
    oa_enc_t enc;
    oa_enc_init(&enc, &oa_tables_tetra);
    uint8_t bits[OA_FRAME_BITS], packed[OA_FRAME_BYTES], first[OA_FRAME_BYTES];
    int16_t in[OA_FRAME_SAMPLES], out[480], expected[480];
    float f[480];
    CHECK(oaf_flush(a, out) == 0);
    double energy = 0;
    for (int m = 0; m < 12; ++m) {
        for (int i = 0; i < OA_FRAME_SAMPLES; ++i)
            in[i] = (int16_t)(9000 * sin(.14 * (m * OA_FRAME_SAMPLES + i)));
        oa_enc_frame(&enc, in, bits);
        oa_bits_to_bytes(bits, packed);
        packed[17] |= 1;
        CHECK(oaf_decode(a, out, packed) == -1);
        packed[17] &= 128;
        CHECK(oaf_decode(a, out, packed) == 480);
        CHECK(oaf_decode_float(b, f, packed) == 480);
        for (int j = 0; j < 480; ++j) {
            CHECK(isfinite(f[j]));
            if (!m && j < 160) CHECK(f[j] == 0);
            CHECK(out[j] == fminf(32767, fmaxf(-32768, roundf(f[j] * 32768))));
            energy += f[j] * f[j];
        }
        if (!m) {
            memcpy(first, packed, sizeof(first));
            memcpy(expected, out, sizeof(out));
        }
    }
    CHECK(energy > .001);
    CHECK(oaf_flush(a, out) == 160);
    CHECK(oaf_flush_float(b, f) == 160);
    CHECK(oaf_flush(a, out) == 0);
    for (int i = 0; i < 2; ++i) {
        CHECK(oaf_decode(a, out, first) == 480);
        CHECK(!memcmp(out, expected, sizeof(expected)));
        oaf_reset(a);
    }
    free(b);
    oaf_destroy(a);
    return 0;
}
