// SPDX-License-Identifier: GPL-3.0-or-later
#include "tetra_feat.h"
#include <stdio.h>

int main(int argc, char **argv)
{
    if (argc != 2) return 1;
    FILE *in = fopen(argv[1], "rb");
    if (!in) return 1;
    tetra_state st;
    tetra_init(&st);
    uint8_t packed[OA_FRAME_BYTES];
    float rows[3][36];
    int16_t pcm[OA_FRAME_SAMPLES];
    size_t n;
    while ((n = fread(packed, 1, sizeof(packed), in))) {
        if (n != sizeof(packed) || (packed[17] & 127)) return 1;
        tetra_frame(&st, packed, rows, pcm);
        if (fwrite(rows, 1, sizeof(rows), stdout) != sizeof(rows)) return 1;
    }
    return ferror(in) || fclose(in) || fflush(stdout);
}
