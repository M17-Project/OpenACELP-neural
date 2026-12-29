// SPDX-License-Identifier: GPL-3.0-or-later
#include <stdio.h>
#include <string.h>
#include <time.h>
#include "oafargan.h"

static void le16(FILE *f, unsigned x)
{
    fputc(x & 255, f);
    fputc((x >> 8) & 255, f);
}

static void le32(FILE *f, uint32_t x)
{
    le16(f, x);
    le16(f, x >> 16);
}

static void header(FILE *f, uint32_t bytes)
{
    fwrite("RIFF", 1, 4, f);
    le32(f, bytes + 36);
    fwrite("WAVEfmt ", 1, 8, f);
    le32(f, 16);
    le16(f, 1);
    le16(f, 1);
    le32(f, OAF_SAMPLE_RATE);
    le32(f, OAF_SAMPLE_RATE * 2);
    le16(f, 2);
    le16(f, 16);
    fwrite("data", 1, 4, f);
    le32(f, bytes);
}

static int decode(FILE *in, FILE *out, oaf_decoder *dec, int bench)
{
    uint8_t bits[OAF_FRAME_BYTES];
    int16_t pcm[OAF_SAMPLES_PER_FRAME];
    uint32_t frames = 0;
    clock_t ticks = 0;
    header(out, 0);
    for (;;) {
        size_t n = fread(bits, 1, sizeof(bits), in);
        if (!n && feof(in) && !ferror(in)) break;
        if (n != sizeof(bits) || (bits[17] & 127)) {
            fprintf(stderr, "Invalid or incomplete frame %u\n", frames + 1);
            return 1;
        }
        if (frames >= (UINT32_MAX - 36) / (OAF_SAMPLES_PER_FRAME * 2)) {
            fprintf(stderr, "Input exceeds the RIFF size limit\n");
            return 1;
        }
        clock_t start = bench ? clock() : 0;
        if (oaf_decode(dec, pcm, bits) != OAF_SAMPLES_PER_FRAME) return 1;
        if (bench) ticks += clock() - start;
        for (int i = frames ? 0 : OAF_DELAY; i < OAF_SAMPLES_PER_FRAME; ++i)
            le16(out, pcm[i]);
        if (ferror(out)) return 1;
        ++frames;
    }
    if (!frames) {
        fprintf(stderr, "No voice frames\n");
        return 1;
    }
    int tail = oaf_flush(dec, pcm);
    for (int i = 0; i < tail; ++i) le16(out, pcm[i]);
    if (tail != OAF_DELAY || ferror(out) || fseek(out, 0, SEEK_SET)) return 1;
    header(out, frames * OAF_SAMPLES_PER_FRAME * 2);
    if (bench)
        fprintf(stderr, "%u frames, %.3f ms CPU per 30 ms frame\n", frames,
                1000. * ticks / CLOCKS_PER_SEC / frames);
    return ferror(out) != 0;
}

int main(int argc, char **argv)
{
    if (argc != 3 && !(argc == 4 && !strcmp(argv[3], "-b"))) {
        fprintf(stderr, "Usage: %s packed.bin output.wav [-b]\n", argv[0]);
        return 1;
    }
    FILE *in = fopen(argv[1], "rb");
    if (!in) { perror(argv[1]); return 1; }
    FILE *out = fopen(argv[2], "wbx");
    if (!out) { perror(argv[2]); fclose(in); return 1; }
    oaf_decoder *dec = oaf_create();
    int failed = !dec || decode(in, out, dec, argc == 4);
    oaf_destroy(dec);
    fclose(in);
    if (fclose(out)) failed = 1;
    if (failed) remove(argv[2]);
    return failed;
}
