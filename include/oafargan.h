// SPDX-License-Identifier: GPL-3.0-or-later
#ifndef OAFARGAN_H
#define OAFARGAN_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define OAF_SAMPLE_RATE 16000
#define OAF_FRAME_BYTES 18
#define OAF_SAMPLES_PER_FRAME 480
#define OAF_DELAY 160

typedef struct oaf_decoder oaf_decoder;

/* One decoder per call. Either create/destroy, or provide oaf_size() bytes
 * aligned for max_align_t and call oaf_init() on that storage. */
size_t oaf_size(void);
void oaf_init(oaf_decoder *dec);
oaf_decoder *oaf_create(void);
void oaf_destroy(oaf_decoder *dec);
void oaf_reset(oaf_decoder *dec);

/* Consume one 137-bit frame, MSB first. Returns 480 samples, including
 * 160 silent samples on the first frame, or -1 on invalid padding without
 * advancing the state. Float audio is normalized to 1.0 full scale. */
int oaf_decode(oaf_decoder *dec, int16_t *pcm, const uint8_t *packed);
int oaf_decode_float(oaf_decoder *dec, float *pcm, const uint8_t *packed);

/* Emit the last 160 samples and reset. Returns 0 on an empty call. */
int oaf_flush(oaf_decoder *dec, int16_t *pcm);
int oaf_flush_float(oaf_decoder *dec, float *pcm);

#ifdef __cplusplus
}
#endif
#endif
