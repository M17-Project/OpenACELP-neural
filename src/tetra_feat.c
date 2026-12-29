// SPDX-License-Identifier: GPL-3.0-or-later
#include "tetra_feat.h"
#include "oa_dsp.h"
#include "oa_xdec.h"
#include <math.h>
#include <string.h>

void tetra_init(tetra_state *s) {
    memset(s, 0, sizeof(*s));
    oa_dec_init(&s->dec, &oa_tables_tetra);
}

void tetra_frame(tetra_state *s, const uint8_t packed[18], float rows[3][36], int16_t pcm[240]) {
    uint8_t bits[137];
    int16_t prev[10], q[4][10], hist[400];
    memcpy(prev, s->dec.q_prev, sizeof(prev));
    oa_bytes_to_bits(packed, bits);
    oa_dec_frame(&s->dec, bits, 0, pcm);
    oa_lsp_interp(prev, s->dec.q_prev, q);
    memcpy(hist, s->tail, sizeof(s->tail));
    memcpy(hist+160, pcm, 240*sizeof(*pcm));
    memcpy(s->tail, pcm+80, sizeof(s->tail));
    float lags[4];
    int tmin = 20;
    for (int j=0; j<4; j++) {
        int t, frac;
        oa_pitch_decode(s->dec.last.sub[j].pitch, j, tmin, &t, &frac);
        if (!j) tmin = oa_pitch_tmin(t);
        lags[j] = t + frac/3.f;
    }
    for (int r=0; r<3; r++) {
        float *f = rows[r];
        memset(f, 0, 36*sizeof(*f));
        // A 10 ms row overlaps two 7.5 ms ACELP subframes by 60/20, 40/40 or 20/60.
        int n = 60-20*r;
        int16_t qi[10], a[11];
        for (int i=0; i<10; i++) {
            qi[i] = (n*q[r][i]+(80-n)*q[r+1][i])/80;
            f[1+i] = 4.f*(acosf(qi[i]/32768.f)-(i+1)*3.14159265358979323846f/11.f);
        }
        oa_xlsp_to_a(qi,a);
        for (int m=1; m<=6; m++) {
            double c = -a[m]/4096.;
            for (int k=1; k<m; k++) c -= (double)k/m*f[11+k]*a[m-k]/4096.;
            f[11+m] = (float)c;
        }
        // Select one actual lag, never an average between two different harmonics.
        const int16_t *x = hist+160+r*80;
        double e = 0, best = -2, corr = 0;
        float lag = lags[r];
        for (int i=0;i<80;i++) e += (double)x[i]*x[i];
        for (int j=r; j<=r+1; j++) {
            int p = (int)floorf(lags[j]);
            double b = lags[j]-p, xy=0, yy=0;
            for (int i=0;i<80;i++) {
                double y = x[i-p]*(1-b)+x[i-p-1]*b;
                xy += x[i]*y;
                yy += y*y;
            }
            double rho = xy/sqrt((e+80.)*(yy+80.));
            double score = rho + .1*(j==r ? n : 80-n)/80.;
            if (score>best) { best=score; corr=rho; lag=lags[j]; }
        }
        // Center log RMS near -30 dBFS. Never use the original speech to condition the model.
        f[0] = 2*sqrtf(18.f)*log10f(fmaxf(1.f,sqrtf(e/80.))/(32768.f*.03f));
        f[11] = (e>80*64 && corr>.45);
        f[18] = log2f(256.f/fminf(254.f,fmaxf(32.f,2*lag)))-1.5f;
        f[19] = (float)corr-.5f;
    }
}

void tetra_replay(size_t frames, const uint8_t *packed, float *rows, int16_t *decoded) {
    tetra_state s;
    tetra_init(&s);
    for (size_t i=0; i<frames; ++i)
        tetra_frame(&s, packed+i*18, (float (*)[36])(rows+108*i), decoded+i*240);
}

void tetra_batch(size_t frames, const int16_t *input, uint8_t *packed, float *rows, int16_t *decoded) {
    oa_enc_t enc;
    oa_enc_init(&enc,&oa_tables_tetra);
    uint8_t bits[137];
    for (size_t i=0; i<frames; i++) {
        oa_enc_frame(&enc,input+240*i,bits);
        oa_bits_to_bytes(bits,packed+i*18);
    }
    tetra_replay(frames,packed,rows,decoded);
}
