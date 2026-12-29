# OpenACELP-neural

A 16 kHz neural speech decoder for TETRA full-rate voice frames. It accepts
the same 137 bits per 30 ms as the standard OpenACELP decoder. The transmitter
and the on-air format stay unchanged.

[Listen to six voices](https://tetra-listening-room.mail169829.chatgpt.site/) ·
[Model details](model/MODEL.txt) · [Training recipe](training/README.md)

## How it works

```mermaid
flowchart TD
    A["TETRA voice frame<br/>137 bits every 30 ms"] --> B["OpenACELP decoder"]
    B --> C["Standard audio<br/>240 samples at 8 kHz"]
    B --> D["Decoded LSPs and pitch lags"]
    C --> E["Energy and pitch correlation"]
    D --> F["Three 10 ms rows<br/>20 features per row"]
    E --> F
    F --> G["FARGAN synthesis"]
    G --> H["Neural audio<br/>480 samples at 16 kHz"]
```

OpenACELP supplies the decoded parameters and narrowband waveform. The
feature extractor maps four 7.5 ms subframes to three 10 ms rows and
selects a pitch lag for each row. FARGAN generates the waveform from those
features. It receives no clean speech or extra data from the transmitter.

## The model

The library includes the **final adversarial generator** at step 43,650,
trained for 400 regression epochs and 50 adversarial epochs on 100.59 hours
of LibriSpeech English read speech. The 817,525-parameter [FARGAN](https://arxiv.org/abs/2405.21069)
network comes from Xiph Opus. The C weights are compiled into the library.

The listening room compares the PyTorch generator, its regression baseline,
standard OpenACELP and the clean reference. Try the blind test with level
matching on. The six excerpts come from dev-clean and contain no packet
loss. They are a listening check, not a radio-channel benchmark.

## Building

A C17 compiler and CMake 3.16 or later are sufficient. Both codecs and the
weights are included. Building and decoding require no Python, GPU or downloads.

```sh
git clone git@github.com:M17-Project/OpenACELP-neural.git
cd OpenACELP-neural
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel
(cd build && ctest --output-on-failure)
```

| CMake option | Default | Purpose |
|---|---|---|
| `OAF_AVX2` | OFF | Require AVX2 and FMA on x86-64 for faster inference |
| `OAF_TOOLS` | ON | Build the standard encoder and both decoders |
| `OAF_TESTS` | ON | Build the stream test and feature dumper. Python 3 enables the CLI test |
| `OAF_TRAINING` | OFF | Build libtetra.so for data preparation on Linux |
| `OPENACELP_DIR` | third_party/openacelp | Select a compatible OpenACELP source tree |

## Trying it

Use SoX to prepare 8 kHz signed 16-bit mono PCM. The encoder reads whole
240-sample blocks. The last partial block is discarded.

```sh
sox speech.wav -r 8000 -c 1 -t raw -e signed-integer -b 16 speech.raw
build/oa_encode -p speech.raw speech.bin
build/oaf_decode speech.bin neural.wav -b
build/oa_decode -p speech.bin standard.raw
sox -r 8000 -c 1 -t raw -e signed-integer -b 16 standard.raw standard.wav
```

The neural tool writes a new 16 kHz WAV file, compensating for the neural
lookahead. `-b` reports CPU time per frame. Use a fresh output filename.
The input is one call, packed MSB first in 18 bytes per frame with seven
zero padding bits. Strip radio headers and channel coding first. There is
no bad-frame flag in this format. The neural API assumes good frames.

## Using it in an application

Link the CMake target `oafargan` and include [oafargan.h](include/oafargan.h).
Each decoder owns its state. Keep it across frames and reset it per call.

```c
#include "oafargan.h"

int decode_call(const uint8_t *frames, size_t count,
                void (*play)(const int16_t *, size_t))
{
    oaf_decoder *dec = oaf_create();
    if (!dec) return -1;
    int16_t pcm[OAF_SAMPLES_PER_FRAME];
    for (size_t i = 0; i < count; ++i) {
        int n = oaf_decode(dec, pcm, frames + i * OAF_FRAME_BYTES);
        if (n < 0) { oaf_destroy(dec); return -1; }
        play(pcm, n);
    }
    int n = oaf_flush(dec, pcm);
    if (n > 0) play(pcm, n);
    oaf_destroy(dec);
    return 0;
}
```

Each call to `oaf_decode` emits 480 samples. The stream starts with 160
silent samples for 10 ms of lookahead. `oaf_flush` returns the last 160
samples and resets the decoder. For a file, drop the leading 160 samples
as the CLI does. The encoder's own 5 ms delay is separate.
Use `oaf_reset` to discard pending audio. Float output and caller-owned
storage are available through the same header.

## Checking the decoder

CTest covers reset, flushing, invalid padding, float and integer output,
and a packed encoder-to-WAV round trip. For a comparison with the training
model, see [Testing against PyTorch](training/README.md#testing-against-pytorch).

On the six listening-room excerpts the portable and AVX2 builds both
reproduced the stored feature rows byte for byte. After compensating for
delay, the audio had zero sample lag against the PyTorch renders. Mean log
spectral distance per excerpt ranged from 0.15 to 0.29 dB. The waveforms
differ slightly because the autoregressive synthesizer accumulates rounding
differences.

On one AMD Ryzen 5 7640U core with GCC 16.2, the portable build took
0.84–0.87 ms and AVX2 took 0.51–0.53 ms of CPU time per 30 ms frame in
a six-clip test. These are measurements on one machine.

## Repository layout

| Path | Contents |
|---|---|
| [include](include) | Public C API |
| [src](src) | Streaming decoder and TETRA feature mapping |
| [model](model) | Generated C weights, model provenance and checksums |
| [third_party](third_party) | OpenACELP and the Opus FARGAN runtime |
| [tools](tools) | Packed frame to WAV decoder |
| [tests](tests) | API tests, CLI test and Python comparison |
| [training](training) | Corpus preparation, CUDA training, evaluation and weight export |

## License and credits

OpenACELP and the integration use [GPL-3.0-or-later](LICENSE).
The Xiph.Org Foundation and contributors supply FARGAN and the neural
runtime under the [Opus license](third_party/opus/COPYING).
The repository layout and standalone Opus integration follow
[M17-Project/Codec2-mod-neural](https://github.com/M17-Project/Codec2-mod-neural).
See the [LibriSpeech attribution](training/ATTRIBUTION.txt) for the training
and evaluation corpus.
