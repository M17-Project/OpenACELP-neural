# Opus FARGAN runtime

These files come from [Xiph Opus](https://github.com/xiph/opus/tree/503d81b138d76621aae4b12786e90de48aa8db3a).
See [COPYING](COPYING) and [UPSTREAM_COMMIT](UPSTREAM_COMMIT).

The standalone build follows the [M17 Codec2-mod-neural integration](https://github.com/M17-Project/Codec2-mod-neural/tree/d459f8c5afd8d66dd91f2287503540eac9dde288/third_party/opus).
The constants in `dnn/fargan_defs.h` come from that integration. The FARGAN sources use
this small header in place of headers for frequency analysis, pitch and PLC.
The neural network source uses it for the unused PLC and DRED buffer sizes.
The vector kernels are from the pinned Opus tree.

OpenACELP adds `fargan_prime` to fargan.c and fargan.h. At the start of
a call it repeats the first conditioning row twice and keeps the signal
network at its zero initial state. This matches the held-out synthesis
path. The standard Opus continuation routine takes preceding audio instead.
