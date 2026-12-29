# OpenACELP

This is the GPL-3.0-or-later OpenACELP source snapshot used to prepare the
TETRA training data. It includes the fixed-point codec, its TETRA tables,
and the two raw PCM command-line tools. See [LICENSE](LICENSE).

The neural feature extractor uses the internal pitch decoder and LSP
interpolation routines as well as the public frame API. When substituting
a different checkout, compare the emitted feature rows with the original
ones before using the trained model.
