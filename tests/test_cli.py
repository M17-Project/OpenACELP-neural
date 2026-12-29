"""No external packages or speech recordings required."""
import math
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import wave


def run(*cmd, success=True):
    result = subprocess.run(cmd, check=False)
    if (result.returncode == 0) != success:
        raise RuntimeError(f'Unexpected return code {result.returncode} from {cmd}')


with tempfile.TemporaryDirectory() as tmp:
    encoder, decoder = sys.argv[1:]
    raw, bits, wav = [Path(tmp)/name for name in ('in.raw', 'call.bin', 'out.wav')]
    samples = [round(6000*math.sin(2*math.pi*220*i/8000)) for i in range(2400)]
    raw.write_bytes(struct.pack('=2400h', *samples))
    run(encoder, '-p', raw, bits)
    good = bits.read_bytes()
    assert len(good) == 180
    run(decoder, bits, wav, '-b')
    with wave.open(str(wav)) as f:
        assert (f.getnframes(), f.getframerate(), f.getsampwidth(), f.getnchannels()) == (4800,16000,2,1)
        assert any(f.readframes(4800))
    original = wav.read_bytes()
    run(decoder, bits, wav, success=False)
    assert wav.read_bytes() == original
    for bad in (b'', good[:-1], good[:-1]+b'\x01'):
        bits.write_bytes(bad)
        output = Path(tmp)/'invalid.wav'
        run(decoder, bits, output, success=False)
        assert not output.exists()
