"""
augment.py - audio degradations for stage 4 (robustness).

Two uses:
  * ATTACKS: fixed degradations applied to *test* clips (what a fake might go through
    before it reaches a detector: background noise, MP3 compression, a phone line).
  * random_augment: random degradations applied to *training* clips (data augmentation).

All functions take and return float32 mono audio at 16 kHz with the same length.
"""
import os
import subprocess
import tempfile

import numpy as np
from scipy.signal import resample_poly

SR = 16000


def _same_len(y, n):
    y = np.asarray(y, dtype=np.float32)
    return y[:n] if len(y) >= n else np.pad(y, (0, n - len(y)))


def add_noise(y, snr_db, rng, kind="white"):
    """Additive white or pink noise at a given signal-to-noise ratio (dB)."""
    n = len(y)
    if kind == "pink":
        spec = rng.standard_normal(n // 2 + 1) + 1j * rng.standard_normal(n // 2 + 1)
        f = np.arange(n // 2 + 1, dtype=float)
        f[0] = 1.0
        noise = np.fft.irfft(spec / np.sqrt(f), n=n)
    else:
        noise = rng.standard_normal(n)
    p_sig = np.mean(y.astype(float) ** 2)
    p_noise = np.mean(noise ** 2)
    if p_sig < 1e-12 or p_noise < 1e-12:
        return y.astype(np.float32)
    noise *= np.sqrt(p_sig / (p_noise * 10 ** (snr_db / 10)))
    return (y + noise).astype(np.float32)


def mp3(y, kbps=32):
    """Encode to MP3 and decode back with ffmpeg (lossy compression)."""
    import soundfile as sf
    with tempfile.TemporaryDirectory() as td:
        src, enc, dec = (os.path.join(td, f) for f in ("in.wav", "x.mp3", "out.wav"))
        sf.write(src, y, SR, subtype="PCM_16")
        q = ["-hide_banner", "-loglevel", "error", "-y"]
        subprocess.run(["ffmpeg", *q, "-i", src, "-codec:a", "libmp3lame", "-b:a", f"{kbps}k", enc], check=True)
        subprocess.run(["ffmpeg", *q, "-i", enc, "-ar", str(SR), "-ac", "1", dec], check=True)
        out, _ = sf.read(dec, dtype="float32")
    return _same_len(out, len(y))


def telephone(y):
    """Narrowband phone line: down to 8 kHz and back up (nothing above 4 kHz survives)."""
    return _same_len(resample_poly(resample_poly(y, 1, 2), 2, 1), len(y))


def gain(y, db):
    return np.clip(y * 10 ** (db / 20), -1, 1).astype(np.float32)


# Fixed test-time degradations. rng only matters for the noise.
ATTACKS = {
    "noise_20dB": lambda y, rng: add_noise(y, 20, rng),
    "noise_10dB": lambda y, rng: add_noise(y, 10, rng),
    "mp3_32k": lambda y, rng: mp3(y, 32),
    "telephone": lambda y, rng: telephone(y),
}


def random_augment(y, rng):
    """One random training degradation (sometimes two), drawn independently of the test attacks'
    exact settings: noise at 5-30 dB (white or pink), MP3 at 24/48/64 kb/s, phone band, gain."""
    def one(y):
        k = rng.integers(4)
        if k == 0:
            return add_noise(y, rng.uniform(5, 30), rng, kind=rng.choice(["white", "pink"]))
        if k == 1:
            return mp3(y, int(rng.choice([24, 48, 64])))
        if k == 2:
            return telephone(y)
        return gain(y, rng.uniform(-10, 6))
    y = one(y)
    if rng.random() < 0.3:
        y = one(y)
    return y
