import librosa
import numpy as np
import torch

SR = 48000
WINDOW = int(0.3 * SR)  # one keystroke = 0.3 s


def load_keystrokes(path, trim=0.5):
    """Find keystrokes in a recording. Returns (onset times in seconds, waveform segments)."""
    y, _ = librosa.load(path, sr=SR, mono=True)
    offset = int(trim * SR)
    y = y[offset: len(y) - offset]

    times, segs = [], []
    for p in librosa.onset.onset_detect(y=y, sr=SR, units="samples", wait=50):
        seg = y[p: p + WINDOW]
        if len(seg) != WINDOW:
            continue
        times.append((p + offset) / SR)
        segs.append(seg / (np.sqrt(np.mean(seg ** 2)) + 1e-9))
    return times, segs


def to_spectrogram(seg):
    """Waveform segment -> log-mel spectrogram (64x64)."""
    S = librosa.feature.melspectrogram(y=seg, sr=SR, n_fft=1024, hop_length=227, n_mels=64)
    return librosa.power_to_db(S, ref=np.max)


def to_tensor(spec):
    """Standardised spectrogram as a (1, 64, 64) tensor."""
    spec = (spec - spec.mean()) / (spec.std() + 1e-9)
    return torch.tensor(spec, dtype=torch.float32).unsqueeze(0)


def time_shift(seg):
    shift = np.random.randint(-int(len(seg) * 0.1), int(len(seg) * 0.1))
    return np.roll(seg, shift)


def spec_mask(spec):
    s = spec.copy()
    f = np.random.randint(0, 3)
    f0 = np.random.randint(0, s.shape[0] - f)
    s[f0: f0 + f, :] = s.min()
    return s
