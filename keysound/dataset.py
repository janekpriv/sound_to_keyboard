from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from .audio import load_keystrokes, spec_mask, time_shift, to_spectrogram, to_tensor


def load_dataset(data_dir):
    X, labels = [], []
    for file in sorted(Path(data_dir).glob("*.wav")):
        key = file.stem.split()[0]  # "j 2.wav" -> "j"
        _, segs = load_keystrokes(file)  # times are not needed for training
        for seg in segs:
            X.append(seg)
            labels.append(key)
    return np.array(X), labels


class KeyStrokeDataset(Dataset):
    """Spectrograms are computed on the fly so augmentation differs every epoch."""

    def __init__(self, waveforms, labels, augment=False):
        self.waveforms = waveforms
        self.labels = labels
        self.augment = augment

    def __len__(self):
        return len(self.waveforms)

    def __getitem__(self, index):
        seg = self.waveforms[index].copy()
        if self.augment:
            seg = time_shift(seg)

        spec = to_spectrogram(seg)
        if self.augment:
            spec = spec_mask(spec)

        return to_tensor(spec), torch.tensor(self.labels[index], dtype=torch.long)
