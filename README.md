# Sound to Keyboard

Acoustic keystroke classification from audio recordings using deep learning. This project is an implementation based on the research paper [*A Practical Deep Learning-Based Acoustic Side Channel Attack on Keyboards*](https://arxiv.org/abs/2308.01074) (Harrison et al., 2023), classifying individual keystrokes (`a`–`z`) from `.wav` recordings via log-mel spectrograms and a **CoAtNet** model.

## Architecture

The classifier uses **CoAtNet** (Convolution + Self-Attention, implemented in [`keysound/coatnet.py`](keysound/coatnet.py)) configured in [`keysound/model.py`](keysound/model.py) for `64×64` single-channel spectrograms:

* **Input:** `(1, 64, 64)` standardized log-mel spectrogram representing a `0.3 s` keystroke segment (sampled at `48 kHz`, `n_fft=1024`, `hop_length=227`, `n_mels=64`).
* **Backbone:** CoAtNet-0 style stage depths `[2, 2, 3, 5, 2]` and channel widths `[64, 96, 192, 384, 768]`, combining an initial convolutional stem + MBConv stage (`"C"`) with three relative self-attention Transformer stages (`"T", "T", "T"`).
* **Head:** Global average pooling followed by a linear classification layer over the target key classes (26 letters `a`–`z` by default).

## Training & Data Pipeline

1. **Keystroke Extraction ([`keysound/audio.py`](keysound/audio.py)):** Audio files are trimmed by `0.5 s` at both ends, segmented around detected onsets (`librosa.onset.onset_detect`) into `0.3 s` windows, and RMS-normalized.
2. **On-the-fly Augmentation ([`keysound/dataset.py`](keysound/dataset.py)):** During training, waveforms undergo random time-shifting (±10% of the window), and computed spectrograms receive random frequency masking (up to 2 mel bands) every epoch.
3. **Optimization ([`train.py`](train.py)):**
   * 80/20 train/test split, batch size `16`, `CrossEntropyLoss`
   * `AdamW` optimizer (`lr=5e-4`, `weight_decay=0.1`) with `CosineAnnealingLR` (`T_max=300`)
   * Trained for `500` epochs by default (evaluating every 20 epochs and saving the checkpoint with the highest test accuracy; supports Apple Silicon `mps` and `cpu`).

## Usage

### Train a model

Place per-key `.wav` recordings in `data_exploration/data/` (e.g., `a.wav`, `b.wav`, ...) and run:

```bash
python train.py --data data_exploration/data --epochs 500 --out data_exploration/best_coatnet.pth
```

### Detect keystrokes in a recording

```bash
python detect_sound.py recording.wav --weights data_exploration/best_coatnet.pth
```

This outputs each detected keystroke timestamp, predicted key, confidence score, and the reconstructed character sequence.

## Project Structure

```text
├── keysound/
│   ├── audio.py      # Onset detection, 0.3s segmentation, log-mel spectrograms, augmentations
│   ├── coatnet.py    # CoAtNet architecture
│   ├── dataset.py    # Dataset loading and on-the-fly spectrogram generation
│   └── model.py      # Model builder, checkpoint save/load, device selection
├── train.py          # Training and evaluation CLI
├── detect_sound.py   # Keystroke inference CLI
└── data_exploration/ # Exploratory notebook, raw audio data, and saved weights
```
