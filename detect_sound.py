"""Usage: python detect_sound.py recording.wav [--weights model.pth]"""

import argparse

import torch

from keysound.audio import load_keystrokes, to_spectrogram, to_tensor
from keysound.model import DEFAULT_WEIGHTS, get_device, load_model


def detect(path, weights=DEFAULT_WEIGHTS):
    """Returns a list of (time in seconds, key, confidence) for every keystroke in the file."""
    device = get_device()
    model, classes = load_model(weights, device)

    times, segs = load_keystrokes(path)
    if not segs:
        return []

    spectrograms = torch.stack([to_tensor(to_spectrogram(s)) for s in segs]).to(device)
    with torch.no_grad():
        probs = model(spectrograms).softmax(dim=1).cpu()

    results = []
    for t, p in zip(times, probs):
        i = p.argmax().item()
        results.append((t, classes[i], p[i].item()))
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("audio", help="path to a .wav file")
    parser.add_argument("--weights", default=DEFAULT_WEIGHTS)
    args = parser.parse_args()

    results = detect(args.audio, args.weights)
    for t, key, conf in results:
        print(f"{t:6.2f}s  {key}  {conf:.0%}")
    print("".join(key for _, key, _ in results))
