"""
Audio loading and clipping utilities.
This file handles raw audio before it becomes a spectrogram.
"""

import numpy as np
import librosa

from src.config import SAMPLE_RATE, CLIP_SAMPLES


def load_audio(audio_path, sample_rate=SAMPLE_RATE):
    waveform, sr = librosa.load(audio_path, sr=sample_rate, mono=True)
    return waveform, sr


def crop_or_pad_audio(waveform, target_samples=CLIP_SAMPLES):
    # Make waveform exactly target_samples long.

    # If too long: crop
    #If too short: pad with zeros
    current_samples = len(waveform)

    if current_samples > target_samples:
        return waveform[:target_samples]

    if current_samples < target_samples:
        padding_needed = target_samples - current_samples
        return np.pad(waveform, (0, padding_needed), mode="constant")

    return waveform


def load_5_second_clip(audio_path):
    waveform, sample_rate = load_audio(audio_path)
    clip = crop_or_pad_audio(waveform)
    return clip, sample_rate