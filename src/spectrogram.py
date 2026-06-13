import numpy as np
import librosa

from src.config import SAMPLE_RATE, N_MELS, N_FFT, HOP_LENGTH


def make_mel_spectrogram(
    waveform,
    sample_rate=SAMPLE_RATE,
    n_mels=N_MELS,
    n_fft=N_FFT,
    hop_length=HOP_LENGTH,
):
    # Convert a waveform into a log-mel spectrogram.

    mel_spec = librosa.feature.melspectrogram(
        y=waveform,
        sr=sample_rate,
        n_mels=n_mels,
        n_fft=n_fft,
        hop_length=hop_length,
        power=2.0,
    )

    log_mel_spec = librosa.power_to_db(mel_spec, ref=np.max)

    return log_mel_spec


def normalize_spectrogram(spec):
    mean = spec.mean()
    std = spec.std()

    if std == 0:
        return spec - mean

    return (spec - mean) / std


def waveform_to_mel_input(waveform, sample_rate=SAMPLE_RATE):
    # Returns normalized_spec: 2D numpy array
    spec = make_mel_spectrogram(waveform, sample_rate=sample_rate)
    normalized_spec = normalize_spectrogram(spec)

    return normalized_spec