from pathlib import Path

import librosa
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from src.config import (
    DATA_DIR,
    SAMPLE_RATE,
    CLIP_SECONDS,
    CLIP_SAMPLES,
    N_MELS,
)

from src.labels import load_class_names, create_label_maps


class SoundscapeDataset(Dataset):

    def __init__(
        self,
        labels_csv_path: Path = DATA_DIR / "train_soundscapes_labels.csv",
        soundscapes_dir: Path = DATA_DIR / "train_soundscapes",
        sample_submission_path: Path = DATA_DIR / "sample_submission.csv",
    ):
        self.labels_csv_path = Path(labels_csv_path)
        self.soundscapes_dir = Path(soundscapes_dir)
        self.sample_submission_path = Path(sample_submission_path)

        self.df = pd.read_csv(self.labels_csv_path)

        required_columns = {"filename", "start", "primary_label"}
        missing_columns = required_columns - set(self.df.columns)

        if missing_columns:
            raise ValueError(
                f"Missing required columns in {self.labels_csv_path}: "
                f"{sorted(missing_columns)}"
            )

        class_names = load_class_names(self.sample_submission_path)

        self.label_to_idx, self.idx_to_label = create_label_maps(class_names)
        self.num_classes = len(class_names)

        self.audio_cache = {}

    def __len__(self):
        return len(self.df)

    def _load_soundscape(self, filename):
        if filename in self.audio_cache:
            return self.audio_cache[filename]

        audio_path = self.soundscapes_dir / filename

        if not audio_path.exists():
            raise FileNotFoundError(f"Soundscape audio not found: {audio_path}")
        waveform, _ = librosa.load(
            audio_path,
            sr=SAMPLE_RATE,
            mono=True,
        )

        waveform = waveform.astype(np.float32)

        self.audio_cache[filename] = waveform

        return waveform

    def _time_to_seconds(self, value):
        if isinstance(value, str):
            parts = value.split(":")

            if len(parts) == 3:
                hours, minutes, seconds = parts
                return int(hours) * 3600 + int(minutes) * 60 + int(seconds)

            return float(value)

        return float(value)

    def _crop_or_pad(self, waveform, start_sample):
        end_sample = start_sample + CLIP_SAMPLES

        clip = waveform[start_sample:end_sample]

        if len(clip) < CLIP_SAMPLES:
            clip = np.pad(
                clip,
                (0, CLIP_SAMPLES - len(clip)),
                mode="constant",
            )

        return clip.astype(np.float32)

    def _waveform_to_logmel(self, waveform):
        mel = librosa.feature.melspectrogram(
            y=waveform,
            sr=SAMPLE_RATE,
            n_mels=N_MELS,
            n_fft=2048,
            hop_length=512,
            power=2.0,
        )

        logmel = librosa.power_to_db(
            mel,
            ref=np.max,
        )

        logmel = (logmel - logmel.mean()) / (logmel.std() + 1e-6)

        x = torch.tensor(
            logmel,
            dtype=torch.float32,
        )

        x = x.unsqueeze(0)

        return x

    def _encode_labels(self, labels):
        target = torch.zeros(
            self.num_classes,
            dtype=torch.float32,
        )

        if pd.isna(labels):
            return target

        if isinstance(labels, str):
            label_list = labels.replace(";", " ").split()
        else:
            label_list = list(labels)

        for label in label_list:
            if label in self.label_to_idx:
                target[self.label_to_idx[label]] = 1.0

        return target

    def __getitem__(self, idx):
        row = self.df.iloc[idx]

        filename = row["filename"]
        start_second = self._time_to_seconds(row["start"])
        start_sample = int(start_second * SAMPLE_RATE)

        waveform = self._load_soundscape(filename)

        clip = self._crop_or_pad(
            waveform=waveform,
            start_sample=start_sample,
        )

        x = self._waveform_to_logmel(clip)

        labels = row["primary_label"]
        y = self._encode_labels(labels)

        return x, y
