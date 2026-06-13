# This file connects: train.csv metadata, audio loading, mel spectrogram preprocessing, label vector creation

# Each dataset item returns:
 #   x = mel spectrogram tensor
#    y = 234-length target vector


import torch
from torch.utils.data import Dataset
import pandas as pd

from src.audio_utils import load_5_second_clip
from src.spectrogram import waveform_to_mel_input
from src.labels import load_class_names, create_label_maps, make_target_vector
from src.config import TRAIN_CSV, TRAIN_AUDIO_DIR


class TrainAudioDataset(Dataset):

    # Each sample:
    # input: 5-second mel spectrogram
    # target: 234-length vector using primary_label

    def __init__(self, train_csv_path=TRAIN_CSV, audio_dir=TRAIN_AUDIO_DIR):
        self.train_df = pd.read_csv(train_csv_path)
        self.audio_dir = audio_dir

        self.class_names = load_class_names()
        self.label_to_idx, self.idx_to_label = create_label_maps(self.class_names)

    def __len__(self):
        # Return the number of training examples
        return len(self.train_df)

    def __getitem__(self, idx):
        # Returns:
        #    x: torch tensor with shape [1, 128, time_frames]
        #    y: torch tensor with shape [234] 

        row = self.train_df.iloc[idx]

        filename = row["filename"]
        primary_label = row["primary_label"]

        audio_path = self.audio_dir / filename

        clip, sample_rate = load_5_second_clip(audio_path)

        mel_spec = waveform_to_mel_input(clip, sample_rate=sample_rate)

        target = make_target_vector([primary_label], self.label_to_idx)

        # Convert numpy arrays to PyTorch tensors
        x = torch.tensor(mel_spec, dtype=torch.float32)
        y = torch.tensor(target, dtype=torch.float32)
        x = x.unsqueeze(0)

        return x, y