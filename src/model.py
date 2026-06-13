# Inputs mel spectogram: [batch_size, 1, 128, 313]
# and outputs raw logits with shape: [batch_size, 234]

import torch
import torch.nn as nn


class BirdCLEFBasicCNN(nn.Module):

    def __init__(self, num_classes: int = 234, dropout: float = 0.3):
        super().__init__()

        self.features = nn.Sequential(
            # Conv Block 1
            # Input:  [batch, 1, 128, 313]
            # Output: [batch, 16, 64, 156]
            nn.Conv2d(
                in_channels=1,
                out_channels=16,
                kernel_size=3,
                padding=1,
            ),
            nn.BatchNorm2d(16),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2),

            # Conv Block 2
            # Input:  [batch, 16, 64, 156]
            # Output: [batch, 32, 32, 78]

            nn.Conv2d(
                in_channels=16,
                out_channels=32,
                kernel_size=3,
                padding=1,
            ),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2),

            # Conv Block 3
            # Input:  [batch, 32, 32, 78]
            # Output: [batch, 64, 16, 39]

            nn.Conv2d(
                in_channels=32,
                out_channels=64,
                kernel_size=3,
                padding=1,
            ),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2),

            # Conv Block 4
            # Input:  [batch, 64, 16, 39]
            # Output: [batch, 128, 8, 19]

            nn.Conv2d(
                in_channels=64,
                out_channels=128,
                kernel_size=3,
                padding=1,
            ),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2),
        )

        # Converts [batch, 128, 8, 19] into [batch, 128, 1, 1]
        self.global_pool = nn.AdaptiveAvgPool2d((1, 1))

        # Final classifier:
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(p=dropout),
            nn.Linear(128, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Returns: logits: Raw output scores with shape [batch_size, num_classes]

        x = self.features(x)
        x = self.global_pool(x)
        logits = self.classifier(x)

        return logits


def build_model(num_classes: int = 234, dropout: float = 0.3) -> BirdCLEFBasicCNN:
    model = BirdCLEFBasicCNN(
        num_classes=num_classes,
        dropout=dropout,
    )

    return model