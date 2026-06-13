# BirdCLEF+ 2026 Mel-Spectrogram CNN

This project will build a beginner-readable PyTorch CNN pipeline for the Kaggle BirdCLEF+ 2026 competition. The planned model will classify 5-second bird audio clips by converting them into mel spectrograms and predicting 234 class probabilities.

## Planned Workflow

1. Explore the dataset metadata and labels.
2. Build audio loading and mel spectrogram preprocessing.
3. Implement a baseline CNN from scratch.
4. Train on `train_audio`.
5. Validate on labeled `train_soundscapes`.
6. Generate Kaggle submissions.
7. Fine-tune on soundscape data.
8. Try simple ensembling.

The dataset is expected at `data/birdclef-2026`. Data files, audio files, model weights, and submissions should stay out of Git unless explicitly requested.
