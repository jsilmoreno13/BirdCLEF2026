# Stores paths and common audio/model settings to avoid rewriting them everywhere in the code. 
# I will also be able tro adjust paramters in one place if I want to experiment with different settings.


from pathlib import Path

# Project paths
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data" / "birdclef-2026"

TRAIN_CSV = DATA_DIR / "train.csv"
TAXONOMY_CSV = DATA_DIR / "taxonomy.csv"
SAMPLE_SUBMISSION_CSV = DATA_DIR / "sample_submission.csv"
TRAIN_SOUNDSCAPE_LABELS_CSV = DATA_DIR / "train_soundscapes_labels.csv"

TRAIN_AUDIO_DIR = DATA_DIR / "train_audio"
TRAIN_SOUNDSCAPES_DIR = DATA_DIR / "train_soundscapes"
TEST_SOUNDSCAPES_DIR = DATA_DIR / "test_soundscapes"

# Audio settings
SAMPLE_RATE = 32000
CLIP_SECONDS = 5
CLIP_SAMPLES = SAMPLE_RATE * CLIP_SECONDS

# Spectrogram settings
N_MELS = 128
N_FFT = 2048
HOP_LENGTH = 512

# Model/output settings
NUM_CLASSES = 234