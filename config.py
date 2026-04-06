# =============================================================================
# config.py  — CLEAN FINAL VERSION
# =============================================================================
# WHY THIS FILE EXISTS:
#   All modules (train.py, dataset.py, model, etc.) import settings from here.
#   Having one central config avoids "magic numbers" scattered across files.
#   Change a value here → it changes everywhere automatically.
# =============================================================================

from pathlib import Path

# Safe import of phonemap. If phonemap.py is missing, we fall back to 42
# (the CMU ARPAbet set has 39 phones + 3 special tokens = 42 total).
try:
    from phonemap import get_vocab_size
    _NUM_LABELS = get_vocab_size()
except ImportError:
    _NUM_LABELS = 42
    print("Warning: phonemap.py not found. Using default vocab size of 42.")


class Config:
    # -------------------------------------------------------------------------
    # BASE DIRECTORY
    # Change this ONE line to wherever your project lives on your machine.
    # All other paths are computed relative to this.
    # -------------------------------------------------------------------------
    # BASE_DIR = Path("/media/md-ashif-jamal/C Drive/workDM/mispronciation_detection_experimental_code")
    BASE_DIR = Path("D:\workDM\mispronciation_detection_experimental_code")
    def __init__(self):
        # --- PATHS -----------------------------------------------------------
        # Where the raw SpeechOcean762 data lives after extraction
        self.DATA_DIR            = self.BASE_DIR / "data"
        self.RAW_DATA_DIR        = self.DATA_DIR / "raw"

        # Where preprocessed .pt files are saved
        self.PROCESSED_DATA_DIR  = self.DATA_DIR / "processed"

        # Each audio clip becomes one .pt file saved here
        self.SAMPLES_DIR         = self.PROCESSED_DATA_DIR / "samples"

        # Saved model files
        self.MODEL_DIR           = self.BASE_DIR / "models"
        self.BEST_MODEL_DIR      = self.MODEL_DIR / "best"
        self.CHECKPOINT_DIR      = self.MODEL_DIR / "checkpoints"

        # Training logs and results
        self.RESULTS_DIR         = self.BASE_DIR / "results"
        self.TENSORBOARD_DIR     = self.BASE_DIR / "runs"

        # --- AUDIO PARAMETERS ------------------------------------------------
        # SpeechOcean762 is already 16 kHz, so no resampling needed.
        self.SAMPLE_RATE       = 16000        # Hz

        # Clips longer than 10 s are rare; we truncate to keep batches uniform.
        self.MAX_AUDIO_LENGTH  = 10.0         # seconds

        # Mel-filter bank dimension (standard for Conformer in the paper)
        self.FBANK_DIM         = 80

        # Pitch features: F0 value, voiced/unvoiced flag, voicing probability
        self.PITCH_DIM         = 3

        # How many samples between successive frames (10 ms at 16 kHz)
        self.HOP_LENGTH        = 160          # samples = 10 ms

        # FFT window size (25 ms at 16 kHz)
        self.WIN_LENGTH        = 400         # samples = 36.4 ms

        # --- MODEL PARAMETERS ------------------------------------------------
        # Conformer hidden dimension (paper uses 256 / 512; 384 is a good middle ground)
        self.HIDDEN_SIZE  = 384

        # Total phoneme classes (from phonemap.py)
        self.NUM_LABELS   = _NUM_LABELS
     
        self.MIS_NUM_CLASSES = 12
        # Feature dimension fed into the encoder: 80 FBank + 3 Pitch = 83
        self.INPUT_DIM    = self.FBANK_DIM + self.PITCH_DIM   # → 83

        # --- TRAINING PARAMETERS ---------------------------------------------
        # Fixed seed → reproducible shuffles and weight initialisations
        self.SEED                    = 42

        # How many samples the GPU/CPU processes at once
        self.BATCH_SIZE              = 4     # Start small; increase if you have GPU RAM
        self.EVAL_BATCH_SIZE         = 4

        # Total passes over the training data
        self.NUM_EPOCHS              = 30

        # Step size for the AdamW optimiser
        self.LEARNING_RATE           = 1e-4

        # L2 regularisation — prevents weights from growing too large
        self.WEIGHT_DECAY            = 1e-5

        # Gradient clipping — stops exploding gradients during back-prop
        self.MAX_GRAD_NORM           = 5.0

        # Stop training early if val_loss doesn't improve for this many epochs
        self.EARLY_STOPPING_PATIENCE = 7

        # CTC + Attention decoder loss weights (from the paper, Eq. 2)
        # total_loss = ctc_w * L_ctc + mis_w * L_mis_ctc + (1-ctc_w-mis_w) * L_att
        self.CTC_WEIGHT              = 0.3
        self.MIS_CTC_WEIGHT          = 0.2

        # --- HARDWARE --------------------------------------------------------
        # "cuda" uses the GPU if available; Trainer auto-falls back to "cpu"
        self.DEVICE      = "cuda"

        # Keep 0 on Windows to avoid multiprocessing pickle errors
        self.NUM_WORKERS = 0

        # Pin memory speeds up CPU→GPU transfers; only useful when DEVICE=="cuda"
        self.PIN_MEMORY  = False

    def create_directories(self):
        """Create every directory the project needs. Safe to call multiple times."""
        dirs = [
            self.PROCESSED_DATA_DIR,
            self.SAMPLES_DIR,
            self.MODEL_DIR,
            self.BEST_MODEL_DIR,
            self.CHECKPOINT_DIR,
            self.RESULTS_DIR,
            self.TENSORBOARD_DIR,
        ]
        for d in dirs:
            d.mkdir(parents=True, exist_ok=True)
        print("✓ All directories created.")
