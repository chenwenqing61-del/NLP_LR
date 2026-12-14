from pathlib import Path
ROOT_DIR = Path(__file__).parent.parent

RAW_DATA_DIR = ROOT_DIR / 'data' / 'row'
PROCESSED_DATA_DIR = ROOT_DIR /'data'/'processed'

MODELS_DIR = ROOT_DIR / 'models'

LOG_DIR = ROOT_DIR / 'logs'

SEQ_LEN = 5
BATCH_SIZE = 64
EMBEDDING_DIM = 64
HIDDEN_SIZE = 128
LEARNING_RATE = 1e-3
EPOCHS = 30
