# 超参数配置
from pathlib import Path

ROOT_DIT=Path(__file__).parent.parent

RAW_DATA_DIR = ROOT_DIT /'data'/'raw'
PROCESSED_DATA_DIR = ROOT_DIT / 'data' /'processed'

MODELS_DIR = ROOT_DIT/'model'
LOG_DIR = ROOT_DIT/ 'logs'

#训练参数
SEG_LEN=128
BATCH_SIZE=64
EMBEDDING_DIM=64
HIDDEN_DIM=128
LEARNING_RATE=1e-3
EPOCHS=30