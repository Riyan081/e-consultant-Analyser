"""
Configuration settings for eConsultation Analyzer
"""
import os
from pathlib import Path

# Base directories
BASE_DIR = Path(__file__).parent.parent
DATA_DIR = BASE_DIR / "data"
OUTPUT_DIR = BASE_DIR / "output"
LOGS_DIR = BASE_DIR / "logs"

# Ensure directories exist
for dir_path in [DATA_DIR, OUTPUT_DIR, LOGS_DIR]:
    dir_path.mkdir(exist_ok=True)

# Model configurations
SENTIMENT_MODELS = {
    'transformer': 'cardiffnlp/twitter-roberta-base-sentiment-latest',
    'vader': True,
    'textblob': True
}

# Text processing settings
MAX_TEXT_LENGTH = 10000
MIN_TEXT_LENGTH = 10
STOP_WORDS_LANG = 'english'

# Word cloud settings
WORDCLOUD_CONFIG = {
    'width': 1200,
    'height': 600,
    'background_color': 'white',
    'max_words': 200,
    'colormap': 'viridis',
    'relative_scaling': 0.5,
    'min_font_size': 10
}

# Summarization settings
SUMMARY_CONFIG = {
    'max_length': 150,
    'min_length': 50,
    'sentences_count': 3
}

# Batch processing
BATCH_SIZE = 100
MAX_WORKERS = 4

# Logging configuration
LOGGING_CONFIG = {
    'version': 1,
    'disable_existing_loggers': False,
    'formatters': {
        'standard': {
            'format': '%(asctime)s [%(levelname)s] %(name)s: %(message)s'
        },
    },
    'handlers': {
        'default': {
            'level': 'INFO',
            'formatter': 'standard',
            'class': 'logging.StreamHandler',
        },
        'file': {
            'level': 'INFO',
            'formatter': 'standard',
            'class': 'logging.FileHandler',
            'filename': str(LOGS_DIR / 'econsultation.log'),
            'mode': 'a',
        },
    },
    'loggers': {
        '': {
            'handlers': ['default', 'file'],
            'level': 'INFO',
            'propagate': False
        }
    }
}