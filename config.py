import os
import logging

# ==========================================
# CONFIGURATION
# ==========================================
class Config:
    DATA_DIR = "./data"
    CSV_FILE = os.path.join(DATA_DIR, "test.csv")
    OUTPUT_FILE = "results.csv"
    CACHE_FILE = "book_cache.pkl"
    
    # Models
    RETRIEVER_MODEL = 'all-MiniLM-L6-v2'
    VERIFIER_MODEL = 'cross-encoder/nli-deberta-v3-base'
    
    # Text Splitting
    CHUNK_SIZE = 200
    CHUNK_OVERLAP = 50
    
    # Thresholds
    CONTRADICTION_THRESHOLD = 0.8
    ENTAILMENT_THRESHOLD = 0.5
    
    # Logging
    LOG_LEVEL = logging.INFO
    LOG_FORMAT = '%(asctime)s - %(levelname)s - %(message)s'
