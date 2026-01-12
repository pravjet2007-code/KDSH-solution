import os
import logging
import pickle
import pandas as pd
import torch
import pathway as pw  # Keeping import as per requirements, though not fully utilized in this logic version
from sentence_transformers import SentenceTransformer, CrossEncoder, util
from tqdm import tqdm
from typing import List, Tuple, Dict, Any, Optional
import warnings

# Use Config
try:
    from config import Config
except ImportError:
    # Fallback if config.py is missing (dev safety)
    class Config:
        DATA_DIR = "./data"
        CSV_FILE = os.path.join(DATA_DIR, "test.csv")
        OUTPUT_FILE = "results.csv"
        CACHE_FILE = "book_cache.pkl"
        RETRIEVER_MODEL = 'all-MiniLM-L6-v2'
        VERIFIER_MODEL = 'cross-encoder/nli-deberta-v3-base'
        CHUNK_SIZE = 200
        CHUNK_OVERLAP = 50
        CONTRADICTION_THRESHOLD = 0.8
        ENTAILMENT_THRESHOLD = 0.5
        LOG_LEVEL = logging.INFO
        LOG_FORMAT = '%(asctime)s - %(levelname)s - %(message)s'

# Setup Logging
logging.basicConfig(level=Config.LOG_LEVEL, format=Config.LOG_FORMAT)
logger = logging.getLogger(__name__)

# Suppress irrelevant warnings
warnings.filterwarnings("ignore")

class RAGVerifier:
    def __init__(self):
        logger.info("Initializing RAGVerifier...")
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        logger.info(f"Using device: {self.device}")
        
        try:
            logger.info(f"Loading Retriever: {Config.RETRIEVER_MODEL}")
            self.retriever = SentenceTransformer(Config.RETRIEVER_MODEL, device=self.device)
            
            logger.info(f"Loading Verifier: {Config.VERIFIER_MODEL}")
            self.verifier = CrossEncoder(Config.VERIFIER_MODEL, device=self.device)
        except Exception as e:
            logger.error(f"Failed to load models: {e}")
            raise

        self.book_indices: Dict[str, Dict[str, Any]] = {}

    def index_books(self, data_dir: str) -> None:
        """
        Reads .txt files and builds a searchable index for each book.
        Supports caching to speed up subsequent runs.
        """
        # Check Cache
        if os.path.exists(Config.CACHE_FILE):
            try:
                logger.info(f"Loading book index from cache: {Config.CACHE_FILE}")
                with open(Config.CACHE_FILE, 'rb') as f:
                    self.book_indices = pickle.load(f)
                logger.info(f"Loaded {len(self.book_indices)} books from cache.")
                return
            except Exception as e:
                logger.warning(f"Failed to load cache: {e}. Re-indexing.")

        logger.info(f"Indexing books in {data_dir}...")
        
        if not os.path.exists(data_dir):
             logger.error(f"Data directory not found: {data_dir}")
             return

        for filename in os.listdir(data_dir):
            if not filename.endswith(".txt"):
                continue
                
            book_name = os.path.splitext(filename)[0]
            filepath = os.path.join(data_dir, filename)
            
            try:
                # Read text
                with open(filepath, 'r', encoding='utf-8', errors='ignore') as f:
                    text = f.read().replace('\n', ' ')
                
                # Split text
                words = text.split()
                chunks = []
                for i in range(0, len(words), Config.CHUNK_SIZE - Config.CHUNK_OVERLAP):
                    chunk = " ".join(words[i:i + Config.CHUNK_SIZE])
                    chunks.append(chunk)
                
                if not chunks:
                    logger.warning(f"Book '{book_name}' is empty or could not be partly read.")
                    continue

                # Create Embeddings
                logger.info(f"Encoding '{book_name}' ({len(chunks)} chunks)...")
                embeddings = self.retriever.encode(chunks, convert_to_tensor=True, show_progress_bar=False)
                
                self.book_indices[book_name] = {
                    "chunks": chunks,
                    "embeddings": embeddings
                }
            except Exception as e:
                logger.error(f"Error processing file {filename}: {e}")

        # Save Cache
        try:
            with open(Config.CACHE_FILE, 'wb') as f:
                pickle.dump(self.book_indices, f)
            logger.info(f"Saved index to cache: {Config.CACHE_FILE}")
        except Exception as e:
            logger.error(f"Failed to save cache: {e}")

    def verify_claim(self, book_name: str, claim: str) -> Tuple[int, str]:
        """
        Verifies a claim against the indexed book content.
        """
        # Normalize book name matching
        matched_book = None
        for key in self.book_indices.keys():
            if key.lower() in str(book_name).lower() or str(book_name).lower() in key.lower():
                matched_book = key
                break
        
        if not matched_book:
            return 1, "Error: Book not found (Defaulting to Consistent)" # Fail-safe default

        index = self.book_indices[matched_book]
        
        try:
            # A. Retrieval
            query_embedding = self.retriever.encode(claim, convert_to_tensor=True)
            hits = util.semantic_search(query_embedding, index['embeddings'], top_k=5)[0]
            passages = [index['chunks'][hit['corpus_id']] for hit in hits]
            
            # B. Verification (NLI)
            pairs = [(claim, passage) for passage in passages]
            scores = self.verifier.predict(pairs)
            
            max_entailment = -999.0
            max_contradiction = -999.0
            best_evidence = ""
            
            for i, score in enumerate(scores):
                contradiction_score = score[0]
                entailment_score = score[1]
                
                if entailment_score > max_entailment:
                    max_entailment = entailment_score
                
                if contradiction_score > max_contradiction:
                    max_contradiction = contradiction_score
                    if contradiction_score > 0: 
                        best_evidence = passages[i]
            
            # Decision Logic
            if max_contradiction > Config.CONTRADICTION_THRESHOLD:
                return 0, f"Contradiction detected (Score {max_contradiction:.2f}): {best_evidence[:200]}..."
            elif max_entailment > Config.ENTAILMENT_THRESHOLD:
                return 1, "Consistent evidence found."
            else:
                return 1, "No direct contradiction found in text."
                
        except Exception as e:
            logger.error(f"Error verifying claim: {e}")
            return 1, f"Error during verification: {str(e)}"

# ==========================================
# PART 2: EXECUTION PIPELINE
# ==========================================
def main():
    logger.info("Starting Validation Pipeline")
    
    # 1. Initialize
    try:
        engine = RAGVerifier()
    except Exception as e:
        logger.critical(f"Failed to initialize engine: {e}")
        return

    # 2. Ingest Data
    if not os.path.exists(Config.CSV_FILE):
        logger.error(f"Error: {Config.CSV_FILE} not found. Please place files in 'data' folder.")
        return
        
    engine.index_books(Config.DATA_DIR)
    
    # 3. Process CSV
    try:
        df = pd.read_csv(Config.CSV_FILE)
        logger.info(f"Processing {len(df)} claims from {Config.CSV_FILE}...")
    except Exception as e:
        logger.error(f"Failed to read CSV file: {e}")
        return
    
    predictions = []
    rationales = []
    
    for _, row in tqdm(df.iterrows(), total=len(df), desc="Verifying"):
        book = row.get('book_name', '')
        claim = row.get('content', '')
        
        # Handle empty claims
        if pd.isna(claim) or str(claim).strip() == "":
            predictions.append(1)
            rationales.append("No content to verify.")
            continue
            
        pred, rationale = engine.verify_claim(book, claim)
        predictions.append(pred)
        rationales.append(rationale)
    
    # 4. Save Results
    try:
        output_df = pd.DataFrame({
            "Story ID": df['id'] if 'id' in df.columns else range(len(df)),
            "Prediction": predictions,
            "Rationale": rationales
        })
        
        output_df.to_csv(Config.OUTPUT_FILE, index=False)
        logger.info(f"Success! Results saved to '{Config.OUTPUT_FILE}'.")
    except Exception as e:
        logger.error(f"Failed to save results: {e}")

if __name__ == "__main__":
    main()