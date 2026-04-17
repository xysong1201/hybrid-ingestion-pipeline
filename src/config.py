import os
from dotenv import load_dotenv

load_dotenv()

MAX_TOKENS = int(os.getenv("MAX_TOKENS", "256"))
CHUNK_STRIDE = int(os.getenv("CHUNK_STRIDE", "32"))
MODEL_ID = os.getenv("TOKENIZER_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
HF_CACHE_DIR = os.getenv("HF_CACHE_DIR", "./.hf_cache")

ES_ENDPOINT = os.getenv("ES_ENDPOINT")
SSL_CERT_PATH = os.getenv("SSL_CERT_PATH", "./certs/ca.pem")

if not ES_ENDPOINT:
    raise ValueError("ES_ENDPOINT is not set in environment variables.")