# Elasticsearch Hybrid Ingestion Framework

## Overview

This project demonstrates a production-style ingestion pipeline for Retrieval-Augmented Generation (RAG) using Elasticsearch.

It covers the full flow from raw documents to searchable embeddings:

- PDF / JSON preprocessing
- Structured and nested data flattening
- Token-aware chunking with sliding window
- Hybrid embedding generation using sparse and dense models
- Bulk indexing into Elasticsearch for hybrid retrieval

---

## Features

- Hybrid search ingestion with sparse and dense embeddings
- Token-aware chunking with configurable overlap
- Support for nested JSON documents
- Preprocessing from PDF table extraction to JSON
- Scalable bulk ingestion using Elasticsearch streaming APIs
- SSL-secured Elasticsearch connection
- Retrieval test script for validating top-k search results

---

## Project Structure

```
ingestion-pipeline/
├── src/
│   ├── config.py
│   ├── create_pipeline_hybrid.py
│   ├── embedding.py
│   ├── ingest_hybrid.py
│   ├── pdf_preprocess.py
│   └── retrieval_test.py
├── sample_data/
├── certs/
├── .env.example
├── .gitignore
├── requirements.txt
└── README.md
```

---

## Installation

```bash
pip install -r requirements.txt
```

---

## Environment Configuration

Copy `.env.example` to `.env` and update:

```
ES_ENDPOINT=https://your-es-host:port
SSL_CERT_PATH=./certs/ca.pem

INDEX_NAME=hybrid_search_index
PIPELINE_ID=hybrid_embedding_pipeline

SPARSE_MODEL_ID=.elser_model_2_linux-x86_64
DENSE_MODEL_ID=sentence-transformers__all-minilm-l12-v2
TOKENIZER_MODEL=sentence-transformers/all-MiniLM-L6-v2

MAX_TOKENS=256
CHUNK_STRIDE=32

HF_CACHE_DIR=./.hf_cache
```

---

## Usage

### 1. Create Pipeline

```bash
python src/create_pipeline_hybrid.py
```

### 2. Ingest Data

```bash
python src/ingest_hybrid.py --json_folder ./sample_data
```

### 3. Test Retrieval

```bash
python src/retrieval_test.py
```

---

## Notes

- Uses hybrid retrieval (sparse + dense)
- Token-based chunking improves retrieval quality
- Designed for scalable ingestion workloads
