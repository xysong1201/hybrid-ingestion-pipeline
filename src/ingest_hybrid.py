import os
import ssl
import json
import logging
import argparse
import signal
import hashlib
from typing import List, Dict, Any
from collections.abc import MutableMapping

from elasticsearch import Elasticsearch
from elasticsearch import ApiError
from elasticsearch.helpers import streaming_bulk

from config import MAX_TOKENS, CHUNK_STRIDE, ES_ENDPOINT, SSL_CERT_PATH
from embedding import tokenize_text, decode_tokens, token_count


def setup_logging(verbosity: int = 1) -> None:
    level = logging.WARNING if verbosity <= 0 else logging.INFO if verbosity == 1 else logging.DEBUG
    logging.basicConfig(level=level, format="%(asctime)s - %(levelname)s - %(message)s")


def setup_elasticsearch() -> Elasticsearch:
    if not ES_ENDPOINT:
        raise ValueError("ES_ENDPOINT is not set.")

    if not os.path.isfile(SSL_CERT_PATH):
        raise FileNotFoundError(f"SSL certificate file not found: {SSL_CERT_PATH}")

    context = ssl.create_default_context(cafile=SSL_CERT_PATH)

    es = Elasticsearch(
        [ES_ENDPOINT],
        ssl_context=context,
        verify_certs=True,
        request_timeout=180,
        max_retries=5,
        retry_on_timeout=True,
    )

    info = es.info()
    logging.info("Connected to Elasticsearch %s", info.get("version", {}).get("number", "unknown"))
    return es


def flatten_dict(data: Dict[str, Any], parent_key: str = "", sep: str = ".") -> Dict[str, Any]:
    items = []

    if isinstance(data, MutableMapping):
        for key, value in data.items():
            new_key = f"{parent_key}{sep}{key}" if parent_key else key

            if isinstance(value, MutableMapping):
                items.extend(flatten_dict(value, new_key, sep=sep).items())
            elif isinstance(value, list):
                for i, item in enumerate(value):
                    indexed_key = f"{new_key}{sep}{i}"
                    if isinstance(item, (dict, list)):
                        items.extend(flatten_dict(item, indexed_key, sep=sep).items())
                    else:
                        items.append((indexed_key, item))
            else:
                items.append((new_key, value))
    else:
        items.append((parent_key or "value", data))

    return {
        k: json.dumps(v, ensure_ascii=False) if not isinstance(v, str) else v
        for k, v in items
    }


def split_into_chunks(text: str, max_tokens: int = MAX_TOKENS, stride: int = CHUNK_STRIDE) -> List[str]:
    token_ids = tokenize_text(text)
    if not token_ids:
        return []

    chunks = []
    step = max(1, max_tokens - stride)

    for i in range(0, len(token_ids), step):
        chunk = decode_tokens(token_ids[i:i + max_tokens])
        if chunk:
            chunks.append(chunk)

    return chunks


def stable_doc_id(base_id: str, chunk_idx: int, text: str) -> str:
    content_hash = hashlib.md5(text.encode("utf-8")).hexdigest()[:8]
    return f"{base_id}_chunk{chunk_idx}_{content_hash}"


def prepare_document(doc: Dict[str, Any], base_id: str, prefix: str = None) -> List[Dict[str, Any]]:
    flat = flatten_dict(doc)
    main_text = "\n".join([f"{k}: {v}" for k, v in flat.items()])

    if not main_text.strip():
        return []

    base_id = f"{prefix}_{base_id}" if prefix else base_id
    chunks = split_into_chunks(main_text)

    output = []
    for i, chunk in enumerate(chunks):
        prepared_doc = dict(flat)
        prepared_doc["text_to_encode"] = f"Document: {base_id}\n{chunk}"
        prepared_doc["chunk_index"] = i
        prepared_doc["doc_id"] = stable_doc_id(base_id, i, prepared_doc["text_to_encode"])
        prepared_doc["token_count"] = token_count(prepared_doc["text_to_encode"])
        prepared_doc["source_file"] = base_id
        output.append(prepared_doc)

    return output


def recreate_index(es: Elasticsearch, index_name: str) -> None:
    if es.indices.exists(index=index_name):
        es.indices.delete(index=index_name)
        logging.info("Deleted existing index '%s'", index_name)

    body = {
        "settings": {
            "number_of_shards": 1,
            "number_of_replicas": 1,
        },
        "mappings": {
            "dynamic": "false",
            "properties": {
                "doc_id": {"type": "keyword"},
                "text_to_encode": {"type": "text"},
                "text_to_encode_embedding_sparse": {"type": "rank_features"},
                "text_to_encode_embedding_dense": {
                    "type": "dense_vector",
                    "dims": 384,
                    "similarity": "cosine",
                },
                "source_file": {"type": "keyword"},
                "chunk_index": {"type": "integer"},
                "token_count": {"type": "integer"},
            },
        },
    }

    es.indices.create(index=index_name, body=body)
    logging.info("Created index '%s'", index_name)


def ensure_pipeline(es: Elasticsearch, pipeline_id: str) -> None:
    try:
        es.ingest.get_pipeline(id=pipeline_id)
        logging.info("Pipeline '%s' is ready", pipeline_id)
    except ApiError as exc:
        raise RuntimeError(f"Pipeline '{pipeline_id}' not found: {exc}") from exc


def gen_actions(docs: List[Dict[str, Any]], index_name: str, pipeline_id: str):
    for doc in docs:
        yield {
            "_op_type": "index",
            "_index": index_name,
            "_id": doc["doc_id"],
            "pipeline": pipeline_id,
            "_source": doc,
        }


def ingest_documents(
    es: Elasticsearch,
    documents: List[Dict[str, Any]],
    index_name: str,
    pipeline_id: str,
    chunk_size: int = 200,
    dry_run: bool = False,
) -> tuple[int, int]:
    if dry_run:
        for doc in documents[:5]:
            logging.info("[Dry Run] Would index document: %s", doc["doc_id"])
        return 0, 0

    success, failed = 0, 0

    for ok, info in streaming_bulk(
        client=es,
        actions=gen_actions(documents, index_name, pipeline_id),
        chunk_size=chunk_size,
    ):
        if ok:
            success += 1
        else:
            failed += 1
            logging.warning("Failed to index document: %s", json.dumps(info))

    return success, failed


def main() -> None:
    parser = argparse.ArgumentParser(description="Ingest JSON documents into Elasticsearch with hybrid embeddings.")
    parser.add_argument("--json_folder", default="./sample_data", help="Path to folder containing JSON files.")
    parser.add_argument("--index_name", default="hybrid_search_index", help="Target Elasticsearch index name.")
    parser.add_argument("--pipeline_id", default="hybrid_embedding_pipeline", help="Elasticsearch ingest pipeline ID.")
    parser.add_argument("--prefix", default=None, help="Optional prefix for source document IDs.")
    parser.add_argument("--dry_run", action="store_true", help="Preview indexing actions without sending documents.")
    parser.add_argument("--verbosity", type=int, default=1, help="Logging verbosity: 0=warning, 1=info, 2=debug.")
    args = parser.parse_args()

    setup_logging(args.verbosity)
    signal.signal(signal.SIGINT, lambda *_: exit("Interrupted"))

    es = setup_elasticsearch() if not args.dry_run else None
    if es:
        recreate_index(es, args.index_name)
        ensure_pipeline(es, args.pipeline_id)

    files = sorted([f for f in os.listdir(args.json_folder) if f.endswith(".json")])
    logging.info("Found %d JSON files", len(files))

    documents = []
    for filename in files:
        file_path = os.path.join(args.json_folder, filename)

        with open(file_path, "r", encoding="utf-8") as f:
            data = json.load(f)

        if isinstance(data, list):
            for i, item in enumerate(data):
                prepared = prepare_document(item, f"{filename}_{i}", args.prefix)
                documents.extend(prepared)
                logging.info("%s_%d -> %d chunks", filename, i, len(prepared))
        elif isinstance(data, dict):
            prepared = prepare_document(data, filename, args.prefix)
            documents.extend(prepared)
            logging.info("%s -> %d chunks", filename, len(prepared))
        else:
            logging.warning("Unexpected data format in %s", filename)

    logging.info("Total prepared chunks: %d", len(documents))

    if es and documents:
        ok, fail = ingest_documents(
            es,
            documents,
            args.index_name,
            args.pipeline_id,
            dry_run=args.dry_run,
        )
        logging.info("Indexed: %d | Failed: %d", ok, fail)

    logging.info("Ingestion finished")


if __name__ == "__main__":
    main()