import os
import ssl
import logging
from elasticsearch import Elasticsearch
from dotenv import load_dotenv


def setup_logging():
    logging.basicConfig(level=logging.INFO)


def load_environment():
    load_dotenv()
    es_endpoint = os.getenv("ES_ENDPOINT")
    if not es_endpoint:
        raise ValueError("ES_ENDPOINT is not set in environment variables.")
    return es_endpoint


def setup_elasticsearch(es_endpoint):
    ssl_cert_path = os.getenv("SSL_CERT_PATH", "./certs/ca.pem")
    if not os.path.isfile(ssl_cert_path):
        raise FileNotFoundError(f"SSL certificate file not found: {ssl_cert_path}")

    context = ssl.create_default_context(cafile=ssl_cert_path)

    return Elasticsearch(
        [es_endpoint],
        ssl_context=context,
        request_timeout=60,
    )


def pipeline_exists(pipeline_id, client):
    try:
        response = client.ingest.get_pipeline(id=pipeline_id)
        return pipeline_id in response
    except Exception:
        return False


def delete_existing_pipeline(pipeline_id, client):
    if pipeline_exists(pipeline_id, client):
        client.ingest.delete_pipeline(id=pipeline_id)
        logging.info("Deleted existing pipeline: %s", pipeline_id)


def create_hybrid_pipeline(pipeline_id, client):
    sparse_model_id = os.getenv("SPARSE_MODEL_ID", ".elser_model_2_linux-x86_64")
    dense_model_id = os.getenv("DENSE_MODEL_ID", "sentence-transformers__all-minilm-l12-v2")

    client.ingest.put_pipeline(
        id=pipeline_id,
        description="Hybrid ingest pipeline for sparse and dense embedding generation.",
        processors=[
            {
                "inference": {
                    "model_id": sparse_model_id,
                    "input_output": {
                        "input_field": "text_to_encode",
                        "output_field": "text_to_encode_embedding_sparse",
                    },
                    "inference_config": {
                        "text_expansion": {}
                    },
                    "ignore_failure": True,
                }
            },
            {
                "inference": {
                    "model_id": dense_model_id,
                    "input_output": {
                        "input_field": "text_to_encode",
                        "output_field": "text_to_encode_embedding_dense",
                    },
                    "inference_config": {
                        "text_embedding": {}
                    },
                    "ignore_failure": True,
                }
            },
        ],
    )
    logging.info("Created hybrid ingest pipeline: %s", pipeline_id)


def main():
    setup_logging()
    es_endpoint = load_environment()
    es = setup_elasticsearch(es_endpoint)

    pipeline_id = os.getenv("PIPELINE_ID", "hybrid_embedding_pipeline")

    delete_existing_pipeline(pipeline_id, es)
    create_hybrid_pipeline(pipeline_id, es)


if __name__ == "__main__":
    main()