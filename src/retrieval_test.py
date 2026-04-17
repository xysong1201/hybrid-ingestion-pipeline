import os
import ssl
import logging

from dotenv import load_dotenv
from elasticsearch import Elasticsearch


load_dotenv()

ES_ENDPOINT = os.getenv("ES_ENDPOINT")
SSL_CERT_PATH = os.getenv("SSL_CERT_PATH", "./certs/ca.pem")
INDEX_NAME = os.getenv("INDEX_NAME", "hybrid_search_index")

SPARSE_MODEL_ID = os.getenv("SPARSE_MODEL_ID", ".elser_model_2_linux-x86_64")
DENSE_MODEL_ID = os.getenv("DENSE_MODEL_ID", "sentence-transformers__all-minilm-l12-v2")

logging.basicConfig(level=logging.INFO)


def setup_elasticsearch() -> Elasticsearch:
    if not ES_ENDPOINT:
        raise ValueError("ES_ENDPOINT is not set.")

    if not os.path.isfile(SSL_CERT_PATH):
        raise FileNotFoundError(f"SSL certificate not found: {SSL_CERT_PATH}")

    context = ssl.create_default_context(cafile=SSL_CERT_PATH)

    es = Elasticsearch(
        [ES_ENDPOINT],
        ssl_context=context,
        verify_certs=True,
        request_timeout=60,
    )

    logging.info("Connected to Elasticsearch")
    return es


def test_retrieval(es: Elasticsearch, query: str, k: int = 3) -> None:
    body = {
        "size": k,
        "query": {
            "bool": {
                "should": [
                    {
                        "text_expansion": {
                            "text_to_encode_embedding_sparse": {
                                "model_id": SPARSE_MODEL_ID,
                                "model_text": query,
                            }
                        }
                    },
                    {
                        "knn": {
                            "field": "text_to_encode_embedding_dense",
                            "query_vector_builder": {
                                "text_embedding": {
                                    "model_id": DENSE_MODEL_ID,
                                    "model_text": query,
                                }
                            },
                            "k": k,
                        }
                    },
                ]
            }
        },
    }

    response = es.search(index=INDEX_NAME, body=body)

    print(f"\nQuery: {query}")

    for i, hit in enumerate(response["hits"]["hits"], start=1):
        source = hit.get("_source", {})
        text = source.get("text_to_encode", "")

        print(f"\n{i}. doc_id: {source.get('doc_id')}")
        print(f"   Score: {hit.get('_score', 0):.4f}")
        print(f"   Text: {text[:200]}...")


if __name__ == "__main__":
    es_client = setup_elasticsearch()
    test_query = "How does an enterprise payment system handle authentication?"
    test_retrieval(es_client, test_query, k=3)