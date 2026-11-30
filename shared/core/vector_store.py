from typing import Protocol, Any

import psycopg
from langchain_core.embeddings import Embeddings
from langchain_core.language_models import BaseChatModel
from langchain_core.vectorstores import VectorStore
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_postgres import PGVector
from langchain_postgres.vectorstores import DistanceStrategy

from shared.core.config import settings

def get_llm() -> BaseChatModel:
    return ChatOpenAI(
        model= settings.model_name,
        reasoning_effort= settings.reasoning_effort,
        api_key= settings.openai_api_key
    )


def get_embeddings() -> Embeddings:
    return OpenAIEmbeddings(
        model= settings.embedding_model,
        api_key= settings.openai_api_key
    )


def get_vector_store(collection_suffix: str | None = None) -> VectorStore:
    collection_name = settings.pgvector_collection_name
    if collection_suffix:
        collection_name = f"{collection_name}_{collection_suffix}"
    return PGVector(
        embeddings= get_embeddings(),
        connection= settings.database_url,
        collection_name= collection_name,
        distance_strategy= DistanceStrategy.COSINE,
        use_jsonb= True
    )

class DBConnection(Protocol):
    def close(self) -> None: ...
    def cursor(self) -> Any: ...
    def commit(self) -> None: ...

def get_raw_db_connection() -> DBConnection:
    database_url = settings.database_url.replace("+psycopg", "")
    return psycopg.connect(database_url)
