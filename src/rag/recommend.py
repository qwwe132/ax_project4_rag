import json
import re
from pathlib import Path

from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel, Field
from rank_bm25 import BM25Okapi

from shared.core.config import settings
from shared.core.exceptions import BadRequestException
from shared.core.logger import get_logger
from shared.core.vector_store import get_llm, get_raw_db_connection, get_vector_store


logger = get_logger(__name__)


class KoreanProductMetadata(BaseModel):
    product_id: str
    model_code: str
    title: str
    brand: str
    category: str
    price: int
    specs: str


class HybridSearchRequest(BaseModel):
    query: str = Field(min_length=1)
    k: int = Field(default=5, gt=0)


class UserActivityLog(BaseModel):
    recent_searches: list[str]
    clicked_products: list[str]
    budget: int = Field(gt=0)
    k: int = Field(default=3, gt=0)


class RewrittenQueryOutput(BaseModel):
    keyword_query: str
    semantic_query: str


class RankedProduct(BaseModel):
    number: int
    reason: str
    spec_summary: str


class RerankOutput(BaseModel):
    products: list[RankedProduct]


def load_catalog():
    return json.loads(Path("data/korean_products.json").read_text(encoding="utf-8"))


def _indexed_products():
    connection = get_raw_db_connection()
    try:
        with connection.cursor() as cursor:
            cursor.execute(
                """
                SELECT e.document, e.cmetadata
                FROM langchain_pg_embedding AS e
                JOIN langchain_pg_collection AS c ON e.collection_id = c.uuid
                WHERE c.name = %s
                ORDER BY e.id
                """,
                (f"{settings.pgvector_collection_name}_products",),
            )
            return [Document(page_content=text, metadata=metadata) for text, metadata in cursor.fetchall()]
    finally:
        connection.close()


def sync_catalog():
    vector_store = get_vector_store("products")
    existing = {doc.metadata["product_id"] for doc in _indexed_products()}
    products = load_catalog()
    documents = []
    for product in products:
        metadata = KoreanProductMetadata.model_validate(product).model_dump()
        if metadata["product_id"] in existing:
            continue
        existing.add(metadata["product_id"])
        text = (
            f"{metadata['model_code']} {metadata['title']}\n"
            f"카테고리: {metadata['category']} / 가격: {metadata['price']}원\n"
            f"사양: {metadata['specs']}\n{product['description']}\n후기: {product['reviews']}"
        )
        documents.append(Document(page_content=text, metadata=metadata))

    for start in range(0, len(documents), 100):
        batch = documents[start:start + 100]
        vector_store.add_documents(batch, ids=[f"product_{doc.metadata['product_id']}" for doc in batch])
        logger.info("카탈로그 배치 적재: %s건", len(batch))

    result = {"indexed_products": len(documents), "skipped_products": len(products) - len(documents)}
    logger.info("카탈로그 동기화 완료: %s", result)
    return result


def custom_tokenizer(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+(?:-[a-z0-9]+)*|[가-힣]+", text.lower())


def calculate_rrf_score(rank: int, weight: float, c: int = 60) -> float:
    return weight * (1.0 / (rank + c))


def hybrid_documents(keyword_query: str, semantic_query: str, k: int):
    documents = _indexed_products()
    if not documents:
        raise BadRequestException("카탈로그를 먼저 동기화하세요.")

    bm25 = BM25Okapi([custom_tokenizer(doc.page_content) for doc in documents])
    scores = bm25.get_scores(custom_tokenizer(keyword_query))
    keyword_indexes = sorted(range(len(documents)), key=lambda index: scores[index], reverse=True)
    keyword_docs = [documents[index] for index in keyword_indexes[:k] if scores[index] > 0]
    vector_docs = get_vector_store("products").similarity_search(semantic_query, k=k)

    combined_scores = {}
    combined_docs = {}
    for results, weight in [(keyword_docs, 0.8), (vector_docs, 0.2)]:
        for rank, doc in enumerate(results, 1):
            product_id = doc.metadata["product_id"]
            combined_scores[product_id] = combined_scores.get(product_id, 0) + calculate_rrf_score(rank, weight)
            combined_docs[product_id] = doc
    ranked_ids = sorted(combined_scores, key=combined_scores.get, reverse=True)
    return [combined_docs[product_id] for product_id in ranked_ids[:k]]


def hybrid_search(request: HybridSearchRequest):
    docs = hybrid_documents(request.query, request.query, request.k)
    return [doc.metadata for doc in docs]


def format_docs(docs: list[Document]) -> str:
    return "\n\n".join(f"[{number}] {doc.page_content}" for number, doc in enumerate(docs, 1))


def rerank_documents(question: str, documents: list[Document], k: int):
    if not documents:
        return []

    prompt = ChatPromptTemplate.from_template(
        "요청과 관련성이 높은 후보를 순서대로 최대 {k}개 선택하세요. "
        "원래 번호와 추천 사유, 후보에 적힌 사양의 한 줄 요약을 반환하세요.\n"
        "요청: {question}\n후보:\n{context}"
    )
    chain = prompt | get_llm().with_structured_output(RerankOutput)
    result = chain.invoke({"question": question, "context": format_docs(documents), "k": k})
    ranked = {}
    for product in result.products:
        if 1 <= product.number <= len(documents) and product.number not in ranked:
            ranked[product.number] = (documents[product.number - 1], product)
    return list(ranked.values())[:k]


def personalized(activity: UserActivityLog):
    prompt = ChatPromptTemplate.from_template(
        "고객 활동에서 상품 검색용 키워드 질의와 사용 목적 중심의 시맨틱 질의를 각각 작성하세요. "
        "키워드 질의는 모델코드와 상품명을 유지하세요.\n고객 활동: {activity}"
    )
    chain = prompt | get_llm().with_structured_output(RewrittenQueryOutput)
    activity_text = activity.model_dump_json()
    query = chain.invoke({"activity": activity_text})
    candidates = hybrid_documents(query.keyword_query, query.semantic_query, max(10, activity.k))
    candidates = [doc for doc in candidates if doc.metadata["price"] <= activity.budget]
    ranked = rerank_documents(activity_text, candidates, activity.k)
    return [
        {**doc.metadata, "reason": product.reason, "spec_summary": product.spec_summary}
        for doc, product in ranked
    ]
