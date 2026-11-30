from contextlib import asynccontextmanager

from fastapi import FastAPI

from shared.core.exception_handlers import register_exception_handlers
from shared.core.logger import get_logger
from shared.core.schemas import APIResponse
from shared.core.vector_store import get_vector_store
from src.rag.chatbot import AskRequest, ChunkPreviewRequest, IndexRequest, ask_policy, index_document, prepare_sample_documents, preview_chunks
from src.rag.evaluations import EvaluationRequest, evaluation_dataset, regression, run_evaluation
from src.rag.recommend import HybridSearchRequest, UserActivityLog, hybrid_search, personalized, sync_catalog


logger = get_logger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    prepare_sample_documents()
    logger.info("샘플 규정 파일 준비 완료")
    get_vector_store()
    get_vector_store("products")
    logger.info("PGVector 컬렉션 초기화 완료")
    yield


app = FastAPI(lifespan=lifespan)
register_exception_handlers(app)


@app.post("/v1/chatbot/chunks/preview")
def chunks_preview(request: ChunkPreviewRequest):
    return APIResponse.ok(preview_chunks(request))


@app.post("/v1/chatbot/documents/index")
def documents_index(request: IndexRequest):
    return APIResponse.ok(index_document(request))


@app.post("/v1/chatbot/ask")
def chatbot_ask(request: AskRequest):
    return APIResponse.ok(ask_policy(request))


@app.post("/v1/recommend/catalog/sync")
def catalog_sync():
    return APIResponse.ok(sync_catalog())


@app.post("/v1/recommend/search/hybrid")
def search_hybrid(request: HybridSearchRequest):
    return APIResponse.ok(hybrid_search(request))


@app.post("/v1/recommend/personalized")
def recommend_personalized(request: UserActivityLog):
    return APIResponse.ok(personalized(request))


@app.get("/v1/evaluations/dataset")
def get_evaluation_dataset():
    return APIResponse.ok(evaluation_dataset())


@app.post("/v1/evaluations/run")
def run(request: EvaluationRequest):
    return APIResponse.ok(run_evaluation(request.mode))


@app.post("/v1/evaluations/regression")
def compare():
    return APIResponse.ok(regression())
