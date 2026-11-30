from hashlib import sha256
from pathlib import Path

from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pydantic import BaseModel, Field

from shared.core.config import settings
from shared.core.exceptions import BadRequestException
from shared.core.vector_store import get_llm, get_raw_db_connection, get_vector_store


class ChunkPreviewRequest(BaseModel):
    text: str = Field(min_length=1)
    small_chunk_size: int = Field(default=80, gt=0)
    large_chunk_size: int = Field(default=200, gt=0)


class IndexRequest(BaseModel):
    doc_id: str = Field(min_length=1)
    source: str = Field(min_length=1)
    department: str = Field(min_length=1)
    text: str = Field(min_length=1)
    chunk_size: int = Field(default=200, gt=0)


class PolicyMetadata(BaseModel):
    doc_id: str
    source: str
    department: str
    chunk_index: int
    content_hash: str


class AskRequest(BaseModel):
    question: str = Field(min_length=1)
    department: str | None = None
    k: int = Field(default=3, gt=0)
    score_threshold: float = Field(default=0.6, ge=0, le=1)


class CitedAnswerOutput(BaseModel):
    answer: str
    cited_numbers: list[int]


def preview_chunks(request: ChunkPreviewRequest):
    if request.small_chunk_size >= request.large_chunk_size:
        raise BadRequestException("small_chunk_size는 large_chunk_size보다 작아야 합니다.")
    result = {}
    for name, size in [("small", request.small_chunk_size), ("large", request.large_chunk_size)]:
        splitter = RecursiveCharacterTextSplitter(chunk_size=size, chunk_overlap=0)
        chunks = splitter.split_text(request.text)
        result[name] = {"chunk_size": size, "chunk_count": len(chunks), "samples": chunks[:3]}
    return result


def _fetch_existing_hashes(doc_id: str):
    connection = get_raw_db_connection()
    try:
        with connection.cursor() as cursor:
            cursor.execute(
                """
                SELECT e.id, e.cmetadata
                FROM langchain_pg_embedding AS e
                JOIN langchain_pg_collection AS c ON e.collection_id = c.uuid
                WHERE c.name = %s AND e.cmetadata->>'doc_id' = %s
                """,
                (settings.pgvector_collection_name, doc_id),
            )
            return dict(cursor.fetchall())
    finally:
        connection.close()


def index_document(request: IndexRequest):
    splitter = RecursiveCharacterTextSplitter(chunk_size=request.chunk_size, chunk_overlap=0)
    chunks = splitter.split_text(request.text)
    if not chunks:
        raise BadRequestException("분할할 문서 내용이 없습니다.")

    vector_store = get_vector_store()
    existing = _fetch_existing_hashes(request.doc_id)
    documents = []
    ids = []
    current_ids = set()
    for index, chunk in enumerate(chunks):
        content_hash = sha256(chunk.encode("utf-8")).hexdigest()
        chunk_id = f"{request.doc_id}_{index}"
        current_ids.add(chunk_id)
        metadata = PolicyMetadata(
            doc_id=request.doc_id,
            source=request.source,
            department=request.department,
            chunk_index=index,
            content_hash=content_hash,
        ).model_dump()
        if existing.get(chunk_id) == metadata:
            continue
        documents.append(Document(page_content=chunk, metadata=metadata))
        ids.append(chunk_id)

    if documents:
        vector_store.add_documents(documents, ids=ids)
    removed_ids = list(existing.keys() - current_ids)
    if removed_ids:
        vector_store.delete(ids=removed_ids)
    return {"indexed_chunks": len(documents), "skipped_chunks": len(chunks) - len(documents)}


def ask_policy(request: AskRequest):
    search_kwargs = {"k": request.k, "score_threshold": request.score_threshold}
    if request.department:
        search_kwargs["filter"] = {"department": {"$eq": request.department}}
    retriever = get_vector_store().as_retriever(
        search_type="similarity_score_threshold",
        search_kwargs=search_kwargs,
    )
    documents = retriever.invoke(request.question)
    if not documents:
        return {"answer": "제공된 문서에서 답변 근거를 찾을 수 없습니다.", "sources": []}

    context = "\n\n".join(
        f"[{number}] {doc.page_content}" for number, doc in enumerate(documents, 1)
    )
    prompt = ChatPromptTemplate.from_template(
        "아래 문맥만 사용하여 한국어로 답하세요. 각 근거 문장에 [번호]를 붙이고 "
        "실제로 사용한 번호를 cited_numbers로 반환하세요. 근거가 없으면 번호 목록을 비워 두세요.\n"
        "문맥:\n{context}\n\n질문: {question}"
    )
    chain = prompt | get_llm().with_structured_output(CitedAnswerOutput)
    result = chain.invoke({"context": context, "question": request.question})
    sources = [
        {"number": number, **documents[number - 1].metadata}
        for number in dict.fromkeys(result.cited_numbers)
        if 1 <= number <= len(documents)
    ]
    return {"answer": result.answer, "sources": sources}


def prepare_sample_documents():
    data_dir = Path("data")
    data_dir.mkdir(exist_ok=True)
    samples = {
        "hr_policy.txt": "제1조(연차휴가) 입사 1년 미만 근로자는 1개월 개근 시 1일의 유급휴가가 발생한다.\n\n제2조(재택근무) 주 2회까지 팀장 승인 하에 원격 근무를 신청할 수 있으며, 코어타임은 10:00~16:00이다.\n",
        "security_guide.txt": "제10조(VPN 접속) 외부 네트워크에서 사내 Git 저장소 접근 시 반드시 사내 VPN(오류코드 E-401 발생 시 인증서 재발급)을 사용해야 한다.\n\n제11조(API 키 관리) 소스 코드 내에 OPENAI_API_KEY 등 비밀키를 하드코딩하는 행위는 엄격히 금지된다.\n",
    }
    for name, text in samples.items():
        path = data_dir / name
        if not path.exists():
            path.write_text(text, encoding="utf-8")
