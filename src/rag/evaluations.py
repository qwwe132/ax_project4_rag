from typing import Literal

from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel

from shared.core.exceptions import BadRequestException
from shared.core.logger import get_logger
from shared.core.vector_store import get_embeddings, get_llm, get_vector_store
from src.rag.recommend import format_docs, hybrid_documents, load_catalog, rerank_documents


logger = get_logger(__name__)


class EvaluationRequest(BaseModel):
    mode: Literal["vector_only", "hybrid_rerank"] = "vector_only"


def evaluation_dataset():
    products = {product["product_id"]: product for product in load_catalog()}
    laptop = products["SKU-0001-17Z90S"]
    monitor = products["SKU-0002-27UQ850V"]
    return [
        {
            "type": "exact_keyword",
            "question": f"{laptop['model_code']}의 판매 가격은 얼마인가요?",
            "reference": f"{laptop['price']:,}원입니다.",
            "product_ids": [laptop["product_id"]],
        },
        {
            "type": "single_hop",
            "question": "색보정과 코딩 가독성을 위한 LG 울트라파인 27인치 4K 모니터의 패널 종류는 무엇인가요?",
            "reference": f"{monitor['model_code']}는 IPS Black 패널을 사용합니다.",
            "product_ids": [monitor["product_id"]],
        },
        {
            "type": "multi_hop",
            "question": f"{laptop['model_code']} 노트북과 {monitor['model_code']} 모니터를 각각 한 대 사면 총 얼마인가요?",
            "reference": f"{laptop['price']:,}원과 {monitor['price']:,}원을 합해 {laptop['price'] + monitor['price']:,}원입니다.",
            "product_ids": [laptop["product_id"], monitor["product_id"]],
        },
    ]


def diagnose(scores):
    if scores["context_precision"] < 0.7 or scores["context_recall"] < 0.7:
        return "RETRIEVAL_FAILURE", "검색 후보와 키워드 가중치를 점검하세요."
    if scores["faithfulness"] < 0.7 or scores["answer_relevancy"] < 0.7:
        return "GENERATION_FAILURE", "문맥 근거와 질문을 반영하는 프롬프트를 점검하세요."
    return "PASS", ""


def run_evaluation(mode: str):
    from ragas import EvaluationDataset, evaluate
    from ragas.embeddings import LangchainEmbeddingsWrapper
    from ragas.llms import LangchainLLMWrapper
    from ragas.metrics import AnswerRelevancy, ContextPrecision, ContextRecall, Faithfulness

    llm = get_llm()
    prompt = ChatPromptTemplate.from_template(
        "아래 문맥만 사용해 질문에 한국어로 답하세요. 근거가 부족하면 그 사실을 답하세요.\n"
        "문맥:\n{context}\n\n질문: {question}"
    )
    chain = prompt | llm
    vector_store = get_vector_store("products")
    golden = evaluation_dataset()
    samples = []
    for item in golden:
        question = item["question"]
        if mode == "vector_only":
            documents = vector_store.similarity_search(question, k=3)
        else:
            candidates = hybrid_documents(question, question, k=10)
            documents = [doc for doc, _ in rerank_documents(question, candidates, k=3)]
        if not documents:
            raise BadRequestException("평가 전에 카탈로그를 동기화하고 검색 결과를 확인하세요.")
        answer = chain.invoke({"question": question, "context": format_docs(documents)})
        samples.append({
            "user_input": question,
            "response": answer.text,
            "reference": item["reference"],
            "retrieved_contexts": [doc.page_content for doc in documents],
        })

    ragas_llm = LangchainLLMWrapper(llm, bypass_temperature=True, bypass_n=True)
    ragas_embeddings = LangchainEmbeddingsWrapper(get_embeddings())
    metrics = [
        ContextPrecision(llm=ragas_llm),
        ContextRecall(llm=ragas_llm),
        Faithfulness(llm=ragas_llm),
        AnswerRelevancy(llm=ragas_llm, embeddings=ragas_embeddings),
    ]
    names = [metric.name for metric in metrics]
    result = evaluate(dataset=EvaluationDataset.from_list(samples), metrics=metrics, raise_exceptions=True)
    frame = result.to_pandas()
    if frame[names].isna().any().any():
        raise BadRequestException("RAGAS 평가 지표에 결측치가 있습니다.")
    results = []
    for index, sample in enumerate(samples):
        scores = {name: float(frame.at[index, name]) for name in names}
        diagnosis, prescription = diagnose(scores)
        logger.info("%s %s %s", mode, golden[index]["type"], diagnosis)
        results.append({
            **sample,
            "type": golden[index]["type"],
            "scores": scores,
            "diagnosis": diagnosis,
            "prescription": prescription,
        })
    averages = {name: float(frame[name].mean()) for name in names}
    return {"mode": mode, "samples": results, "averages": averages}


def regression():
    baseline = run_evaluation("vector_only")
    improved = run_evaluation("hybrid_rerank")
    delta = {name: improved["averages"][name] - score for name, score in baseline["averages"].items()}
    return {
        "baseline": baseline["averages"],
        "improved": improved["averages"],
        "improvement_delta": delta,
        "regression_passed": all(score >= 0 for score in delta.values()),
    }
