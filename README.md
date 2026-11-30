# CH4 RAG 통합 시스템 구축 및 정량 평가

사내 규정 챗봇, 상품 하이브리드 검색 및 개인화 추천, RAGAS 평가·회귀 검증을 구현했습니다.

## 실행 방법

Python 3.13과 uv를 사용합니다. pgvector 확장이 있는 PostgreSQL을 실행하고, 프로젝트 루트의 `.env`에 `OPENAI_API_KEY`와 `DATABASE_URL`을 설정합니다.

```powershell
uv sync
uv run python -m uvicorn src.main:app
```

서버를 실행한 뒤 [Swagger UI](http://127.0.0.1:8000/docs)에서 API를 호출할 수 있습니다. 상품 검색·추천·평가를 실행하기 전에 카탈로그를 동기화합니다.

## 실행 결과

### 공통 인프라

#### 1. 서버 시작과 PGVector 초기화

![서버 시작 및 PGVector 초기화 로그](data/img/1.png)

### 사내 규정 챗봇

#### 2. 청킹 크기 비교

`POST /v1/chatbot/chunks/preview`에서 작은 청크와 큰 청크의 분할 개수 및 샘플을 비교합니다.

![청킹 크기 비교 결과](data/img/2.png)

#### 3. 입력값 검증 실패

같은 API에 빈 문자열을 보내 HTTP 422와 표준 실패 응답을 확인합니다.

![HTTP 422 표준 실패 응답](data/img/3.png)

#### 4. 규정 문서 증분 인덱싱

`POST /v1/chatbot/documents/index`의 최초 적재와 같은 요청을 반복했을 때의 스킵 결과입니다.

![규정 문서 인덱싱 및 재호출 결과](data/img/4.png)

#### 5. 출처 기반 질의응답

`POST /v1/chatbot/ask`의 답변에 붙은 인용 번호와 `sources`의 출처 정보를 확인합니다.

![규정 답변과 인용 출처](data/img/5.png)

### 상품 검색 및 추천

#### 6. 카탈로그 동기화

`POST /v1/recommend/catalog/sync`의 최초 배치 적재와 재호출 시 이미 적재된 상품을 건너뛴 결과입니다.

![카탈로그 최초 적재](data/img/6-1.png)

![카탈로그 재호출 및 스킵](data/img/6-2.png)

#### 7. 모델코드 하이브리드 검색

`POST /v1/recommend/search/hybrid`에서 `16ZD90SP-KR0193`을 검색한 결과입니다.

![모델코드 하이브리드 검색 결과](data/img/7.png)

#### 8. 활동 로그 기반 개인화 추천

`POST /v1/recommend/personalized`에서 검색어, 클릭한 상품, 예산을 입력하고 추천 사유와 한 줄 사양을 확인합니다.

![개인화 추천 결과](data/img/8.png)

### 정량 평가 및 회귀 검증

#### 9. Golden QA 평가셋

`GET /v1/evaluations/dataset`에서 `exact_keyword`, `single_hop`, `multi_hop` 문항을 조회합니다.

![Golden QA 평가셋 조회](data/img/9.png)

#### 10. RAGAS 기준선 평가

`POST /v1/evaluations/run`을 `vector_only` 모드로 실행해 Context Precision, Context Recall, Faithfulness, Answer Relevancy와 진단 결과를 확인합니다.

![RAGAS 기준선 평가 및 진단](data/img/10.png)

#### 11. 파이프라인 회귀 검증

`POST /v1/evaluations/regression`에서 `vector_only`와 `hybrid_rerank`의 평균 점수, `improvement_delta`와 `regression_passed`를 비교합니다.

![RAGAS 회귀 검증 결과](data/img/11.png)
