# Qwen3-Embedding-0.6B 표본 검색 비교 실험

2026년 12월 1일, 기본 의미 검색 모델을 `minishlab/potion-base-8M`(Model2Vec 256차원)에서 **`onnx-community/Qwen3-Embedding-0.6B-ONNX`(1,024차원, INT8 ONNX)**로 교체한 뒤, 기존 임베딩 비교와 동일한 180문서 표본·개발 30문항에서 검색 성능을 측정했다. [집계 JSON](qwen3-embedding-pilot30-summary.json) · [임베딩 구현](../src/enterprise_agent/embeddings.py) · [비교 실행기](overall80_embeddings.py)

**핵심 결과:**
- **Dense(벡터 단독) Recall:** `Model2Vec` 대비 전 구간이 크게 상승했다. Recall@1 **38.89% → 51.85% (+12.96%p)**, Recall@5 **64.81% → 75.93% (+11.12%p)**, Recall@10 **72.69% → 80.09% (+7.40%p)**, Recall@20 **76.39% → 80.09% (+3.70%p)**.
- **Hybrid(FTS + Dense, RRF k=60) Recall:** Recall@5가 **66.67% → 75.93% (+9.26%p)**로 올랐고, Recall@20은 **80.09%**로 `Model2Vec`·`BGE-M3`와 동률이며 같은 구조 청킹 조건의 `OpenAI text-embedding-3-small`(76.39%)을 앞섰다.
- **이진 해밍 양자화(Binary HNSW) 보존율:** 정확한 코사인 상위 50개가 이진 해밍 후보 상위 200·400·800개 안에 남은 비율이 **97.40% / 99.47% / 99.93%**로, `Model2Vec`(76.67% / 91.27% / 98.60%)보다 양자화 손실이 대폭 줄었다.
- **CPU 실행 속도:** 같은 1,382청크 + 30질의 기준 **596.1초**(약 10분)로 `BGE-M3 INT8`(822.5초)보다 **27.5% 빨랐다**.

---

## 모델별 Recall 비교 (180문서, 구조 청킹 `title_body`)

모든 모델은 동일한 180문서, 동일한 구조 청킹(1,382청크, 1,200자·겹침 160자), 동일한 PostgreSQL 영어 FTS 후보(상위 50청크), 동일한 RRF 상수 60으로 비교했다. 집계 분모는 원래 정답 문서 ID가 지정된 개발 **27문항**이다(정답 문서가 모두 표본 밖인 3문항과 일부만 있는 4문항 포함). 유료 API 호출은 0회다.

### 1. Dense (벡터 단독)

| 모델 (`title_body`, 구조 청킹) | 차원 | Recall@1 | Recall@5 | Recall@10 | Recall@20 | 소요 시간 |
|---|---:|---:|---:|---:|---:|---:|
| **Qwen3-Embedding-0.6B (INT8 ONNX)** | 1,024 | **51.85%** | 75.93% | **80.09%** | **80.09%** | 596.1초 (로컬 CPU) |
| Model2Vec `potion-base-8M` | 256 | 38.89% | 64.81% | 72.69% | 76.39% | 0.1초 (로컬 CPU) |
| BGE-M3 (INT8 ONNX) | 1,024 | **51.85%** | **76.39%** | **80.09%** | **80.09%** | 822.5초 (로컬 CPU) |
| OpenAI `text-embedding-3-small` | 1,536 | **62.96%** | 75.93% | 76.39% | 76.39% | 9.1초 (API) |

### 2. Hybrid (FTS + Dense, RRF 상수 60)

| 모델 (`title_body`) | 청킹 | Recall@1 | Recall@5 | Recall@10 | Recall@20 |
|---|---|---:|---:|---:|---:|
| **Qwen3-Embedding-0.6B (INT8 ONNX)** | 구조 | **51.85%** | **75.93%** | 76.39% | **80.09%** |
| Model2Vec `potion-base-8M` | 구조 | **51.85%** | 66.67% | **80.09%** | **80.09%** |
| BGE-M3 (INT8 ONNX) | 구조 | **51.85%** | 74.54% | 76.39% | **80.09%** |
| OpenAI `text-embedding-3-small` | 구조 | 48.15% | **76.39%** | 76.39% | 76.39% |
| OpenAI `text-embedding-3-small` | 문자 | **51.85%** | 70.83% | **80.09%** | **80.09%** |

동일한 FTS 단독 기준선의 Recall@1/5/10/20은 `51.85% / 59.26% / 68.52% / 72.69%`였다. Qwen3는 Dense 단독으로 이미 R@10 `80.09%`에 도달했으나, 동일 비중 RRF(k=60)에서 FTS가 놓친 `qst_0298`(`semantic`, Dense R@10 `1.00`, FTS R@10 `0.00`) 1건이 10위 밖으로 밀리며 Hybrid R@10이 `76.39%`가 됐다(R@20에서는 `1.00` 복구).

---

## 이진 해밍 양자화(Binary HNSW) 보존율

전체 511,958문서 색인([corpus_vectors.py](../src/enterprise_agent/storage/corpus_vectors.py))은 pgvector 이진 해밍 HNSW로 상위 후보를 먼저 추린 뒤 원문 임베딩으로 코사인 재정렬을 수행한다. 30개 질의에서 정확한 코사인 상위 50청크가 이진 해밍 후보 안에 보존된 비율은 아래와 같다.

| 모델 | 해밍 상위 200 | 해밍 상위 400 | 해밍 상위 800 |
|---|---:|---:|---:|
| **Qwen3-Embedding-0.6B (1,024-bit)** | **97.40%** | **99.47%** | **99.93%** |
| Model2Vec `potion-base-8M` (256-bit) | 76.67% | 91.27% | 98.60% |

1,024비트 이진 표현에서는 해밍 상위 200개만 조회해도 정확 코사인 상위 50개의 **97.40%**, 상위 800개 기준 **99.93%**가 보존된다.

---

## 문항별 변화 (`Qwen3` vs `Model2Vec`)

- **Dense Recall@10:** 2문항 개선, 25문항 동일, **0문항 하락**
  - `qst_0054` (`basic`, 새 lattice scheduler 배포 결정): Dense R@1/5/10 모두 `0.00 → 1.00`
  - `qst_0300` (`semantic`, 내부 라우팅 성능 메모): Dense R@10 `0.00 → 1.00`
- **Dense Recall@5:** 3문항 개선(`qst_0054`, `qst_0169`, `qst_0173`), 24문항 동일, **0문항 하락**
- **Hybrid Recall@5:** 3문항 개선, 24문항 동일, **0문항 하락**
  - `qst_0108` (`basic`, KV 캐시 메모리): `0.00 → 1.00`
  - `qst_0300` (`semantic`): `0.00 → 1.00`
  - `qst_0417` (`conflicting_info`, 백업 매니페스트 서명 권장): `0.00 → 0.50`
- **Hybrid Recall@10:** 0문항 개선, 26문항 동일, 1문항 하락(`qst_0298`, Dense 단독은 `1.00`이었으나 FTS 0.00과 동일 비중 RRF 결합 시 10위 밖)

---

## 구현 조건과 전체 51만 문서 확장 시 고려 사항

- **모델과 리비전:** `onnx-community/Qwen3-Embedding-0.6B-ONNX` (`c25a394dd583836952667c12f008335071b3f43d`), `onnx/model_int8.onnx` (613.5 MB) + `tokenizer.json`.
- **인코딩 정책:** 질의에는 Qwen3 공식 검색 지시문(`Instruct: Given a web search query, retrieve relevant passages that answer the query\nQuery:<질의>`)을 자동 적용하고, 문서는 `title_body` 원문 그대로 입력한다. `last_hidden_state`의 마지막 토큰(`<|endoftext|>`)을 풀링하고 Matryoshka 차원(`EMBEDDING_DIMENSIONS <= 1024`) 절단 후 L2 정규화한다. INT8 동적 양자화의 배치 이웃 의존성을 없애기 위해 시퀀스 단위(배치 1)로 인코딩하며, 입력 순서를 뒤집었을 때 최대 절대 오차 `0.0`을 확인했다.
- **전체 511,958문서(2,730,294청크) 재색인 소요 시간:** Apple M3 (8 GB RAM) CPU 2스레드 실측 처리량은 평균 1,084자 실제 청크 20개 기준 **2.65청크/초**(청크당 0.38초)였다. 전체 273만 청크를 이 CPU로 단일 색인하면 약 **286시간(약 12일)**이 걸리며 디스크 여유 공간도 추가로 필요하다. 따라서 전체 코퍼스 Qwen3 재색인은 **NVIDIA GPU(예: RTX 3060 12 GB CUDA FP16 배치, 예상 3~7시간)** 또는 클라우드 GPU에서 한 번 구축하는 것을 권장한다.
- **한계:** 이번 측정은 180문서 표본의 검색(Recall) 비교이며, 전체 511,958문서에서의 Qwen3 재색인 후 Recall 및 공식 답변 Overall 점수는 별도 측정이 필요하다.

---

## 재현 방법

```bash
export DATABASE_URL=postgresql:///enterprise_rag_phase12_sample
export HF_HUB_OFFLINE=1
export EMBEDDING_PROVIDER=qwen3 EMBEDDING_INPUT=title_body EMBEDDING_DIMENSIONS=1024
.venv/bin/python experiments/overall80_embeddings.py structure
```

단위 테스트(실제 캐시된 Qwen3·MiniLM·mDeBERTa 모델 포함) 117개와 PostgreSQL 통합 테스트 36개(총 **153개**) 통과를 확인했다 (`4ecce8b`).
