# Hybrid RAG 답변 검증 개선 실험

2026년 11월 23일, EnterpriseRAG-Bench 30문항에서 기존 검증기와 개선 검증기에 **같은 검색 결과와 같은 답변 초안**을 넣었다. Onyx 공식 평가기로 채점한 **Overall은 10.00점에서 20.00점으로 올랐다**. 정답으로 인정받은 문항은 3개에서 7개로 늘었다. 개선 검증기로도 22문항은 보류했다. [측정값과 문항별 결과](verifier-paired30-summary.json)

## 무엇을 바꿨나

1. **원문과 주장의 관계를 판정하는 모델.** CPU에서 실행하는 동일한 mDeBERTa 모델의 비양자화 FP32 그래프를 선택했다. 기존 INT8 그래프는 같은 문장을 넣어도 배치 안의 이웃 문장에 따라 채택 여부가 바뀌었다. 지지 기준은 기존과 같이 함의 점수 **0.50 초과**, 모순 기준은 **0.90 이상**이다. 숫자·약어와 인용 위치도 계속 검사한다. [근거 판정](../src/enterprise_agent/validation/support.py) · [모델 로딩](../src/enterprise_agent/validation/entailment.py)
2. **탈락한 주장 재작성.** 원문 인용이 있고 확인된 상충이나 초안의 분쟁 표시가 없을 때, 지지 점수·숫자·약어 검사에서 탈락한 주장을 모아 `gpt-5.4-mini`에 한 번 보낸다. 한 문장에 여러 주장이 있으면 나눌 수 있다. 각 후보는 기존 주장의 뜻과 숫자·약어를 보존해야 하며, 기존 인용 원문과 다른 검색 근거의 반증 검사를 다시 통과해야 한다. 일부가 살아나면 부분 답변을 반환한다. [재작성과 재검증](../src/enterprise_agent/generation/recovery.py)
3. **탈락 원인 추적.** 실험 기록에 최초 초안, 문서·청크 ID, 발췌 구간, 주장별 탈락 사유, 인용별 지지·모순 점수, 재작성 전후 문장을 저장한다. 사용자 응답에는 검증을 통과한 주장, 원문 인용, 근거 충돌과 제한 사유, 호출 사용량을 담는다. [답변 처리](../src/enterprise_agent/generation/service.py)

## 30문항 결과

| 공식 지표 | 기존 INT8 | FP32만 적용 | FP32와 재작성 | 기존 대비 최종 변화 |
|---|---:|---:|---:|---:|
| Overall Score | 10.00 | 18.33 | **20.00** | **+10.00점** |
| Answer Correctness | 10.00% | 20.00% | **23.33%** | +13.33%p |
| Answer Completeness | 14.06% | 19.89% | **21.56%** | +7.50%p |
| Document Recall | 68.98% | 68.98% | 68.98% | 0.00%p |
| Invalid Extra Docs | 평균 4.22개 | 평균 4.22개 | 평균 4.22개 | 0.00개 |

Overall은 정답으로 인정된 문항의 완전성을 합산해 전체 문항 수로 나눈다. 오답은 그 문항의 Overall 기여도가 0이다. 새로 정답이 된 문항은 마켓플레이스 온보딩(`qst_0004`, 완전성 100%), 구독 권한 동기화 지연(`qst_0070`, 100%), GPU 롤아웃 일정(`qst_0173`, 50%), 스냅샷 복구 시간(`qst_0026`, 50%)이다. 이 네 문항이 합쳐서 10.00점을 더했다. 두 조건 모두 정보가 없는 질문 3개에서 보류가 정답으로 인정됐다. [공식 집계식](https://github.com/onyx-dot-app/EnterpriseRAG-Bench/blob/d36685e273713975ee20299bbf1ab64165575b3c/src/scripts/answer_evaluation/metrics_based_eval.py#L420)

| 시스템 동작 | 기존 INT8 | FP32와 재작성 |
|---|---:|---:|
| 완전 답변 / 부분 답변 / 보류 | 0 / 3 / 27 | 3 / 5 / 22 |
| 내용을 답변해 공식 정답으로 인정 | 0건 | 4건 |
| 내용을 답변했으나 공식 오답 | 3건 | 4건 |

FP32만 적용한 비교 실험에서 Overall이 8.33점 올랐다. 재작성을 추가하자 29문항의 제출 답변은 같았고, 복구 시간 문항 1개에서 새 문장이 살아나 1.67점이 더 올랐다. 이를 위해 **재작성 모델을 14회 호출했다**.

7문항은 최초 초안부터 주장 수가 0이었다. 검색 결과의 다른 문장이 반대 근거로 판정된 문항도 6개 있었다. 근거 판정 개선 후에도 질문에 다른 대상의 사실을 연결하는 오류가 남는다. 예를 들어 `qst_0280`은 특정 감사 로그의 단기·장기 보존 기간을 물었지만, 답변은 제품 기본 보존 기간 30일을 인용했다. 공식 심사가 요구한 두 값은 90일과 1년이었다. [문항별 판정](verifier-paired30-summary.json)

## 복구 시간 문항에서 실제로 일어난 일

`qst_0026`은 업그레이드 실패 후 스냅샷으로 롤백할 때의 통상적인 서비스 복구 시간을 물었다. 원본 문서 `dsid_c6a6396159964deeb021d646eaaf2b0c`의 발췌문 `E2.5`에는 업그레이드 전 스냅샷이 있으면 통상 수십 분이 걸린다고 적혀 있다.

| 판정 대상 | 원문의 지지 점수 | 결과 |
|---|---:|---|
| 기존 INT8에 원문의 문장을 그대로 입력 | 실제 배치 0.383, 단독 0.336, 다른 혼합 배치 0.683 | 같은 문장이 탈락하거나 통과 |
| 새 FP32에 실제 생성 초안 입력. “지원팀이 말했다”는 표현 포함 | `E2.5` 기준 0.497 | 1차 검증 탈락 |
| 그 표현을 덜어내고 스냅샷 조건과 통상 수십 분을 보존한 문장 | 0.992 | 기존 초안도 이 문장을 0.991로 지지해 최종 부분 답변에 채택 |
| 같은 원문에 ‘수십 분’을 ‘며칠’로 바꾼 대조 문장 | 0.0008 | 보류 |
| 스냅샷 없이도 수십 분 내 복구를 보장한다는 대조 문장 | 0.185 | 보류 |

실제 답변의 공식 판정은 정답, 완전성 50%였다. `enterprise-agent answer --method hybrid`에서도 같은 두 모델 응답을 재생해 실제 PostgreSQL 검색과 CPU 검증을 거친 뒤, 최종 문장·인용·원문 위치까지 일치하는지 확인했다. [실제 초안과 재검증 기록](results/verifier-paired30/candidate/qst_0026.json) · [변형 문장 검사](results/verifier-paired30/qst_0026-end-to-end-probe.json) · [CLI 재현](results/verifier-paired30/cli-replay-qst_0026.json)

## 원문 지지 판정의 오류

설정 선택용과 별도 평가용으로 원문을 각각 6개 작성했다. 원문마다 지지 문장 2개와 수치·대상·조건·순서 등을 바꾼 오답 2개가 있다. 각 쌍을 단독, 기본 배치, 이웃 문장과 순서를 변경한 배치에서 실행했다. 아래의 오탈락·오통과는 기본 배치, 판정 뒤집힘은 세 배치 중 한 번이라도 통과 여부가 달라진 쌍의 수다. [평가 원문과 정오표](verifier-controls.json) · [실행 코드](check_verifier_controls.py)

| 자료 | 모델 | 원문이 지지한 문장 탈락 / 12 | 원문이 지지하지 않은 문장 통과 / 12 | 배치에 따라 판정 뒤집힘 / 24 |
|---|---|---:|---:|---:|
| 설정 선택용 | INT8 | 4 | 2 | 4 |
| 설정 선택용 | FP32 | 0 | 0 | 0 |
| 별도 평가용 | INT8 | 2 | 2 | 3 |
| 별도 평가용 | FP32 | **0** | **1** | **0** |

설정 선택용에서는 FP32 입력을 128토큰으로 패딩해도 판정 결과가 같았다. 세 배치 구성의 합산 실행 시간은 고정 패딩 9.89초, 동적 패딩 3.95초여서 동적 패딩을 채택했다. 설정을 고정한 뒤 실행한 별도 평가용에서 남은 오통과 1건은 ‘유입구를 먼저 닫고 교대 책임자에게 알린다’는 순서를 뒤집은 문장이었다.

## 사용량과 지연

| 신규 OpenAI 호출 | 호출 수 | 입력 토큰 | 출력 토큰 | 표준 단가 환산 |
|---|---:|---:|---:|---:|
| 최초 초안 · GPT-5.4 mini | 30 | 80,836 | 2,229 | US$0.07066 |
| 재작성 · GPT-5.4 mini | 14 | 5,892 | 661 | US$0.00739 |
| 공식 답변 심사 · GPT-5.4 medium | 94 | 25,833 | 8,401 | US$0.19060 |
| **합계** | **138** | **112,561** | **11,291** | **US$0.26865** |

생성·재작성은 입력 캐시 적중 수를 기록하지 않아 입력 전부에 표준 단가를 적용했다. 심사 호출의 보고된 캐시 적중은 0토큰이었다. 이 금액은 이번에 호출한 토큰의 환산액이며, 이전 실험에서 완료한 문서 심사의 비용은 그 실험에 귀속된다. 모델 응답에 기록된 버전은 각각 `gpt-5.4-mini-2026-03-17`, `gpt-5.4-2026-03-05`다. [GPT-5.4 mini 단가](https://developers.openai.com/api/docs/models/gpt-5.4-mini) · [GPT-5.4 단가](https://developers.openai.com/api/docs/models/gpt-5.4)

검색과 최초 초안 생성이 끝난 뒤 검증·필요시 재작성·인용 확인까지의 로컬 경과 시간은 중앙값 **3.17초 → 8.77초**, 95백분위 **9.18초 → 26.86초**였다. 가중치 파일은 약 339 MB에서 1.12 GB로 커졌다. 모델 로딩과 외부 재작성 지연이 포함된 단일 머신 30표본 측정이다. 추가로 실행한 FP32 단독 비교는 로컬 재현 작업과 CPU를 공유했으므로 그 조건에서는 답변 점수만 비교했다.

## 비교 조건과 재현

- PostgreSQL에 적재한 9종 소스의 180문서, 1,248청크를 사용했다. 이전에 고정한 30문항 중 원래 정답 문서가 모두 색인된 문항은 20개, 일부만 있는 문항은 4개, 모두 색인 밖인 문항은 3개, 공식 정보 없음 문항은 3개다. 문서 지표의 분모는 27문항이다. 이 선별 표본의 점수를 전체 500문항에 일반화하기는 어렵다. [표본 선정](phase4-openai-pilot30.md)
- C2 검색기가 PostgreSQL 전문 검색과 `minishlab/potion-base-8M`에서 각각 50청크를 찾고 RRF 상수 60으로 합쳐 상위 10청크를 반환했다. 그 순서에서 중복을 제거한 원본 문서 ID와 최대 6,000자의 발췌를 고정했다. 최초 초안은 문항당 한 번 생성해 공유했다. 이전 파일럿의 Overall 14.17은 독립적으로 생성한 답변을 사용했고, 이번 비교의 대조군은 10.00이다. [고정 실험 실행기](run_verifier_comparison.py)
- 공식 평가기의 문서 보정 결과를 양쪽에 동일하게 적용했다. 동일한 질문·답변·문서 순서·심사 기준이면 기존 판정을 재사용했다. 두 조건의 제출 답변은 22개가 같고 8개가 달랐다. 보류는 모든 문항에서 `Insufficient evidence to answer.`로 제출했다. 기준 답변과 정답 ID는 채점 단계에서 사용했다. [공식 채점 실행기](score_verifier_comparison.py)

기존 검증 버전은 `e7cc126`, 개선 버전은 `9058251`, 벤치마크 버전은 `d36685e273713975ee20299bbf1ab64165575b3c`다. 아래 명령은 프로젝트 루트에서 실행한다. 기존 표본 DB를 `DATABASE_URL`로 연결하고, 로컬 환경에서 `OPENAI_API_KEY`를 설정한다. 공개 벤치마크 체크아웃, 답변·심사 의존성, 검색 모델과 두 검증 그래프가 필요하다. 새 유료 실험은 새 출력 경로를 사용한다.

```bash
run_dir="$PWD/experiments/results/verifier-repeat"
mkdir -p "$run_dir/reference"
git archive e7cc126 src | tar -x -C "$run_dir/reference"
PYTHONPATH="$run_dir/reference/src" .venv/bin/python experiments/run_verifier_comparison.py freeze --output "$run_dir"
.venv/bin/python experiments/run_verifier_comparison.py fp32_only --output "$run_dir"
.venv/bin/python experiments/run_verifier_comparison.py candidate --output "$run_dir"
.venv/bin/python experiments/run_verifier_comparison.py replay --output "$run_dir"
for arm in freeze fp32_only candidate; do
  .venv/bin/python experiments/score_verifier_comparison.py "$arm" --output "$run_dir"
done
```

`replay`는 저장된 초안과 재작성 응답으로 로컬 검증을 다시 실행한다. 개선 버전에서 30문항 모두 최종 응답 전체가 일치했고, 반환한 인용의 문서·청크 ID, 시작·끝 위치와 인용문도 고정 원문과 대조했다. 이전 공식 문서 심사 기록이 없는 환경에서는 채점 실행기가 문서 보정을 한 번 수행해 모든 조건에서 공유한다. 이때 추가 심사 비용이 발생한다. 원문과 상세 호출 기록은 실험의 로컬 출력 디렉터리에 저장한다. [30문항 점수 및 설정 JSON](verifier-paired30-summary.json)

원문·주장 쌍에 대한 실험은 두 그래프를 캐시해 두면 외부 LLM 호출 없이 반복할 수 있다.

```bash
for split in development held_out; do
  for graph in model_quantized model; do
    HF_HUB_OFFLINE=1 .venv/bin/python experiments/check_verifier_controls.py "$split" "$graph" \
      --output "$run_dir/controls-$split-$graph.json"
  done
done
```
