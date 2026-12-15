# 여기서 작업 이어가기

2026-12-16 [Windows에서 실전 모델을 이어 쓰고 GPU로 학습하는 방법](poker-gpu-home.md)을 추가했다. 현재 선택 모델은 아래 12월 14일의 `river-response`다. 비공개 ZIP은 세 시드의 프리플롭·플롭·리버 보정과 표본 180만 건을 포함한다. 집 PC의 첫 시도는 342번 시드로 6회 학습하며 후보는 따로 보관한다. 이미 실행한 폴더가 있다면 그 폴더의 `runs`와 `result.json`을 먼저 확인한다.

클라우드 CPU에서 원본과 이식판을 비교해 고정 검사 110개와 무작위 225핸드의 2,881개 판단에서 선택 행동과 확률이 일치했다. 342번 시드로 2회를 한 번에 실행한 경우와 1회씩 저장·복원한 경우에 최종 가중치, 표본과 난수 상태가 일치했다. 이 실행은 복원 검사이며 실력 평가와 Windows GPU 실측은 별도로 남아 있다.

2026-12-14 [상대의 과거 행동을 활용한 빅블라인드 학습과 후속 검증](poker-blind-history-20261214.md)까지 마쳤다. 두 평가 모두 주요 상대의 채택 조건을 통과하지 못해 플레이는 기존 리버 보정 모델을 유지한다. 실험용 상대 기록 입력 형식과 선택 모델 실행 명령은 링크에 있다.

2026-12-14 기준으로 [학습 계획, 실력 변화와 현재 모델 실행 방법](poker-learning-plan-20261214.md)을 먼저 확인한다. 실행할 때는 해당 문서의 백엔드와 정책 파일을 함께 지정한다.

2026-12-08 [리버 베팅 후속 학습](poker-river-checked-bet-20261208.md)에서는 두 후보 모두 채택 기준에 미달해 당시 12월 1일 전략을 유지했다.

2026-12-01의 선택 모델과 실행 명령은 [리버 콜·폴드의 칩 수익 학습과 독립 검증](poker-river-value-step-20261201.md)에 있다. 과거 실행을 이어볼 때는 [날짜별 학습 기록](retraining-20261112.md)에서 해당 실행을 찾는다.

2026-11-10 당시에는 [60→120회 제한 연장](compact-continuation.md)을 시작했다. 실행은 `artifacts/compact-v4/20261110T085438491435Z`다. **세 seed 모두 기존 전체 checkpoint에서 재개하고, 새 카드로 60회와 120회를 함께 평가한다. 총 예정 504,000핸드다.** `python scripts/compact_status.py`와 실행 폴더의 `campaign-status.json`을 먼저 확인한다. 살아 있는 supervisor·worker를 중복 실행하지 않는다. 완료되면 `progress-decision.json`의 사전 조건과 상대별 성적을 확인해 다음 제한 구간을 판단한다. 아래 60회 결과는 비교 기준으로 보존한다.

2026-11-10 최신 방향: 사용자 요청으로 **작은 신경망 기반 Deep CFR를 계속 사용한다.** [새 학습·평가 결과](compact-training-results.md)의 세 seed×60회, 본 평가 432,000핸드와 추가 탐색 12,000핸드를 완료했다. UTG AA 폴드와 root fitting을 보강했고 공개 상대에서 30→60회 개선을 확인했다. 두 seed는 여전히 공개 상대에 지며 최고 seed도 기존 모델 대비 우월성이 미확인이다. 프로그램 실행은 가볍지만 프로급 강도를 검증한 것은 아니다. 실제 상태는 `python scripts/compact_status.py`와 `artifacts/compact-v4/current.json`을 확인한다. 다음은 후속 상황의 regret fitting·상대 일반화 검토이며 같은 설정의 장기 연장은 결과를 근거로 판단한다. 아래 11-09 기록은 이전 실험이다.

## V4 60회 완료 실행과 백업

완료 실행은 `artifacts/compact-v4/20261110T022413561323Z`다. 상태와 결과를 확인한다.

```bash
cd /workspace/deep
python scripts/compact_status.py artifacts/compact-v4/20261110T022413561323Z
python scripts/summarize_compact.py artifacts/compact-v4/20261110T022413561323Z
```

`launch: complete`, 각 seed의 `checkpoint_iteration: 60`이 정상이다. 완료 실행을 재개하거나 중복 학습하지 않는다. 실제 프로그램 호출법과 CPU/RAM 측정은 [V4 결과](compact-training-results.md)에 있다. 기본 모델은 교체하지 않았다.

백업 `artifacts/exports/compact-v4-20261110T022413561323Z.tar.gz`는 약 289MB이며 세 seed의 전체 모델·버퍼·RNG와 결과를 포함한다. [크기·SHA-256](../reports/compact-v4/20261110T022413561323Z/backup.json)을 확인한다. **환경이 사라져도 보존하려면 별도로 내려받아야 한다. GitHub에는 큰 모델과 checkpoint가 없다.** 새 환경의 저장소·고정 의존성을 준비한 뒤 이 archive를 프로젝트 루트에 푼다. 과거 연구와 기준 모델 평가 재실행에는 V3 백업도 필요하다.

다음 담당자는 [연장 계획](compact-continuation.md), [V4 결과](compact-training-results.md), `reports/compact-v4/20261110T022413561323Z/summary.json`을 먼저 읽는다. 공개 상대에서의 30→60회 개선, 두 seed의 최종 손실, 약한 전체 시간 혼합, 초기 UTG AA limp를 함께 고려한다. 현재 120회까지 설정을 유지한 연장이 진행 중이다. 이 실행이 끝나기 전에 성적에 따라 학습 설정을 바꾸지 않는다.

새 대화에서 사용할 요청:

> `/workspace/deep/docs/continue-work.md`와 `docs/compact-continuation.md`를 읽으세요. 60→120회 연장 실행의 실제 상태를 먼저 확인하고 살아 있는 작업을 유지하세요. 완료되면 원시 대전 결과와 `progress-decision.json`을 확인하고, 사전 조건을 근거로 다음 구간을 판단하세요. 기존 모델과 원시 결과를 보존하고 통과 기준을 유지하세요.

## 이전 V3와 검증 기록 — 현재 실행 지침 아님

[이전 학습기 검증 결과](learning-validation-results.md)의 두 후보는 6인 replay에서 실패했다. 이후 V4의 별도 첫 행동 전문가가 고정 replay와 작은 게임의 기준을 모두 통과했다. `scripts/check_learning_gates.py`는 이전 실험용이며, 현재 gate는 `reports/learning-validation/20261110T015233258042Z/`를 확인한다.

목표는 자체 프로그램에서 실행하는 6인·100BB 포커 AI다. **[V3의 새 버퍼 3-seed×120회 학습과 288,000핸드 평가를 완료했다](fullhouse-v3-results.md).** 규칙·특징·평균 전략 fitting을 수정해 기존 평균 전략보다 개선됐지만 60→120회의 일관된 이득은 미확인이다. 같은 학습의 advantage 정책이 더 강했으며 seed 42가 다음 독립 평가 후보다. 기본 모델은 유지한다. V2 600회 실행은 [원인 조사](fullhouse-regression-diagnosis.md)와 비교용으로 보존한다. 프로급 강도는 미검증이다.

## 현재 상태와 재개

```bash
cd /workspace/deep
python scripts/train_fullhouse_v3.py status
```

`artifacts/fullhouse-v3/current.json` → 실행 폴더의 `status.json`이 실제 상태다. 문서에 적힌 진행 숫자는 스냅샷이다. `running`이며 `alive: true`이면 그대로 둔다. `complete`이면 `results.json`을 분석한다. 환경이 종료되어 프로세스가 사라진 중단 실행만 재개한다.

```bash
python scripts/train_fullhouse_v3.py resume
```

중복 실행을 거절하며, 실행 잠금과 PID 시작 시각을 함께 확인한다. 구간 완료 시점은 12 → 60 → 120회다. 상태의 `committed`는 supervisor가 확인한 **구간 완료** 반복 수, `latest`는 최근 진단 로그다. 이 둘 사이에도 매 12회 `latest.pt`가 저장되며 재개는 그 전체 checkpoint부터 진행한다.

각 seed는 단일 CPU worker/thread이며 세 seed를 병렬 처리한다. 회당 regret root 256개, regret 512×128, strategy 512×512 fitting이다. 시간 가중치 horizon은 600, 이번 실행 종료점은 120이다. 학습 후 두 상대 풀에 12개 후보를 각 2,000 deals×6좌석으로 자동 평가한다. 총 예정 288,000핸드이며 후보별 결과를 모두 보존한다.

학습 소스는 실행 폴더의 `source/`에 고정되어 있다. supervisor·평가기·runtime·비교 모델·엔진의 SHA-256도 저장한다. 실행 중 이 파일들을 바꾸면 다음 구간의 검사를 거절한다. 과거 V2 checkpoint로 V3 학습을 재개하지 않는다.

완료한 평가를 원시 로그부터 검산하고 Git용 결과를 만들려면:

```bash
python scripts/summarize_fullhouse_v3.py
```

원시 평가·적합도·설정·해시와 요약은 `reports/fullhouse-v3/RUN_ID/`에 저장한다. 이전 중간 규모 실행은 `python scripts/train_fullhouse_medium.py status`로 확인할 수 있지만, **기존 규칙 오류가 있는 V2 학습을 연장하지 않는다.**

## Git과 checkpoint 백업

Git에는 고정 upstream 준비·패치·규칙 oracle·JSON runtime·학습 및 평가 실행기·검사·문서·압축 원시 대전 로그를 보존한다. `.cache/`, `artifacts/`, venv, 모델·reservoir는 Git에 포함하지 않는다. upstream 라이선스는 [THIRD_PARTY_NOTICES.md](../THIRD_PARTY_NOTICES.md)에 있다.

최신 V3 백업 도구:

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  /workspace/.venvs/fullhouse/bin/python scripts/export_fullhouse_v3.py
```

생성 파일은 `artifacts/exports/fullhouse-v3-TIMESTAMP.tar.gz`, 이름·용량·SHA-256·seed별 저장 반복 수는 `reports/fullhouse-v3-export.json`과 해당 archive 옆 `.json`에 기록된다. **archive는 현재 환경의 로컬 파일이다. 환경이 사라져도 보존하려면 별도로 내려받아야 한다. GitHub 푸시는 큰 checkpoint 백업을 대신하지 않는다.**

백업에는 다음이 들어간다.

- 세 seed의 전체 모델·reservoir·CPU RNG·설정이 담긴 `latest.pt`.
- 저장 시점 이하 모델, 고정 학습 소스·설정·진단·검증 gate.
- 이번 실행에서 별도로 보존한 세 seed의 60회 전체 버퍼 checkpoint와 해시.
- 자동 평가에 필요한 기존 120·600회 모델, 공개 모델, equity 데이터, NoRegrets 1M blueprint, 원래 bridge binary와 라이선스 고지.
- PID를 제거한 복원용 상태와 파일별 SHA-256 manifest.
- 완료 실행이면 대전 로그·평가 결과도 포함한다. 진행 중 snapshot이면 평가는 재실행하도록 초기화한다.

실행 중에도 한 번 연 atomic checkpoint inode를 복사하므로 seed별 저장 시점은 일관된다. 서로 다른 seed가 같은 반복까지 도달하지 않았어도 각각 정확히 재개할 수 있다. 별도 NoRegrets의 큰 학습 checkpoint는 포함하지 않는다. 기존 V2 600회 백업은 [이전 백업 정보](../reports/checkpoint-export.json)에 있다.

## 새 환경에 복원

현재 bundle은 **Debian 13, glibc 2.41, Linux x86_64, Python 3.12, `/workspace/deep` 경로**를 기준으로 한다. CPU·라이브러리가 바뀌면 bit 단위 재현을 보장하지 않는다. 먼저 저장소와 고정 Fullhouse 의존성을 준비한다.

```bash
git clone --branch codex/poker-ai-handoff-20261106 https://github.com/cec0948/deep.git /workspace/deep
cd /workspace/deep
bash scripts/setup_fullhouse.sh --training
/workspace/.venvs/fullhouse/bin/python -m pip install pytest==8.4.2
```

별도로 보관한 archive를 옮기고 metadata의 SHA-256과 비교한 후 프로젝트 루트에 푼다.

```bash
resume_archive=/path/to/fullhouse-v3-TIMESTAMP.tar.gz
sha256sum "$resume_archive"
# archive 옆 .json 또는 reports/fullhouse-v3-export.json의 sha256과 비교
tar -xzf "$resume_archive" -C /workspace/deep
python scripts/train_fullhouse_v3.py status
```

완료 bundle은 분석·비교용으로 사용할 수 있다. 미완료 bundle만 `python scripts/train_fullhouse_v3.py resume`으로 재개한다. 정확 재개에는 **`latest.pt`**가 필요하다. 버퍼 없는 `iter_XXXXX.pt`나 추론용 `.npz`로는 RNG와 reservoir를 복구할 수 없다. hash 검사 실패는 버전·복원 파일을 확인해 해결하며 검사를 무조건 해제하지 않는다.

다른 플랫폼에서 Rust binary를 다시 빌드할 때는 [JSON API 안내](json-api.md)의 고정 NoRegrets commit과 Rust 1.90.0을 사용한다. oracle·전체 회귀 검사를 새 환경에서 실행하려면 NoRegrets 원본과 별도 smoke 모델 등 기존 검사 자산도 준비해야 한다. V3 훈련 재개용 bundle이 프로젝트의 모든 과거 실험 자산을 포함하는 것은 아니다.

## 이전 V3 작업 순서

1. 상태를 먼저 확인하고 기존 실행이 살아 있으면 유지한다.
2. V3 구현 문서와 완료 결과를 읽는다. 승률뿐 아니라 세 학습 seed의 편차, 평균 전략 적합도, 60→120회 paired 차이를 확인한다.
3. [학습기 검증 결과](learning-validation-results.md)를 읽는다. 고정 버퍼의 예산·상태 균형 비교는 이미 완료했다. AA만 보고 개선됐다고 판단하지 않는다. 현재 작은 게임에서 통과한 후보를 회귀 기준으로 삼고, 6인 표적 수집의 변동성과 여러 상태를 함께 fitting하는 문제를 다음에 개선한다. 같은 후보가 두 검증을 모두 통과해야 제한된 새 6인 실험으로 진행한다.
4. 51개 요약 특징의 imperfect recall, 공유 신경망 근사와 6인 균형 수렴은 별도 이론 쟁점으로 남긴다.

이전 실험 당시 요청(현재 요청으로 사용하지 않음):

> `/workspace/deep/docs/continue-work.md`와 `docs/learning-validation-results.md`를 읽으세요. 고정 6인 replay 검증은 실패했고, 조건부 평균 방식의 Kuhn 검증은 통과했습니다. 기존 증거와 체크포인트를 보존하며 regret 표적 수집의 변동성과 공유 fitting을 개선하세요. 사전 기준을 유지하고 같은 방식이 두 검사를 모두 통과했을 때 제한된 6인 실험으로 진행하세요.
