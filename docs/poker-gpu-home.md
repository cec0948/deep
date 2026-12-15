# 집 PC에서 기존 포커 모델 이어가기

대상은 Windows 11 x64와 RTX 4070이다. 2026년 12월 14일에 선택한 실전 모델 `river-response`와 시드 342·343·344를 담았다. 원본 모델과 복구 표본이 들어 있으므로 ZIP과 압축을 푼 폴더는 비공개로 보관한다. GitHub 소스만 내려받으면 가중치가 들어 있지 않다.

## 처음 실행

1. ZIP을 집 PC의 짧은 경로에 **전체 압축 해제**한다. 예를 들어 `C:\Poker\choihome-poker` 안에 `inputs`, `manifest.json`, `run_choihome.cmd`가 함께 있어야 한다. 동기화 폴더는 피한다.
2. NVIDIA 드라이버를 최신 상태로 두고 시스템 드라이브에 여유 공간 12 GB 이상을 권장한다. `run_choihome.cmd`를 더블클릭한다. 인터넷으로 uv, Python 3.12, PyTorch 2.9.1 CUDA 12.8 등 고정한 패키지를 사용자 전용 환경에 설치한다. PyTorch 다운로드만 약 2.86 GB다. 별도 CUDA Toolkit이나 관리자 권한은 필요하지 않다.
3. 첫 실행은 세 시드의 기존 플레이를 점검한 뒤 시드 342로 여섯 좌석을 한 번씩 돌아 총 6회 학습한다. 첫 회에는 같은 표본을 CPU에서도 학습해 신경망 학습 시간만 비교한다. CPU 비교본은 버린다. CUDA 검사가 실패하면 중단한다.
4. 끝나면 콘솔에 출력된 `runs\실행명\result.json`을 확인한다. 같은 폴더에서 다음에 더블클릭하면 **가장 최근 시드 342 실행의 복구본**으로 6회 더 학습한다. 이전 실행이 미완료이면 자동 재시도하지 않는다.

학습 없이 설치와 실전판 검사만 하려면 PowerShell에서 압축을 푼 폴더를 열어 아래 명령을 사용한다.

```powershell
.\setup_choihome.cmd
.\play_choihome.cmd --check
.\run_choihome.cmd --check --continue-latest
```

마지막 명령은 CUDA 연산과 해당 시드의 모델·표본 복원까지 검사한다. NVIDIA 드라이버가 인식되지 않으면 `nvidia-smi`를 확인한다. DLL 로드 오류가 나면 Microsoft Visual C++ 2015–2022 x64 재배포 패키지 설치 상태를 확인한다. 패키지 환경은 `%LOCALAPPDATA%\ChoiHomePoker\cu128-v1`에만 만든다.

## 플레이와 학습 후보 구분

`play_choihome.cmd`는 기본으로 **기존 실전판**을 쓴다. 6인 100 BB, 블라인드 50/100인 자체 게임의 JSONL 요청을 표준 입력으로 받고 한 줄씩 응답한다. 아래 예시는 같은 패를 원본과 집에서 학습한 최신 후보에 각각 묻는다. 후보가 없으면 두 번째 명령은 오류로 끝난다.

```powershell
$hand = '{"hero":3,"button":0,"hole":["As","Kh"],"board":[],"actions":[],"seed":42}'
$hand | .\play_choihome.cmd
$hand | .\play_choihome.cmd --latest
```

`--seed`는 모델을, 요청 안의 `seed`는 행동 추첨을 지정한다. 다른 거리에서는 현재까지의 공용 카드와 순서대로 모든 행동을 보낸다. 예를 들어 레이즈는 `{"seat":3,"kind":"raise","to":225}`처럼 해당 거리 누적 칩 수를 쓴다. `trial`, `postflop_sha256`, `policy_source`로 어느 후보와 보정이 쓰였는지 구분한다. 집에서 학습한 모델은 자동으로 실전판에 반영되지 않는다.

## 다른 시드 또는 특정 저장 시점

아래는 각각 독립된 명령이다. 직접 옵션을 지정하면 `--continue-latest` 또는 `--resume`을 넣어야 이어진다. 둘 다 생략하면 원본에서 별도 분기를 만든다. 실제 폴더 이름으로 바꿔 실행한다.

```powershell
.\run_choihome.cmd --seed 343 --rounds 6 --continue-latest
.\run_choihome.cmd --seed 344 --rounds 6 --continue-latest
.\run_choihome.cmd --seed 342 --rounds 6 --resume ".\runs\실행명-seed-342"
.\play_choihome.cmd --seed 342 --checkpoint ".\runs\실행명-seed-342"
```

저장된 후보를 옮길 때는 원래 ZIP에서 푼 파일들과 해당 실행 폴더 전체를 함께 보관한다. 파일을 덮어쓰거나 서로 다른 버전·시드를 섞지 않는다. 한 실행당 한 번, 마지막 회차에서 약 30 MB를 추가 저장한다. 이 도구는 파일을 외부에 업로드하거나 기존 백업을 삭제하지 않는다.

## 이어받는 범위와 결과 해석

- 기존 480회 신경망, 별도로 학습한 프리플롭, 플롭 첫 결정 보정, 리버의 확정 손해 방지 및 학습된 보정 4단계를 함께 불러온다. 자동 검사에는 서로 다른 시드의 프리플롭부터 리버까지 110개 판단이 들어 있다. 클라우드의 선택 행동, 보정 출처, 행동별 확률을 비교한다.
- 새 자기대전의 여섯 좌석 모두 이 전략으로 행동한다. 포스트플롭 신경망을 매 회 갱신해 다음 회부터 반영한다. 프리플롭, 플롭 보정망과 리버 보정 계수는 고정한다. 기존 학습을 바탕으로 만든 새 분기이며 과거 실험의 모든 이력과 평균 전략을 재현하지 않는다.
- CPU가 게임 진행, 행동 확률 계산, 표본 생성을 처리한다. 매 회 256회 탐색하고 512개씩 768번 GPU로 갱신한다. 시드별로 좌석당 10만 표본, 총 60만 표본과 난수 상태를 이어받는다. 빅블라인드 과거 자료 23,545건은 수치 검사용이다. 실전에 채택되지 않은 후보는 플레이 경로에 연결하지 않는다.
- `progress.json`에는 각 회의 보정 사용 횟수, 표본 수, 소요 시간과 손실이 기록된다. 저장한 가중치와 표본을 다시 읽고 복원된 후보의 응답까지 확인한 뒤 `result.json`이 생긴다. `first_fit_speedup`은 첫 회 신경망 학습만의 속도 비율이다. 손실 감소나 저장 성공만으로 실력 향상을 판단할 수 없다. 별도 미사용 카드와 여러 상대에 대한 평가가 필요하다.

## 원본 환경에서 다시 내보내기

선택된 비공개 자산과 검증용 엔진이 있는 클라우드 저장소에서만 실행한다. 원본 파일은 변경하지 않는다.

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 /workspace/.venvs/fullhouse/bin/python scripts/prepare_poker_gpu.py /workspace/shared/downloads/choihome-poker.zip
```
