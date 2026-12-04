# DAgger: 정책이 실패하는 상태에서의 전문가 회복 데이터로 fine-tune

공통 파이프라인 (task별 차이는 OpenViTac 쪽 플러그인 하나):

1. **base 평가** (3090, 시뮬레이터, 20 episode, seed 10000부터): 실패 영상과 privileged 상태로 실패 지점 파악.
2. **DAgger 수집** (`examples/openvitac/openvitac_client/policy/openpi_dagger`, seed 20000부터 — 평가 seed와 겹치지
   않게): base 정책을 그대로 실행하다 task 플러그인(`tasks/<task>.py`)이 실패 상태를 감지하면 그 task의 스크립트
   primitive로 전문가가 개입. 모든 프레임 기록 (`dagger/<seed>_<result>.hdf5`: 이미지 4종, state, action, source,
   `event_rule`, `goal`, 플러그인 진단값).
3. **변환** (`examples/openvitac/convert_dagger.py --event-name <name>`): `goal`에 도달한 전문가 회복 구간 + 개입 없이
   성공한 episode만 학습 데이터로. tactile event 라벨 1 = 전문가에게 넘겨진 실패 상태, −1 = 애매(loss 제외), 0 = 나머지.
4. **학습** (B200): `openvtla_<task>_dagger` (BC) / `openvtla_<task>_dagger_event` (+ tactile event head) —
   base 체크포인트에서 5k step fine-tune, base norm stats, 시연:DAgger = 50:50.
5. **평가**: 3090에서 seed 10000부터 20 episode, base와 비교.

플러그인 인터페이스 (`Expert`): `diag(task)` 진단값, `trigger(task, d)` 개입 사유, `recover(task, reason)` 스크립트
회복, `event_rule(d)` 라벨 규칙, `goal_reached(d)` 회복 성공, `reset()`, `after_recover(task)`.

## 수집 설계: 접촉이 결정적인 실패 상태의 회복 데이터 (tactile 관점의 근거와 한계)

이 DAgger는 아무 실패에나 개입하는 일반 DAgger가 아닙니다. **정답 행동이 접촉 상태에 따라 갈리는 순간(contact-critical
failure)만 골라, 그 실패가 시작되는 시점에 개입합니다.** 그 상태부터 전문가 회복과 접촉 상태 라벨을 함께 수집합니다.

### 개입하는 실패 상태

| task | 개입 시점 (실패 상태) | 회복 | 왜 접촉 정보가 필요한가 |
|---|---|---|---|
| empty_can_selection | ① 무거운 캔을 든 채 3 cm 이상 옮김 (`carrying_heavy`)<br>② 빈 캔을 들어 본 뒤 놓기 시작함: 손가락이 0.8 mm 벌어지는 순간, 캔이 아직 손에 있을 때 (`releasing_empty`) | 무거운 캔 내려놓기 → 빈 캔 잡기 → 바구니 / 다시 쥐기 → 바구니 | 두 캔은 겉모습이 같고 들었을 때 젤에 걸리는 하중만 다름 |
| grasp_chip | ① 운반 중 손가락이 0.15 mm 벌어짐 (`slipping`)<br>② 변형률이 파손 기준의 70% 이상 (`over_squeeze`)<br>③ 접시 위에서 너무 빠르게 내려감, 높은 곳에서 놓기 시작<br>r2: episode의 80%에서 운반 중 그립을 0.2–0.3 mm 몰래 풀어 미끄러짐을 일부러 만듦 | 그립 다시 조이기 / 풀었다가 단계적으로 촉각 기준까지 닫기 → 천천히 내려놓기 | 0.1 mm 단위의 그립 변화나 쥐는 힘은 카메라로 보이지 않음 |
| insert_USB | 플러그가 슬롯 입구에서 1.2 mm 이상 어긋난 채 닿음, 또는 15 step 동안 안 들어감 | 1 cm 들기 → 다시 맞추기 → 삽입 | 입구에 걸렸는지는 접촉으로 알 수 있음 (가려져서 카메라로는 애매함) |
| gear_assembly | 빨간 기어가 축 위 2.5–10 mm에서 톱니에 얹혀 내려가지 않음 | 위상 보정 → 쥔 채로 ±2–6° 돌려 맞물리는 위상 찾기(wiggle) → 회전 | 막힘과 안착은 높이 차이 수 mm라 실제로는 카메라로도 구분됨 (아래 한계 참고) |

### tactile 쪽으로 설계된 점

1. **실패 유형 선택:** 무작위 실패가 아니라, 정답을 정하는 정보가 접촉에 있는 순간(무게, 미끄러짐, 과하게 쥠, 걸림)만
   개입 대상으로 정했습니다. 그래서 학습 데이터가 "같은 화면인데 접촉 상태에 따라 정답 행동이 달라지는" 프레임에 몰립니다.
2. **개입 타이밍:** 결과가 이미 보이는 늦은 시점이 아니라, 접촉 변화가 시작되는 시점에 개입합니다.
   - empty_can r1 규칙은 캔이 바닥에 떨어진 뒤 발동해 회복이 0/9였습니다.
   - r2에서 손가락이 벌어지기 시작하는 순간으로 바꾸자 13/13이 됐습니다.
   - chip 미끄러짐도 칩이 떨어진 뒤가 아니라, 그립이 0.15 mm 풀린 시점에 개입합니다.
3. **촉각 라벨 동시 기록:** 프레임마다 접촉 상태 라벨(빈 캔/무거운 캔, 걸림 등)을 함께 저장해, event head와 접촉 상태 토큰
   학습에 씁니다.

### 한계 (그대로 밝혀야 하는 점)

- **판정은 촉각이 아님:** 개입 판정은 촉각 신호가 아니라 시뮬레이터의 정답 상태(privileged state)로 합니다. 전문가 회복도
  대부분 스크립트 동작이고, 촉각을 직접 쓰는 것은 chip의 단계적 촉각 닫기와 촉각 마커 기준 내려놓기뿐입니다.
- **입력 형태와 무관한 데이터:** 데이터 자체는 촉각 전용이 아니어서, vision-only 모델도 같은 데이터로 학습할 수 있습니다.
- **증거는 수집이 아니라 결과에서:** "tactile을 쓰도록 모았다"는 것은 수집 방식만으로는 증명되지 않습니다.
  - 같은 데이터로 학습했을 때 촉각 모델이 vision-only 모델보다 높은지로 보여야 합니다 ([results.md](results.md)).
  - insert_USB: 73% vs 66%.
  - empty_can: 79% vs 70%. 올바른 캔 선택은 82% vs 72%로, 차이가 대부분 무게 판단에서 나옵니다.
  - 따라서 "접촉이 결정적인 순간의 회복 데이터를 모았고, 이 데이터는 촉각이 있을 때 더 잘 활용된다"까지가 주장할 수 있는
    범위입니다.
- **gear 실패 유형:** 카메라로 보이는 상태입니다. 막힘 vs 안착 held-out probe에서 손목 카메라 AUROC는 0.964, 촉각은 0.906입니다.
  - 정책이 잠깐 멈추는 정상 동작도 막힘으로 잡아, 62개 중 57개 episode에 개입했습니다.
  - 그래서 r5는 파란 기어를 ±6° 돌려 막힘 상황을 일부러 만들고, 막히면 먼저 wiggle하는 대조 수집으로 다시 설계했습니다.

논문용 서술:

> "privileged state로 접촉 의존적 실패(contact-critical failure)의 시작 시점을 감지해, 그 상태부터의 전문가 회복과 접촉 상태
> 라벨을 수집했다."

tactile 기여는 같은 데이터로 학습한 tactile DAgger와 vision-only DAgger를 비교해 입증합니다.

## Task별 상태

| task | base (20 ep) | 실패 원인 | 플러그인 / 이벤트 | 데이터 (HF `yrpark/openvitac-openvtla-data`) | 문서 |
|---|---|---|---|---|---|
| insert_USB | 3/20 (100 ep: 24%) | 슬롯 입구에서 어긋난 채 걸림 | `insert_USB` / `jam` | `lerobot/openvitac/insert_USB_dagger_gelsight`, `raw/insert_USB_dagger_r1` | `docs/dagger_insert_USB.md` |
| gear_assembly | 17/20 | 빨간 기어가 축 위 ~4.6 mm에서 톱니에 얹혀 막힌 채 회전 시작 | `gear_assembly` / `blocked` | `lerobot/openvitac/gear_assembly_dagger_gelsight` (r1+r2), 정지 프레임 제거판 `lerobot/openvitac/gear_assembly_dagger_still_gelsight`, `raw/gear_assembly_dagger_r{1,2}` | 아래 |
| grasp_chip | 19/20 (100 ep: 92%) | 충돌 (`impact`), 너무 세게 쥠 (`squeeze`), 운반 중 미끄러짐, 집기 실패 시간 초과 | `grasp_chip` / `impact` | `lerobot/openvitac/grasp_chip_dagger_gelsight` (r1+r2), `raw/grasp_chip_dagger_r{1,2}` | 아래 |
| empty_can_selection | 12/20 | 캔 무게 오판 (빈 캔을 무겁다고 내려놓거나 무거운 캔을 바구니로) | `empty_can_selection` / `empty` (dense) | `lerobot/openvitac/empty_can_selection_dagger_gelsight` (r1+r2), `raw/empty_can_selection_dagger_r{1,2}` | 아래 |

## DAgger 모델 평가 (3090, 20 ep, seed 10000~10019)

HF `yrpark/openvtla-<task>-<dagger|dagger_event>-<r>` 체크포인트 (5k step), base 평가와 같은 task 설정 / seed.

| task | base | dagger r1 | dagger_event r1 | dagger r2 | dagger_event r2 |
|---|---|---|---|---|---|
| insert_USB | 3/20 (100 ep: 24%) | **14/20** | 10/20 | – | – |
| gear_assembly | 17/20 | 8/20 | 5/20 | 3/20 | 6/20 |
| empty_can_selection | 12/20 | 13/20 | 14/20 | **16/20** | 12/20 |
| grasp_chip | 19/20 (100 ep: 92%) | – | – | 19/20 | 19/20 |

- insert_USB: 크게 향상 (15% → 70%).
- gear_assembly: 크게 하락. 기어를 끼운 뒤 회전하지 않고 멈춤 → 회복 스크립트의 settle 대기 프레임이 원인, 정지
  프레임 제거 데이터로 r3 학습 (아래 gear 절).
- gear_assembly r3 (정지 프레임 제거 데이터, 20 ep): `dagger_still` 13/20, `dagger_event_still` 16/20 (base 17/20).
  r1/r2의 하락은 대부분 회복됐지만 base를 넘지는 못함. 실패 episode는 모두 기어 삽입은 성공했고 파란 기어가 0-8도만
  회전 (회전 단계를 시작하지 않음; 27도에서 멈춘 1건 제외). base 실패는 16-29도 회전 중 미끄러짐이라 양상이 다름.
- empty_can_selection: r2 dagger가 가장 좋음 (60% → 80%).
- grasp_chip: base도 20 ep 중 19개 성공이라 20 ep로는 차이를 볼 수 없음 (두 모델 모두 실패 1개 = squeeze, 성공
  episode의 최대 strain도 파손 기준의 95~97%로 base와 비슷). 비교하려면 100 ep 필요 (base 92%).
- event 버전 vs 일반: −4, −3, +3, +1, −4, 0 (성공 수 차이). 20 ep의 표본 오차 (±2개 정도) 안팎이라 우열을 말하기
  어렵지만 event가 도움이 된다는 근거는 없음.

결과: OpenViTac `eval_result/openpi/<task>/deploy_openvtla_<task>_<variant>_<r>/`, grasp_chip은
`eval_result/openpi/grasp_chip/grasp_chip_<variant>_r2/`.

## B200 학습 (공통)

```bash
cd tactile_base && git pull
export HF_LEROBOT_HOME=/path/to/lerobot OPENPI_DATA_HOME=/path/to/openpi_cache
TASK=gear_assembly
uv run huggingface-cli download yrpark/openvitac-openvtla-data --repo-type dataset \
    --include "lerobot/openvitac/${TASK}_gelsight/*" "lerobot/openvitac/${TASK}_dagger_gelsight/*" \
    --local-dir /tmp/ovt && rsync -a /tmp/ovt/lerobot/ $HF_LEROBOT_HOME/
uv run huggingface-cli download yrpark/openvtla-$TASK --include "19999/params/*" "19999/assets/*" \
    "19999/_CHECKPOINT_METADATA" --local-dir checkpoints/openvtla_$TASK/baseline
XLA_PYTHON_CLIENT_MEM_FRACTION=0.45 uv run scripts/train.py openvtla_${TASK}_dagger_event --exp-name=r1 \
    --grad-accum-steps 1 --num-workers 8 --no-wandb-enabled
XLA_PYTHON_CLIENT_MEM_FRACTION=0.45 uv run scripts/train.py openvtla_${TASK}_dagger --exp-name=r1 \
    --grad-accum-steps 1 --num-workers 8 --no-wandb-enabled
```

repo 루트에서 실행 (`checkpoints/openvtla_<task>/baseline/19999`는 상대 경로). norm stats 계산 불필요.

gear_assembly 정지 프레임 제거 데이터 (아래 gear 절): config `openvtla_gear_assembly_dagger_still`,
`openvtla_gear_assembly_dagger_event_still` (데이터 `openvitac/gear_assembly_dagger_still_gelsight`, 나머지 설정은
`_dagger` / `_dagger_event`와 같음):

```bash
cd tactile_base && git pull
export HF_LEROBOT_HOME=/path/to/lerobot OPENPI_DATA_HOME=/path/to/openpi_cache
uv run huggingface-cli download yrpark/openvitac-openvtla-data --repo-type dataset \
    --include "lerobot/openvitac/gear_assembly_gelsight/*" "lerobot/openvitac/gear_assembly_dagger_still_gelsight/*" \
    --local-dir /tmp/ovt && rsync -a /tmp/ovt/lerobot/ $HF_LEROBOT_HOME/
uv run huggingface-cli download yrpark/openvtla-gear_assembly --include "19999/params/*" "19999/assets/*" \
    "19999/_CHECKPOINT_METADATA" --local-dir checkpoints/openvtla_gear_assembly/baseline
XLA_PYTHON_CLIENT_MEM_FRACTION=0.45 uv run scripts/train.py openvtla_gear_assembly_dagger_event_still --exp-name=r3 \
    --grad-accum-steps 1 --num-workers 8 --no-wandb-enabled
XLA_PYTHON_CLIENT_MEM_FRACTION=0.45 uv run scripts/train.py openvtla_gear_assembly_dagger_still --exp-name=r3 \
    --grad-accum-steps 1 --num-workers 8 --no-wandb-enabled
```

## 3090 시뮬레이터 메모

- `--eval_step_timeout_seconds 0` (접촉이 많은 UIPC step이 기본 5초 제한을 넘음).
- gear_assembly / empty_can_selection은 reset이 120초 기본 제한을 넘음 → `task_config/gelsight_slowreset.yml`
  (`reset_time_limit: 600`, `examples/openvitac/openvitac_client/task_config/`).
- 전문가 개입 중에는 `task.in_pre_move = True`로 둠: 평가 모드의 `BaseTask.move()`는 pre-move 단계가 아니면 그리퍼
  목표를 비율이 아닌 qpos로 해석해서 `close_gripper(0.7)` 같은 스크립트 동작이 그리퍼를 닫지 않음 (수집기에서 처리).
  gear_assembly r1은 이 수정 전에 수집되어 재파지 회복이 대부분 실패함 (실패 회복은 학습 데이터에서 제외됨).
- 같은 seed, 같은 코드라도 실행(launch)마다 UIPC solver가 빠른 상태와 느린 상태로 갈림 (느리면 step당 수 초, gear reset이
  600초 제한 초과). 실행 단위 현상이라 프로세스를 새로 띄우면 대개 정상 속도: gear 수집은 reset 시간 초과 예외가 나면
  다음 seed부터 다시 띄움, grasp_chip은 `scripts/run_force_seeds.py` (120초 뒤에도 최근 10 step이 step당 2초보다 느리면 같은 seed 재실행; 정상 실행도 처음 ~15 step은 느릴 수 있음).
- 강제 종료한 Isaac Sim이 GPU를 놓기 전에 다음 실행을 시작하면 매우 느려짐 (step당 ~30초): `nvidia-smi` 확인 후 시작.

## gear_assembly

- base `yrpark/openvtla-gear_assembly`: 17/20 (실패 seed 10002, 10016, 10018). 실패 episode: 빨간 기어가 조립 높이보다
  ~4.6 mm 위에서 멈춤 (잡을 때의 yaw가 톱니 위상과 ~2° 어긋나 파란 기어 톱니 위에 얹힘). 정책은 그대로 45° 회전을
  시작하고, 반쯤 맞물린 채 돌다 빨간 기어가 3~5 mm 밀려 파란 기어가 30° 미만 회전 (성공 기준 30°).
- 개입 (`tasks/gear_assembly.py`): 축 6 mm 이내에서 2.5~10 mm 높이에 10 policy step 동안 0.3 mm 이상 못 내려가면
  (`blocked_above_shaft`), 또는 축 높이에서 중심이 2.5 mm 이상 어긋나면 (`seated_off_centre`).
- 회복 (r2 최종): 파란 기어가 이미 돌아간 만큼 빨간 기어 목표 위상 보정 (1:1 반대 방향) → 스크립트 재삽입
  (`_insert_red_gear_onto_base`) → 30 step 대기 후 아직 2 mm 이상 떠 있으면 **wiggle**: 쥔 채로 +2/−2/+4/−4/+6/−6°
  (톱니 피치 12°의 절반까지) 돌리며 살짝 눌러 맞물리는 위상 탐색 → 그래도 떠 있으면 놓기 (놓으면 스스로 미끄러져
  안착하는 경우가 많음) → 제자리에서 다시 잡기 → 그래도 떠 있을 때만 재삽입 → 시연과 같은 45° 회전 (기어 구동 포함).
  episode당 최대 1회.
- 라벨 `event_blocked`: 축 근처에서 막힌 높이(2.5~10 mm) 또는 중심 어긋남.

수집 (3090):

| | r1 (seed 20000~20031) | r2 (seed 20032~20061) |
|---|---|---|
| 개입 없이 base 성공 | 4 | 1 |
| 개입 → 회복 목표 도달 (기어 안착 + 한 쌍 회전) | 16 | 23 (최종 플러그인 seed 20041~: 19/21) |
| 개입 → 회복 실패 | 12 | 6 (그중 4개는 아래 수정 전) |

r1 회복 실패 원인: 평가 모드 그리퍼 해석 문제 (재파지에서 그리퍼가 닫히지 않음, 수정됨). r2 중 고친 것:
(1) 삽입 직후 기어가 아직 천천히 내려가는 중에 판정해서 안착한 기어를 다시 들어 올림 (20032, 20035) → 30 step 대기
후 판정, 재삽입 전에 먼저 놓아 봄. (2) 재파지 기준 2.5 mm가 안착 기준 2 mm보다 커서 2.3 mm에 멈춘 채 회전 (20038)
→ 2 mm. (3) 삽입 중 파란 기어가 접촉으로 2~3° 더 돌아 계산한 위상이 틀림 (20040) → wiggle.
task 판정 (`check_success`)의 `red_gear_insert_success`는 스크립트 삽입 직후에 한 번 기록되므로, wiggle/재파지로 나중에
안착한 episode는 기어가 맞물려 돌았어도 실패로 남음 (r2의 회복 목표 도달 23개 중 task 성공 14). 학습 데이터 선별은
물리 상태로 계산한 `goal`을 씀.

학습 데이터 (r1+r2): 15,118 프레임 = 회복 구간 39개 (13,878 프레임) + base 성공 5개 (1,240 프레임). 라벨 1: 406,
0: 10,007, −1: 4,705. 회복 실패 18개는 제외.

한계: 개입이 많음 (62개 중 57개) — 정책이 축 위에서 잠깐 멈추는 정상 동작도 "막힘"으로 감지 (base 단독 성공률 85%).
그래서 학습 데이터 대부분이 전문가 회복 구간이고 base 성공 구간이 적음 (시연 데이터와 50:50으로 섞어 보완).

### r1/r2 학습 결과와 정지 프레임 제거 (r3 데이터)

위 데이터로 학습한 모델 (3090, seed 10000~10019, base 17/20): `dagger` r1 8/20, `dagger_event` r1 5/20,
`dagger` r2 3/20, `dagger_event` r2 6/20, 즉 base보다 크게 나빠짐. 실패 episode 대부분은 기어를 축에 끼운 상태 (중심 오차
~2 mm, 높이 오차 ≤ 4 mm)에서 **회전을 시작하지 않고** (빨간 기어 회전 0~5°, base 성공은 30~40°) 끼운 자세에 멈춘 채
430 step 제한에 걸림. 일부는 거기서 그리퍼를 엶 (재파지 회복 흉내).

원인: 회복 스크립트의 대기 (삽입 후 30 step settle, wiggle 사이 settle)가 전부 전문가 행동으로 기록됨. 학습
데이터에서 행동 목표가 바뀌지 않는 프레임이 34%, 10 프레임 이상 이어지는 정지 구간이 23% (insert_USB 5%,
empty_can 3%). 끼운 자세 (j7 > 0.75)의 프레임 중 정지 비율이 시연 데이터 11% 대비 39% → 정책이 "끼운 뒤에는 기다림"을
학습.

수정 (`convert_dagger.py --still-keep 3 --still-joint-eps 5e-5`): 전문가 구간에서 행동 목표가 이전 프레임과 같은
(관절 변화 < 5e-5 rad, 그리퍼 < 1e-5 m) 구간이 3 프레임보다 길면 앞 3 프레임만 남기고 자름 (구간 마지막 프레임은
유지; 정책 성공 episode는 그대로). 2e-4 rad 미만의 움직임은 대부분 동작 끝의 감속 꼬리라서 5e-5로 둠. tactile
history 특징은 원래 녹화 전체에서 계산한 그대로라 자른 프레임 앞뒤의 촉각 입력은 실제 시점 기준. 같은 원본 (r1+r2)을
다시 변환해서 새 경로 `lerobot/openvitac/gear_assembly_dagger_still_gelsight`에 올림 (기존
`gear_assembly_dagger_gelsight`는 그대로): 15,118 → 11,788 프레임 (전문가 정지 프레임 3,330개 제거; 회복 구간 39개 + base 성공 5개 그대로, 라벨 1: 406, −1: 2,250), 끼운 자세의 정지 비율 39% → 17%; HF commit `968f888d35`. 학습 config `openvtla_gear_assembly_dagger_still`,
`openvtla_gear_assembly_dagger_event_still`.

### gear 데이터 선별: 잘못된 개입 제거 (2026-12-02)

**문제:** r1/r2는 쥔 기어가 축 위 2.5–10 mm에서 10 step 동안 내려가지 않으면 개입했습니다. 그런데 개입 없이 성공한 rollout 5개를
보면, 정상적으로 끼워지는 기어도 회전 전에 2.0–2.5 mm에서 멈춰 있습니다. 판정 하한 2.5 mm가 이 정상 정지 높이와 겹친 것입니다.

**개입 시점 높이별 분류 (r1+r2 개입 57개):**

| 개입 시점 높이 | 개입 | 회복 목표 도달 (기존 학습 데이터에 포함) | 전문가 프레임 |
|---|---|---|---|
| < 3.0 mm (정상 정지와 같은 높이) | 24 | 20 | 6,655 |
| 3.0–3.5 mm (애매) | 10 | 9 | 2,787 |
| ≥ 3.5 mm (실제 막힘; base 실패는 ~4.6 mm) | 23 | 10 | 4,436 |

기존 학습 데이터의 회복 구간 39개 중 29개(74%)는 정상적으로 끼워지는 중에 개입한 것입니다. 이 구간들은 정상 상태에 "들어 올리기,
다시 끼우기, wiggle"을 정답으로 붙여, 시연의 "그대로 회전"과 충돌합니다. DAgger 후 gear 성공률이 84%에서 57%로 떨어진 것의
유력한 원인입니다.

**선별 기준:** 개입 시점 높이 ≥ 3.5 mm이고 회복 목표에 도달한 rollout 10개, 그리고 개입 없이 성공한 rollout 5개만 남깁니다.

- 데이터: `lerobot/openvitac/gear_assembly_dagger_sel_gelsight`. 4,551 프레임, 15개 구간. 정지 프레임은 still 데이터와 같은 기준
  (`--still-keep 3 --still-joint-eps 5e-5`)으로 제거했습니다. 라벨은 `event_blocked`와 v2(`v2_contact`, 클래스 비율 17/56/7/20%)입니다.
- 선별 목록: HF `raw/gear_assembly_dagger_r12_selection.json`.
- config:
  - `openvtla_gear_assembly_dagger_sel`: BC.
  - `pi05_vision_gear_assembly_dagger_sel`: vision-only 대조군.
  - `openvtla_gear_assembly_dagger_event_sel`: + 4-클래스 event head.
  - 세 config 모두 시연:DAgger = 50:50, base에서 5k step입니다.

B200:

```bash
uv run huggingface-cli download yrpark/openvitac-openvtla-data --repo-type dataset \
    --include "lerobot/openvitac/gear_assembly_dagger_sel_gelsight/*" \
    --local-dir /tmp/ovt && rsync -a /tmp/ovt/lerobot/ $HF_LEROBOT_HOME/
# base 체크포인트 (openvtla_gear_assembly, pi05_vision_gear_assembly)는 위 공통 절차와 같음
for CFG in openvtla_gear_assembly_dagger_sel openvtla_gear_assembly_dagger_event_sel pi05_vision_gear_assembly_dagger_sel; do
  XLA_PYTHON_CLIENT_MEM_FRACTION=0.45 uv run scripts/train.py $CFG --exp-name=r1 --overwrite
done
```

HF 모델 이름은 `openvtla-gear_assembly-dagger_sel-r1`, `openvtla-gear_assembly-dagger_event_sel-r1`,
`pi05-vision-gear_assembly-dagger_sel-r1`로 올리면 3090 평가 큐가 자동으로 평가합니다.

## empty_can_selection

- base `yrpark/openvtla-empty_can_selection`: 12/20. 실패 8개 모두 무게 오판: 빈 캔(환타)을 들어 보고 무겁다고 내려놓은
  뒤 무거운 펩시를 바구니에 (3), 무거운 환타를 바구니에 (5, 빈 캔 = 펩시). 두 캔은 외형이 같고 들었을 때의 하중만 다름.
- 개입 (`tasks/empty_can_selection.py`): 무거운 캔을 든 채 제자리에서 3 cm 이상 옮김 (`carrying_heavy`), 또는 빈 캔을
  2.5 cm 이상 들어 본 뒤 제자리 근처에서 놓기 시작함 — 손가락이 쥔 폭보다 0.8 mm 이상 벌어지거나 1.2 cm 아래까지 내림
  (`releasing_empty`, r2부터; r1의 `returning_empty`는 캔이 바닥에 떨어진 뒤에야 발동).
- 회복 (스크립트 primitive): `carrying_heavy` → 무거운 캔 제자리 → 빈 캔 잡기 → 들기 → 바구니; `releasing_empty` → 다시
  쥐기 (이미 빠졌으면 다시 잡기) → 들기 → 바구니 → 20 step 대기 (캔이 바구니에 자리 잡을 때까지 기록).
- 라벨 `event_empty` (dense, `--event-mode dense`): 캔을 들고 있는 프레임마다 1 = 빈 캔, 0 = 무거운 캔, 그 외 −1.
  tactile이 하중 차이를 직접 구분하도록 학습시키는 신호 (BCE 양성 가중치 0.15, 클래스 비율 보정). 이 라벨은 시연 데이터에는 없으므로
  시연 프레임은 −1 (`event_default`).

수집 (3090, episode당 ~2~3분):

| | r1 (seed 20000~20049) | r2 (seed 20050~20099) |
|---|---|---|
| 개입 없이 base 성공 | 31 | 27 |
| `carrying_heavy` 교정 → 성공 | 10/10 | 7/7 |
| 빈 캔 놓기 교정 → 성공 | 0/9 (`returning_empty`, 늦게 발동) | 13/13 (`releasing_empty`) |
| 개입 없이 실패 | 0 | 3 (빈 캔을 바구니 위로 옮겼지만 step 제한까지 놓지 않음 — 무게 판단과 무관) |

r1의 `returning_empty` 실패 원인: base 정책은 빈 캔을 ~5 cm 들어 본 뒤 그 높이에서 그리퍼를 열어 캔을 떨어뜨림. 규칙이
캔이 바닥에 닿은 뒤에 발동해서 전문가의 "다시 들기"가 빈 그리퍼를 들어 올림. r2는 손가락이 벌어지기 시작하는 순간에
개입해서 캔이 아직 손에 있음.

학습 데이터 (r1+r2, `--event-mode dense --event-name empty --goal-from-episode-success`): 20,984 프레임 = 교정 구간 30개
(6,760 프레임) + base 성공 58개 (14,224 프레임). 라벨 1 (빈 캔): 11,270, 0 (무거운 캔): 1,638, −1: 8,076.
`--goal-from-episode-success`: 놓은 캔이 마지막 전문가 프레임에서 아직 떨어지는 중이라 `goal`이 0인 경우가 있어서, episode가
성공했으면 마지막 전문가 구간을 회복 성공으로 인정 (r2 이후 플러그인은 놓은 뒤 20 step 기록하므로 불필요).

한계: 라벨 0 (무거운 캔을 든 프레임)이 1,638로 적음 — 무거운 캔은 들자마자 내려놓기 때문. `DAGGER_TASKS`의 BCE 양성 가중치를 0.15로 맞춤 (1,638 / 11,270).

## grasp_chip

force task라 seed마다 별도 프로세스로 실행: `scripts/run_force_seeds.py` (OpenViTac `scripts/`에 복사; 느린 solver 상태에
빠진 실행은 다시 띄움). 평가·수집 모두 이 러너로:

```bash
python scripts/run_force_seeds.py --out eval_result/openpi/grasp_chip/base20 --seeds 10000-10019 -- \
    grasp_chip task_config/grasp_chip.yml policy/openpi/abs_joint/deploy_openvtla_grasp_chip.yml --eval_step_timeout_seconds 0 --headless
python scripts/run_force_seeds.py --out eval_result/openpi_dagger/grasp_chip/r1 --seeds 20002-20031 -- \
    grasp_chip task_config/grasp_chip.yml policy/openpi_dagger/deploy_grasp_chip.yml --eval_step_timeout_seconds 0 --headless
```

- base `yrpark/openvtla-grasp_chip`: 19/20 (seed 10017 `impact`: 쥔 칩이 접시에 너무 빨리 닿음). 성공 episode도 여유가 작음
  (최대 변형률이 파손 기준의 74%까지, 충돌 속도 0.06/0.09 m/s까지) → 100 episode로 다시 측정 중.
- replay: 평가의 `trajectories/<seed>_<result>.npz` (실행한 abs qpos 액션)를 정책 서버 없이 다시 실행
  (`policy/replay_traj/deploy_grasp_chip.yml`, 같은 러너로). 시험 3/3 (10017 impact 실패, 10011·10019 성공): 결과·step 수
  동일, 관절 상태 차이 0, 칩 최대 변형률·충돌 속도 1e-12 이내로 같음. 각 replay는 `replay_check/<seed>.json`에 원래 결과와
  상태 차이를 기록하고 영상을 새로 저장:

  ```bash
  python scripts/run_force_seeds.py --out eval_result/replay_traj/grasp_chip/run1 --seeds 10017-10017 -- \
      grasp_chip task_config/grasp_chip.yml policy/replay_traj/deploy_grasp_chip.yml --eval_step_timeout_seconds 0 --headless
  ```
- 개입 (`tasks/grasp_chip.py`, policy 단계에서만):
  - `slipping`: 들어 올린 칩을 접시 밖에서 운반하는 중 손가락이 가장 좁게 쥔 폭보다 0.15 mm 이상 벌어짐 (채점기의 "벌어짐"
    기준). r1 seed 20006: 0.2 mm 벌어진 뒤 15 프레임 만에 9 cm 높이에서 빠져 바닥 충돌. 성공 episode의 운반 중 최대 벌어짐 0.06 mm.
  - `over_squeeze`: 쥔 칩의 변형률이 파손 기준의 70% 이상 (평가 seed 10020이 집다가 100.2%로 깨짐; 성공도 74%까지 감).
  - `grasp_stalled`: 정책 시작 후 400 step 동안 칩을 들어 올리지 못함 (정상은 131~244 step에 듦; seed 20025/20053/20055가 칩을
    끝내 못 집고 시간 초과).
  - `fast_descent`: 쥔 칩이 접시 위 2.5 cm 이내에서, 스크립트의 감속(0.9 m/s²)으로 멈춰도 접촉 순간 0.05 m/s 이상 남을 속도로
    내려감 (충돌 파손 기준 0.09 m/s; 스크립트 자체가 0.16 m/s로 내려와 접시 1.5 mm 위에서 멈추므로 단순 속도 기준은 안 씀).
  - `release_high`: 접시 위 4 mm 이상에서 손가락이 벌어지기 시작.
- 회복 (스크립트 primitive, 정책이 잡은 칩의 손 안 자세는 개입 시점 상태로 채움):
  - `slipping`/`release_high`: 정책이 쥐었던 가장 좁은 폭 − 0.05 mm로 손가락 목표를 직접 지정 (스크립트 그리퍼 명령과 단계적
    tactile 닫기는 촉각 깊이 기준이 이미 충족되면 멈춰서, 풀린 그립을 조이지 못함: r2 seed 20056).
  - `over_squeeze`: 0.2 mm(들고 있을 때)/0.4 mm 풀고 단계적 tactile 닫기.
  - `grasp_stalled`: 열고 5 cm 비킨 뒤 스크립트 집기 (`_grasp_chip`).
  - 이후 공통: 들기·접시 위로 운반 → 접근 높이까지 천천히 → 촉각 마커 기준선 → 지지 접촉까지 6 mm/s로 내려놓기 → 접촉 유지 →
    놓기 → 빼기. 접촉 유지 판정이 실패해도 칩이 접시 위 2 mm 이내면 놓음 (r2 seed 20034: 눌렸던 칩에서 판정 실패 후 쥔 채 시간 초과).
- 교란 (r2, `deploy_grasp_chip_perturb.yml`): base가 스스로는 드물게만 실패해서, episode의 80%에서 운반 5~30 step째에
  손가락을 0.2~0.3 mm 풀어 (기록 안 함) `slipping_perturbed` 개입을 일으킴 — r1 seed 20006에서 base가 실제로 칩을 놓친 상태.
  조이기 교란도 시도했으나 젤 패드가 흡수해 3 mm 조여도 변형률 67%에 그치고, 정책이 원래 폭으로 다시 열면서 `release_high`가
  잘못 발동해 폐기 (해당 seed 20033/20036/20037은 학습 데이터에서 제외). 교란 episode의 정책 프레임은 학습 데이터에 안 들어감.
- 라벨 `event_impact` (onset): 전문가에게 넘겨진 실패 상태 프레임 (`grasp_stalled` 제외).

수집 (3090, episode당 ~5~10분 + 느린 실행 재시도):

| | r1 (seed 20002~20031) | r2 (seed 20032~20071, 교란; 36개 사용) |
|---|---|---|
| 개입 없이 base 성공 | 22 | 12 |
| `slipping` 교정 → 성공 | 4/5 | 16/17 (`_perturbed`) |
| `over_squeeze` 교정 → 성공 | – | 3/3 (교란 없이 정책이 스스로 너무 세게 쥠) + 0/1 (교란, 놓기 수정 전) |
| `grasp_stalled` 교정 → 성공 | – | 1/1 |
| `fast_descent` 교정 → 성공 | 1/1 | – |
| 개입 없이 실패 | 2 | 2 (집기 실패 시간 초과, `grasp_stalled` 추가 전) |

학습 데이터 (r1+r2): 26,336 프레임 = 교정 구간 25개 (12,455 프레임) + base 성공 34개 (13,881 프레임). 라벨 1: 272, 0: 26,064.

## event head 진단 (2026-11-30)

`scripts/diag_event_head.py`: task마다 DAgger 학습 데이터 (AnyTouch2 cache + event 라벨)에서 두 가지를 측정.
- probe: 고정된 AnyTouch2 토큰 (cls_pool2, 센서별 평균 → 2 x 768)으로 선형 로지스틱 회귀. rollout 단위 5-fold 교차검증 (held-out).
  라벨이 촉각만으로 얼마나 예측 가능한지를 보여주는 하한값.
- head: 학습된 `*_dagger_event` 체크포인트의 event head (학습과 같은 forward). 학습 프레임 기준의 적합도.
- AP의 우연 수준 = 양성 비율.

| task (라벨) | 양성 비율 | probe AUROC (held-out) | probe AP | head AUROC (학습) | head AP | 100회: DAgger → +event |
|---|---|---|---|---|---|---|
| gear_assembly (`blocked`) | 4.3% | **0.97** | 0.60 | 0.995 | 0.90 | 57% → **72%** |
| empty_can_selection (`empty`) | 87% | 0.92 | 0.99 | 0.997 | 0.999 | 79% → 76% |
| grasp_chip (`impact`) | 1.0% | 0.87 | 0.13 | 0.96 | 0.84 | 88% → 평가 중 |
| insert_USB (`jam`) | 2.8% | **0.81** | 0.16 | 0.94 | 0.65 | **73% → 56%** |

- 모든 head는 학습 라벨을 어느 정도 맞힘 (학습 기준 AUROC 0.94 이상). 이전에 추정한 "head가 학습되지 않음"은 맞지 않음.
- 차이는 라벨이 촉각으로 얼마나 구분되는가에 있음.
  - gear `blocked`는 촉각만으로 held-out AUROC 0.97로 잘 구분되고, event가 도움이 된 유일한 task.
  - insert_USB `jam`은 0.81로 가장 낮고 (학습 0.94와 격차가 큼 = 일반화되지 않는 부분을 외움), event가 가장 크게 손해.
  - `jam`은 "슬롯 축 8 mm 이내, 높이 3-14 mm" 같은 기하 조건이라 플러그가 닿지 않은 프레임도 포함됨.
- empty_can `empty`는 구분은 되지만 (0.92) 캔을 들고 있을 때만 정의되고 양성이 87%라, 일반 DAgger가 이미 배운 정보와 겹치는 것으로 보임.
- 다음 단계: 라벨을 촉각으로 관측 가능한 접촉 상태로 다시 정의하고, probe held-out AUROC로 먼저 걸러서 (평가 seed를 쓰지 않고) 학습할 라벨을 고름.

## event 라벨 v2 (접촉 상태)

`scripts/label_probe.py`: 원본 DAgger rollout에 기록된 privileged 상태로 학습 프레임마다 라벨을 다시 계산하고, 위의 held-out
probe로 촉각만으로 얼마나 예측되는지 점수를 매김 (평가 seed는 쓰지 않음). `--save v2`로 `tactile/event_v2_<name>.npy`를 씀.
HF `yrpark/openvitac-openvtla-data` commit `c3aaa447` (기존 라벨 파일은 그대로).

insert_USB (기존 `jam` onset: AUROC 0.81, AP 0.16, 양성 2.8%). 기존 라벨은 전문가에게 넘겨진 첫 몇 프레임만 1이고 같은
물리 상태의 다른 프레임은 0/−1이라 같은 촉각에 다른 라벨이 붙음.

| 라벨 | 양성 | AUROC | AP |
|---|---|---|---|
| `v2_jam_dense`: 입구에서 어긋나 닿음 (플러그인 규칙을 모든 프레임에) | 8.0% | 0.89 | 0.74 |
| `v2_phase` 0 비접촉 | 58% | 0.85 | 0.89 |
| `v2_phase` 1 입구에서 어긋나 닿음 | 8.0% | 0.89 | 0.74 |
| `v2_phase` 2 정렬된 채 삽입 중 | 23% | 0.79 | 0.47 |
| `v2_phase` 3 삽입 완료 | 11% | 0.92 | 0.69 |

grasp_chip (기존 `impact` onset: AUROC 0.87, AP 0.13, 양성 1.0%):

| `v2_phase5` 클래스 | 양성 | AUROC | AP |
|---|---|---|---|
| 0 쥐지 않음 | 17% | 0.98 | 0.89 |
| 1 쥐고 공중 | 61% | 0.91 | 0.91 |
| 2 쥔 칩이 판에 닿음 | 10% | 0.81 | 0.53 |
| 3 판 위에 놓음 | 9% | 0.94 | 0.91 |
| 4 너무 세게 쥠 (변형률 > 파손 기준의 50%; r2만 기록됨) | 3% | 0.98 | 0.40 |

모델: `Pi0Config.tactile_event_classes` (1 = 기존 BCE, K ≥ 2 = softmax CE, 라벨 = 클래스 번호, < 0 은 loss 제외),
`tactile_event_class_weights` (클래스 빈도의 역제곱근, 평균 1). 시연 프레임은 라벨 없음 (−1). 나머지 설정 (λ 0.1, 5k step,
50:50 혼합, base에서 시작)은 기존 `_dagger_event`와 같음.

B200 학습:

```bash
cd tactile_base && git pull
export HF_LEROBOT_HOME=/path/to/lerobot OPENPI_DATA_HOME=/path/to/openpi_cache
TASK=insert_USB   # insert_USB | grasp_chip
uv run huggingface-cli download yrpark/openvitac-openvtla-data --repo-type dataset \
    --include "lerobot/openvitac/${TASK}_gelsight/*" "lerobot/openvitac/${TASK}_dagger_gelsight/*" \
    --local-dir /tmp/ovt && rsync -a /tmp/ovt/lerobot/ $HF_LEROBOT_HOME/
uv run huggingface-cli download yrpark/openvtla-$TASK --include "19999/params/*" "19999/assets/*" \
    "19999/_CHECKPOINT_METADATA" --local-dir checkpoints/openvtla_$TASK/baseline
# insert_USB: 두 가지 (이진 dense / 4-클래스)
XLA_PYTHON_CLIENT_MEM_FRACTION=0.45 uv run scripts/train.py openvtla_insert_USB_dagger_event_v2_jam --exp-name=r1 \
    --grad-accum-steps 1 --num-workers 8 --no-wandb-enabled
XLA_PYTHON_CLIENT_MEM_FRACTION=0.45 uv run scripts/train.py openvtla_insert_USB_dagger_event_v2_phase --exp-name=r1 \
    --grad-accum-steps 1 --num-workers 8 --no-wandb-enabled
# grasp_chip: 5-클래스
XLA_PYTHON_CLIENT_MEM_FRACTION=0.45 uv run scripts/train.py openvtla_grasp_chip_dagger_event_v2_phase5 --exp-name=r2 \
    --grad-accum-steps 1 --num-workers 8 --no-wandb-enabled
```

업로드: `uv run huggingface-cli upload yrpark/openvtla-<task>-dagger_event_v2_<label>-<r> checkpoints/<config>/<r>/4999 4999 --exclude "train_state/*"`
(예: `yrpark/openvtla-insert_USB-dagger_event_v2_jam-r1`).

## 접촉 상태 토큰 (contact-state-conditioned action)

목표: 촉각을 강제로 민감하게 만들지 않고 (초기 margin/정렬/시각 잡음 손실은 행동을 흔들어 실패), 촉각이 필요한 판단에만
저차원 경로로 들어가게 함.

- event head가 **현재** 촉각 입력 (최근 4 프레임, stride 2의 AnyTouch2 특징)으로 **현재** 접촉 상태를 분류 (미래 촉각 예측 아님).
- 예측한 상태 분포 (softmax, K 클래스)를 학습된 임베딩으로 prefix 토큰 1개로 만들어 행동 모델에 입력
  (`Pi0Config.tactile_state_token`). 학습 때는 라벨이 있는 프레임에서 확률 0.5로 정답 상태를 넣음
  (`tactile_state_teacher`), 추론은 항상 예측. 임베딩은 0으로 시작 (fine-tune 시작점 = 기존 모델).
- 상태 분류 손실은 기존 event head와 같음 (softmax CE, λ 0.1, 클래스 빈도 역제곱근 가중치). 시연 프레임은 라벨 없음 (−1).
- 시각 마스킹은 끔 (`tactile_state_vision_noise_classes` 비움).

| task | 라벨 (HF `tactile/event_<라벨>.npy`) | 클래스 | 촉각 probe AUROC |
|---|---|---|---|
| empty_can_selection | `v2_state` | 캔 안 듦 / 빈 캔 듦 / 무거운 캔 듦 | 0.96 / 0.92 / 0.88 |
| grasp_chip | `v2_phase5` | 쥐지 않음 / 쥐고 공중 / 쥔 칩이 판에 닿음 / 판 위에 놓음 / 너무 세게 쥠 | 0.98 / 0.91 / 0.81 / 0.94 / 0.98 |
| insert_USB | `v2_phase` | 비접촉 / 입구에 어긋나 닿음 / 정렬된 채 삽입 중 / 삽입 완료 | 0.85 / 0.89 / 0.79 / 0.92 |
| gear_assembly (still) | `v2_contact` | 쥐지 않음 / 쥐고 공중 / 쥐고 막힘 / 쥐고 안착 | 0.99 / 0.87 / 0.89 / 0.90 |

같은 DAgger 데이터로 비교하는 조건 (task별):

| config | 내용 |
|---|---|
| `openvtla_<task>_dagger` | 행동 모방만 (기존) |
| `pi05_vision_<task>_dagger` | vision-only, `pi05_vision_<task>` base에서 시작 (대조군) |
| `openvtla_<task>_dagger_event_v2` (USB: `_event_v2_phase`, chip: `_event_v2_phase5`) | v2 라벨, event head만 |
| `openvtla_<task>_dagger_state_v2` | + 접촉 상태 토큰 (제안 방법) |

데이터: can `empty_can_selection_dagger_gelsight` (r1+r2), chip `grasp_chip_dagger_gelsight` (r1+r2), USB
`insert_USB_dagger_gelsight` (r1), gear `gear_assembly_dagger_still_gelsight` (r1+r2, 정지 프레임 제거). 우선순위:
empty_can, grasp_chip (카메라로 안 보이는 판단), 그다음 insert_USB. gear는 막힘/안착이 손목 카메라로도 구분돼서
(AUROC 0.96, 촉각 0.91) 촉각 주장의 근거로는 약함.

B200 학습 (repo 루트에서):

```bash
cd tactile_base && git pull
export HF_LEROBOT_HOME=/path/to/lerobot OPENPI_DATA_HOME=/path/to/openpi_cache
TASK=empty_can_selection; R=r2       # empty_can_selection r2 | grasp_chip r2 | insert_USB r1 | gear_assembly r3
DATA=${TASK}_dagger_gelsight; [ $TASK = gear_assembly ] && DATA=gear_assembly_dagger_still_gelsight
uv run huggingface-cli download yrpark/openvitac-openvtla-data --repo-type dataset \
    --include "lerobot/openvitac/${TASK}_gelsight/*" "lerobot/openvitac/${DATA}/*" \
    --local-dir /tmp/ovt && rsync -a /tmp/ovt/lerobot/ $HF_LEROBOT_HOME/
uv run huggingface-cli download yrpark/openvtla-$TASK --include "19999/params/*" "19999/assets/*" \
    "19999/_CHECKPOINT_METADATA" --local-dir checkpoints/openvtla_$TASK/baseline
XLA_PYTHON_CLIENT_MEM_FRACTION=0.45 uv run scripts/train.py openvtla_${TASK}_dagger_state_v2 --exp-name=$R \
    --grad-accum-steps 1 --num-workers 8 --no-wandb-enabled
# vision-only 대조군 (pi05_vision base 필요)
uv run huggingface-cli download yrpark/pi05-vision-$TASK --include "19999/params/*" "19999/assets/*" \
    "19999/_CHECKPOINT_METADATA" --local-dir checkpoints/pi05_vision_$TASK/baseline
XLA_PYTHON_CLIENT_MEM_FRACTION=0.45 uv run scripts/train.py pi05_vision_${TASK}_dagger --exp-name=$R \
    --grad-accum-steps 1 --num-workers 8 --no-wandb-enabled
```

학습 편차를 보려면 같은 config를 `--seed 43`으로 한 번 더 (`--exp-name=${R}_s43`). 업로드:
`yrpark/openvtla-<task>-dagger_state_v2-<r>` (`4999`, `--exclude "train_state/*"`).
평가 (3090): 새 seed 11000-11099로 100회, 지표는 성공률 + 판단 정확도 (empty_can: 올바른 캔 선택 비율) + 촉각 교체 테스트.

## 접촉 구간 카메라 차단 (contact-gated view dropout)

**목적:** 데이터를 늘리지 않고 학습 방식만 바꿔, 접촉 구간에서 행동이 촉각을 쓰도록 만드는 것입니다.

**동기:** 지금 모델들은 행동을 거의 카메라로 정합니다(아래 진단). 그래서 촉각 보조 loss(event head, 접촉 상태 토큰)는 촉각 표현을
다듬어도 행동에는 거의 반영되지 않았습니다.

**방법:**
- 접촉 프레임에서 카메라 화면 하나를 통째로 확률 p로 입력에서 뺍니다. 샘플마다, 카메라마다 독립적으로 정합니다.
- 그 순간에는 행동을 촉각으로 정할 수밖에 없습니다.
- 다른 loss는 없고, 추론은 그대로(카메라 모두 사용)입니다.
- 데이터, 시작 체크포인트, step 수는 일반 DAgger와 같아서 "학습 방식만 다른" 비교가 됩니다.
- vision-only 모델에는 원리상 적용할 수 없는 촉각 전용 방법입니다.

**접촉 판정:** 그리퍼가 열려 있지 않고(손가락 위치 < 35 mm) 촉각 접촉 판별기가 접촉이라고 할 때 접촉으로 봅니다.
- 판별기: AnyTouch2 토큰(cls_pool2, 센서별 평균)에 대한 로지스틱 회귀입니다. DAgger 프레임의 v2 라벨로 학습했고(class 0 = 쥐지 않음 / free,
  나머지 = 접촉), `src/openpi/tactile/contact_probes/<task>.npz`에 있습니다. 만드는 스크립트는 `scripts/fit_contact_probe.py`입니다.
- held-out AUROC: empty_can 0.92, gear 0.97, grasp_chip 0.97, insert_USB 0.88 (USB의 "접촉" = 플러그가 슬롯 입구에 닿음).
- 그리퍼 조건을 넣은 이유: 판별기만 쓰면 grasp_chip 시연의 그리퍼가 열린 접근 구간까지 접촉으로 잡혔습니다(시연 프레임 99.7%).
  조건을 넣은 뒤 grasp_chip 접촉 비율은 시연 65%, DAgger 74%이고, 시연에서는 그리퍼가 닫히는 프레임부터 접촉이 됩니다.
- 기존 `contact_cache`(접촉 점수 파일)는 어느 데이터셋에도 없어서, 예전 margin 실험의 "접촉 게이트"는 실제로는 항상 1이었습니다.

**config** (`_vdrop`: 두 카메라, p=0.3; `_vdrop_wrist` / `_vdrop_head`: 그 카메라만, p=0.5):

| task | 비교 대상 (같은 데이터) | 추천 학습 |
|---|---|---|
| empty_can_selection | `openvtla_empty_can_selection_dagger` (79%) | `openvtla_empty_can_selection_dagger_vdrop`, `openvtla_empty_can_selection_dagger_vdrop_wrist` |
| gear_assembly (선별 데이터) | `openvtla_gear_assembly_dagger_sel` | `openvtla_gear_assembly_dagger_sel_vdrop_head`, `openvtla_gear_assembly_dagger_sel_vdrop` |
| insert_USB | `openvtla_insert_USB_dagger` (73%) | `openvtla_insert_USB_dagger_vdrop` |
| grasp_chip | `openvtla_grasp_chip_dagger` (88%) | `openvtla_grasp_chip_dagger_vdrop` |

- gear는 막힘/안착 구분에서 손목 카메라가 촉각보다 정확합니다(0.964 vs 0.906). 그래서 머리 카메라만 빼는 `_vdrop_head`를 먼저 돌립니다.

B200 (데이터와 base 체크포인트는 일반 DAgger와 같음; 코드만 `git pull`):

```bash
for CFG in openvtla_empty_can_selection_dagger_vdrop openvtla_empty_can_selection_dagger_vdrop_wrist \
           openvtla_gear_assembly_dagger_sel_vdrop_head openvtla_gear_assembly_dagger_sel_vdrop; do
  XLA_PYTHON_CLIENT_MEM_FRACTION=0.45 uv run scripts/train.py $CFG --exp-name=r1 \
      --grad-accum-steps 1 --num-workers 8 --no-wandb-enabled
done
# 업로드 (4999, --exclude "train_state/*"), HF 이름: openvtla-<task>-<suffix>-r1 (예: openvtla-empty_can_selection-dagger_vdrop-r1,
# openvtla-gear_assembly-dagger_sel_vdrop_head-r1) -> 3090 평가 큐가 자동 평가
```

### 촉각 사용 진단 (`scripts/tactile_reliance.py`)

DAgger 프레임을 v2 접촉 상태별로 골라, 고정 노이즈로 행동 chunk를 샘플링하면서 두 가지를 잽니다.

- **attention mass:** 행동 토큰의 attention(전 layer, head, flow step 평균)이 촉각 토큰, 카메라별 이미지 토큰, 텍스트(+상태),
  행동 토큰에 가는 비율입니다.
- **민감도:** 입력을 바꿨을 때 행동이 얼마나 변하는지(정규화된 행동의 평균 |Δ|)입니다.
  - 촉각을 다른 접촉 클래스 프레임의 촉각으로 교체
  - 카메라 전부 / 손목만 / 머리만 가림
  - 기준값: 노이즈 seed만 바꿈 (이 값과 비슷하면 "영향 없음")
- 접촉 상태에서 촉각 교체 효과가 기준값보다 크고 촉각 attention이 커질수록, 모델이 촉각을 쓰는 것입니다.
- 학습 방식 비교(일반 DAgger vs `_vdrop`)에서 성공률과 함께 메커니즘 근거로 씁니다.
- 3090에서는 평가가 GPU를 쓰므로 CPU로 돌립니다 (모델당 약 30–40분).

```bash
JAX_PLATFORMS=cpu uv run scripts/tactile_reliance.py --config openvtla_empty_can_selection_dagger \
    --data-config openvtla_empty_can_selection_dagger_state_v2 --ckpt <.../4999> --per-class 24 --out r.json
```


**첫 결과 (empty_can, 무거운 캔을 든 상태 24프레임, 2026-12-03):**

| 모델 | 성공 | 촉각 attention | 텍스트+상태 | 촉각 교체 Δ | 노이즈 Δ | 카메라 가림 Δ |
|---|---|---|---|---|---|---|
| baseline | 54 | 0.6% | 44.9% | 0.009 | 0.004 | 0.316 |
| vision DAgger | 70 | – | 44.3% | – | 0.011 | 0.322 |
| DAgger | 79 | 1.4% | 44.0% | 0.013 | 0.011 | 0.314 |
| DAgger+event | 68 | 1.0% | 43.7% | 0.013 | 0.012 | 0.370 |
| state_v2 | 65 | 1.0% | 43.8% | 0.016 | 0.012 | 0.356 |
| event_v2 | 75 | 1.0% | 43.4% | 0.014 | 0.012 | 0.360 |

- DAgger는 촉각 attention을 baseline의 두 배 정도로 올렸고, 성공률이 가장 높은 모델의 촉각 비중이 가장 큽니다.
- 그래도 모든 모델에서 촉각 교체 효과는 노이즈 수준이고, 행동은 카메라와 텍스트+관절 상태로 정해집니다.
- `_vdrop`(can)은 79/100으로 DAgger와 같았습니다. 카메라를 빼도 텍스트+관절 상태로 버틸 수 있어서 촉각 사용이 늘지 않은 것으로 봅니다.

## 촉각 attention 하한 (tactile attention floor, `_tacattn`)

**목적:** 촉각에 "의존"시키지 않고 "조금 더 사용"하게 하는 것입니다.
- 촉각에 행동을 강제로 묶는 방식은 실패했습니다: margin loss는 USB에서 0/53이었고, 카메라 차단은 개선이 없었습니다.
- 그래서 카메라는 건드리지 않고, 접촉 구간에서 행동 토큰이 촉각 토큰을 최소한 일정 비율 이상 보도록만 유도합니다.

**방법:**
- 손실: `w * relu(floor - share) * contact`. 기본값은 w = 1, floor = 4%입니다.
  - share: 행동 토큰 query의 attention(전 layer, head, action query 평균) 중 촉각 토큰(+접촉 상태 토큰)에 가는 비율입니다.
  - DAgger 모델은 약 1%이므로, 하한은 그 4배 정도입니다.
- share가 하한을 넘으면 손실이 0이 됩니다. 그래서 "더 보라"는 압력만 있고, 행동이 촉각에 따라 바뀌도록 강제하지는 않습니다.
- 접촉 게이트는 `_vdrop`과 같습니다: 그리퍼가 닫혀 있고 촉각 접촉 판별기가 접촉이라고 할 때입니다.
- 학습할 때만 씁니다. 추가 forward가 없고, 추론은 그대로입니다.
- 구현: `gemma.TAC_ATTN`가 설정되면 각 layer가 share를 k-cache 자리에 담아 scan 밖으로 내보냅니다. 학습 forward에서는 kv cache를 쓰지 않습니다.
  손실 계산은 `pi0.py`의 `compute_loss` (4)입니다.

**config:** `openvtla_<task>_dagger_tacattn`. gear는 선별 데이터를 쓰는 `openvtla_gear_assembly_dagger_sel_tacattn`이고,
비교 대상은 각각 일반 DAgger(gear는 `_dagger_sel`)입니다.

**판단 기준:**
- 성공률이 DAgger보다 높아야 합니다.
- 진단에서 접촉 상태의 촉각 attention이 늘고, 촉각 교체 Δ가 노이즈 Δ보다 커져야 합니다.
- 카메라 가림 Δ는 크게 줄지 않아야 합니다. 이것이 "의존"이 아니라 "추가 사용"이라는 근거가 됩니다.

B200:

```bash
for CFG in openvtla_empty_can_selection_dagger_tacattn openvtla_gear_assembly_dagger_sel_tacattn \
           openvtla_insert_USB_dagger_tacattn openvtla_grasp_chip_dagger_tacattn; do
  XLA_PYTHON_CLIENT_MEM_FRACTION=0.45 uv run scripts/train.py $CFG --exp-name=r1 \
      --grad-accum-steps 1 --num-workers 8 --no-wandb-enabled
done
# 업로드 (4999, --exclude "train_state/*"), HF 이름: openvtla-<task>-dagger_tacattn-r1 (gear: openvtla-gear_assembly-dagger_sel_tacattn-r1)
```

## 목표 기준과 카메라 하나 차단 (`_vdrop_one`, `_mix25_vdrop_one`) (2026-12-04)

**목표:** DAgger 데이터를 쓰되, 학습 방식을 바꿔 아래 기준을 모두 넘는 것입니다.
- 모든 task에서 일반 DAgger보다 높을 것
- gear와 grasp_chip은 baseline보다도 높을 것

| task | 넘어야 할 기준 | 현재 최고 (DAgger 데이터 + 학습 방식) |
|---|---|---|
| insert_USB | DAgger 73% | `_vdrop_head` 16/20 (80%), 50회 평가 대기 |
| empty_can_selection | DAgger 79% | `_vdrop_wrist` 86/100 |
| gear_assembly | baseline 84% | `_sel_vdrop_head` 46/50 (92%), `_sel` 26/29 진행 중 |
| grasp_chip | baseline 92% | `_vdrop` 17/20 (85%), 아직 미달 |

**지금까지 본 것:**
- 카메라 하나만 가리면 성능이 올랐습니다 (can은 손목, USB와 gear는 머리).
- 두 카메라를 다 가리면 can은 그대로, USB는 크게 떨어졌습니다 (58%).
- 그런데 어느 카메라를 가려야 하는지는 task마다 다릅니다.

**`_vdrop_one`:** 위 결과를 task와 상관없는 하나의 방법으로 만든 것입니다.
- 접촉 프레임에서 확률 0.5로, 머리 카메라와 손목 카메라 중 **정확히 하나**를 무작위로 골라 입력에서 뺍니다. 두 카메라가 동시에 빠지는 일은 없습니다.
- 접촉 게이트, 데이터, 시작 체크포인트, step 수는 `_vdrop`과 같습니다. 추론은 바뀌지 않습니다.
- 구현: `Pi0Config.vision_view_drop_one`.

**`_mix25_vdrop_one`:** 같은 방식에 demo:DAgger 비율만 1:1에서 3:1로 바꾼 것입니다.
- baseline이 이미 강한 task(chip 92%, gear 84%)에서 baseline 동작을 더 많이 유지하려는 목적입니다.
- DAgger 비율을 낮춘 근거: DAgger 학습 후 chip은 92%에서 88%로, gear(선별 전)는 84%에서 57%로 떨어졌습니다.

B200:

```bash
for CFG in openvtla_grasp_chip_dagger_vdrop_one openvtla_grasp_chip_dagger_mix25_vdrop_one \
           openvtla_insert_USB_dagger_vdrop_one openvtla_empty_can_selection_dagger_vdrop_one \
           openvtla_gear_assembly_dagger_sel_vdrop_one openvtla_gear_assembly_dagger_sel_mix25_vdrop_one; do
  XLA_PYTHON_CLIENT_MEM_FRACTION=0.45 uv run scripts/train.py $CFG --exp-name=r1 \
      --grad-accum-steps 1 --num-workers 8 --no-wandb-enabled
done
# HF: openvtla-<task>-dagger_vdrop_one-r1, openvtla-<task>-dagger_mix25_vdrop_one-r1
#     (gear: openvtla-gear_assembly-dagger_sel_vdrop_one-r1, ..._sel_mix25_vdrop_one-r1)
```
