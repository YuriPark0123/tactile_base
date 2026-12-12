# 감각별 MoE (`_sense`) 결과 분석 — 2026-12-12

대상 모델: per-sense MoE (top view / gripper view / touch expert, top-2 router), B200 3k step finetune.
`_sense` = 학습 중 감각 무작위 제거(p=0.3), `_sense_nodrop` = 제거 없음.
비교군은 같은 DAgger 데이터로 학습한 기존 모델(5k step)이고, 모두 **같은 seed 10000–10049**에서 평가했다(초기 장면 동일).

분석에 쓴 지표는 세 층이다.

| 층 | 무엇을 보나 | 출처 |
|---|---|---|
| 결과 | 성공률, 실패 시 **최종 상태**(플러그/기어가 어디서 멈췄나), 같은 seed끼리 짝지은 비교 | OpenViTac `success_diagnostics`, 궤적(관절 7 + 그리퍼 폭) |
| 학습 프레임 | 감각별 Shapley 기여(행동 오차 감소분), 감각을 뺐을 때 행동 변화, router 가중치 | `scripts/sense_contribution.py` (B200) |
| 테스트 중 | 매 policy 호출마다 같은 노이즈로 "전체 / 감각 하나 제거"를 동시에 풀어 본 **행동 변화량**, router 확률·top-2 가중치 | `OPENPI_MOE_TRACE` (이번에 추가, 실제 행동은 그대로) |

## 1. 성공률 (seed 10000–10049, 짝지은 비교)

| | USB | gear |
|---|---|---|
| DAgger (5k) | 35/50 | 43/50 |
| `_sense` (3k, 감각 제거) | 27/50 | 41/49 |
| `_sense_nodrop` (3k) | 34/50 | 43/50 |
| vision-only DAgger | 31/50 | 34/50 |
| camera-drop (head) | 34/50 | 46/50 |

- 같은 seed에서 두 모델의 성패가 갈린 수로 McNemar 검정을 하면, **USB에서는 어떤 두 모델도 유의하게 다르지 않다**(p ≥ 0.12). `_sense` vs `_sense_nodrop` 27 vs 34도 p=0.27.
- **gear에서는 vision-only만 촉각 모델들과 유의하게 다르다**(DAgger p=0.035, `_sense_nodrop` p=0.049, camera-drop p=0.004). MoE 두 모델은 DAgger와 같은 수준(p=1.0).
- **USB 성패는 seed가 거의 결정하지 않는다.** 두 모델이 같은 seed에서 엇갈린 횟수가, 두 모델이 서로 독립이라고 가정했을 때의 기대값과 비슷하다(예: `_sense` vs `_sense_nodrop` 29회 vs 기대 24회). 같은 장면이라도 매번 결과가 달라지는 확률적 과제라는 뜻이고, n=50에서 ±13%p 차이는 노이즈 범위다. gear는 26개 seed가 모든 모델에서 성공하고 엇갈림이 기대값보다 적어, "어려운 seed"가 일부 존재한다.

## 2. 왜 실패하나 — 최종 상태로 본 실패 유형

![failure modes](figures/sense_failure_modes.png)

### USB: 실패는 전부 "꽂기 직전"에서 난다
- 모든 모델·모든 에피소드에서 잡기는 성공한다(잡는 시점 53±1 step, 다시 잡기 0회). 실패는 전부 **플러그가 슬롯 위 9–24 mm에 얹힌 채 끝난 것**이다(성공 기준: x·y 각각 2 mm 이내, z 3 mm 이내).
- 두 유형으로 나뉜다.
  - **위치 어긋남**: 슬롯과 2 mm 이상 어긋난 채 얹힘.
  - **정렬됐지만 못 밀어 넣음**: 2 mm 이내로 맞췄는데 입구에 걸림.
- **위치 어긋남은 시각이 좌우한다.** vision-only 13건 > `_sense` 10 > `_sense_nodrop` 8 > camera-drop 6 > DAgger 4.
  - 촉각이 있는 DAgger는 이 유형이 vision-only의 1/3이다. 슬롯 가장자리에 닿았을 때 촉각이 접촉 위치를 알려 주는 효과로 해석된다.
  - **감각을 무작위로 빼고 학습한 `_sense`는 위치 어긋남이 vision-only 쪽으로 늘었다(4 → 10).** 학습의 30%를 일부 감각 없이 보낸 대가가 mm 단위 정렬 정밀도에서 나온 것이다. 성공률 차이(`_sense` 27 vs `_sense_nodrop` 34)도 이 유형의 증가와 방향이 같다.
- **못 밀어 넣는 유형은 촉각 모델에서 오히려 많다**(DAgger 11, vision-only 6). 촉각 모델은 슬롯 근처까지 더 정확히 가져가지만, 마지막 삽입 동작에서 막힌다. 남은 병목은 정렬이 아니라 **삽입 동작 자체**다.

### gear: 촉각이 "축에 끼우기"를 해결한다
- 실패는 **기어가 축에 안 들어감**과 **축에 들어갔지만 못 돌림**으로 나뉜다.
- **vision-only는 실패 16건 중 15건이 "축에 안 들어감"이다.** 촉각 모델은 이 유형이 3–4건으로 줄어든다. gear에서 촉각 모델이 vision-only보다 나은 이유(유의, 1절)가 이 한 단계에 모여 있다.
- 잡을 때의 위치 오차가 클수록 모든 촉각 모델의 성공률이 낮다. 오차가 중앙값(7 mm) 이상인 seed에서 DAgger는 23/25 → 20/25다.
- MoE 두 모델의 실패 구성은 DAgger와 같다(축 미삽입 4, 회전 실패 3–4). 감각 제거 학습이 gear에서는 해가 없었다.

## 3. 모델은 어떤 감각을 쓰나

### 학습 프레임 (B200, `_sense` 모델, 상태별 128 프레임)

![sense shares](figures/sense_shares.png)

- **모든 상태에서 gripper view의 기여가 가장 크다.** gear의 "막힘" 상태에서 79%, USB의 "가장자리에 어긋남"에서 65%.
- 촉각의 기여는 작지만 0보다 크다(8–22%, 95% 구간이 0을 넘음). USB에서는 삽입이 진행될수록 커진다(rim 10% → 미끄러져 들어감 19% → 삽입됨 22%).
- 감각을 뺐을 때의 행동 변화도 같은 순서다. gear 막힘 상태에서 gripper view를 빼면 0.244, 촉각을 빼면 0.008이다.
- **router는 촉각 expert를 거의 고르지 않는다**(top-2 가중치 0.00–0.13). 측정된 촉각 기여는 촉각 expert가 아니라 **VLM 본체에 들어간 촉각 토큰**에서 나온다. 즉 MoE의 촉각 expert는 학습되지 않았고, 촉각 정보는 기존 OpenVTLA 경로로만 쓰인다.
  - 원인: 촉각 expert의 단독 효용이 두 카메라보다 항상 작아서, 효용으로 학습되는 router가 top-2에 두 카메라를 고정했다. 촉각 expert는 gradient를 거의 받지 못한다.

### 테스트 중 (trace, 실제 시뮬레이터 호출)
- chip `_sense`, 1 에피소드(396회 호출, 성공) 기준. 행동 변화량은 50-step chunk RMS, 정규화 단위.

| | top view | gripper view | touch | 촉각 expert top-2 가중치 |
|---|---|---|---|---|
| 잡기 전 (96회) | 0.008 | 0.076 | 0.006 | 0.001 |
| 쥔 뒤 (300회) | 0.005 | 0.059 | 0.003 | 0.020 |

- 테스트 중에도 학습 프레임과 같은 경향이다. 행동은 gripper view에 가장 민감하고(촉각의 10–20배), 촉각 expert는 사실상 꺼져 있다.
- 추적이 끝난 모델: USB `_sense` 8회(성공 3/실패 5), USB `_sense_nodrop` 7회(5/2), gear `_sense_nodrop` 7회(5/2), chip `_sense_nodrop` 8회(8/0). 호출 단위 평균은 다음과 같다.

| 모델 | 구간 | top view | gripper view | touch | 촉각 expert 가중치 |
|---|---|---|---|---|---|
| USB `_sense` | 쥔 뒤, 성공 / 실패 | 0.027 / 0.015 | 0.020 / 0.021 | 0.007 / 0.008 | 0.09 / 0.11 |
| USB `_sense_nodrop` | 쥔 뒤, 성공 / 실패 | 0.046 / 0.051 | 0.063 / 0.051 | 0.013 / 0.012 | 0.02 / 0.03 |
| gear `_sense_nodrop` | 쥔 뒤, 성공 / 실패 | 0.009 / 0.023 | 0.124 / 0.191 | 0.010 / 0.022 | 0.07 / 0.06 |
| chip `_sense_nodrop` | 잡기 전 / 쥔 뒤 (모두 성공) | 0.022 / 0.009 | 0.294 / 0.059 | 0.013 / 0.008 | 0.06 / 0.06 |

같은 step에 놓고 본 시간축(성공 에피소드와 실패 에피소드는 끝나는 시점이 달라서 비율이 아니라 step으로 맞춤):

![trace by step](figures/trace_by_step.png)

- **USB: 실패는 "감각에 반응하지 않는 정지"다.**
  - 두 모델 모두 step 60–120(슬롯 위로 옮겨 맞추는 구간)에서 **top view의 영향이 가장 크다.** 성공 에피소드에서 이 정점이 더 높다(`_sense` 0.08 vs 실패 0.05).
  - step 130 이후(삽입 구간)에는 모든 감각의 영향이 0.005–0.02로 떨어진다. 실패 에피소드는 300 step 끝까지 이 상태로 남는다. 플러그가 슬롯 위에 얹혀 있는데도, 어느 감각을 빼도 행동이 거의 바뀌지 않는다.
  - 해석: 실패 원인은 정보가 없어서가 아니다(촉각은 접촉을 보고 있다). **정책이 그 정보로 동작을 바꾸지 않는 것**이다. 정렬이 틀어진 상태에서 다시 들어 올려 재정렬하는 회복 행동이 학습되지 않았다. 2절의 "정렬됐지만 못 밀어 넣음/어긋남" 두 유형 모두 이 정지로 끝난다.
  - 촉각 expert는 USB `_sense`의 접촉 구간에서만 가중치 0.09–0.11로 일부 쓰인다. 학습 프레임의 sliding_in 0.13과 같다.
- **gear: 실패는 "감각에 과민한 흔들림"이다.**
  - step 180 이후(기어를 축에 맞추는 구간)에 실패 에피소드에서 gripper view 영향이 0.3 이상으로, 촉각 영향이 0.03으로 성공의 2–3배가 되어 끝까지 높게 유지된다.
  - 해석: 축 끝에 걸린 상황에서 정책은 감각 하나만 바뀌어도 행동이 크게 달라지는 불안정한 상태다. 기어를 밀고 비트는 동작이 반복되다가 끝난다(영상 `gear_assembly_1`, `_3`).
- 정리하면, USB는 접촉 후 감각에 **둔해서**, gear는 접촉 후 감각에 **과민해서** 실패한다. 둘 다 접촉 단계의 행동 문제다. 다음 개선 대상은 감각 입력이 아니라 접촉 후 회복 데이터(DAgger)와 행동의 안정성이다.
- 주의
  - 실패 에피소드가 모델당 2–5개다.
  - nodrop 모델은 감각이 빠진 입력을 학습한 적이 없어서 영향의 절대 크기가 부풀려진다. 모델 간 크기 비교는 하지 않고, 같은 모델 안에서 성공과 실패만 비교했다.
- gear `_sense`는 추적 평가 중이다.

### 학습 프레임의 "촉각 기여가 작다" vs 기존 결과 "촉각을 끊으면 gear 18→0"
두 결과는 서로 다른 개입을 쟀기 때문에 모순이 아니다.
- **Shapley / trace는 촉각을 "제거"(mask)한다.** 감각 제거로 학습한 모델은 촉각이 없을 때 gripper view로 대신할 수 있다. 쥔 기어는 gripper 카메라에도 보인다. 그래서 *빠진* 촉각의 비용이 작다. 이 기여는 다른 감각과 **겹치지 않는 몫**이다.
- **기존 notouch 실험은 촉각을 "접촉 없음" 프레임으로 바꿨다.** 모델에게 "아무것도 안 쥐었다"는 거짓 정보를 준 것이다. 촉각이 있는 모델은 이 신호를 믿고 행동을 바꾼다. 거짓 신호를 그대로 따른다는 점에서 **모델이 촉각을 실제로 읽는다**는 증거다.
- 정리: 이 데이터에서 촉각은 gripper view와 **대체로 겹치는 정보**를 주지만, 모델은 그 신호를 행동 결정에 쓴다. 겹치지 않는 고유 기여는 gear의 "축에 끼우기", USB의 "가장자리 정렬"처럼 특정 접촉 단계에 몰려 있다(2절).

## 4. 결론

0. **테스트 중 실패 양상:** USB는 접촉 후 어떤 감각에도 반응하지 않고 멈춘다. gear는 접촉 후 gripper view·촉각에 과민하게 흔들린다(3절 trace).
1. **USB `_sense`가 낮은 이유:** 감각 제거 학습으로 슬롯 정렬 정밀도가 떨어졌다. 위치 어긋남 실패가 4건(DAgger) → 10건으로 늘었고, 3k step이라는 짧은 학습도 겹쳤다. 다만 n=50에서는 통계적으로 유의하지 않다.
2. **MoE 구조가 성능을 바꾸지 않은 이유:** 촉각 expert가 router에 선택되지 않아 학습되지 않았다. 남은 두 카메라 expert도 base residual 위의 작은 보정이다. 성능은 사실상 base OpenVTLA가 결정한다(`_sense_nodrop` ≈ DAgger).
3. **감각별 역할**
   - gripper view는 전 구간에서 행동을 결정한다.
   - top view는 접근 단계에서 보조한다.
   - 촉각은 정보가 gripper view와 많이 겹치지만, DAgger 기준으로 vision-only 대비 gear 축 미삽입을 15→3건, USB 위치 어긋남을 13→4건으로 줄인다.
4. **다음에 할 것**
   - 촉각 expert가 실제로 쓰이게 만든다. 촉각 expert를 top-k에서 항상 포함하거나(shared expert), 접촉 단계에서만 router 가중치 하한을 둔다.
   - USB의 "정렬됐지만 못 밀어 넣음"은 감각 문제가 아니라 삽입 동작 문제다. 해당 단계의 DAgger 데이터를 보강한다.

## 영상 (HF `yrpark/openvitac-presentation-videos`, `sense_moe/`)

| 파일 | 내용 |
|---|---|
| `insert_USB_0_success_…_seed10000` | USB 성공 |
| `insert_USB_1_xy_misaligned_at_slot_…_seed10005` | 슬롯과 어긋난 채 얹힘 (`_sense_nodrop`) |
| `insert_USB_2_aligned_but_not_pushed_in_…_seed10011` | 1.1 mm 이내로 맞췄으나 입구에서 걸림 |
| `insert_USB_3_xy_misaligned_at_slot_sense_seed10006` | 감각 제거 모델의 위치 어긋남 |
| `gear_assembly_0_success_…_seed10000` | gear 성공 |
| `gear_assembly_1_gear_not_on_shaft_…_seed10008` | 축에 안 들어감 (`_sense_nodrop`) |
| `gear_assembly_2_on_shaft_not_rotated_sense_seed10008` | 축에는 들어갔으나 못 돌림 |
| `gear_assembly_3_gear_not_on_shaft_vision-only_seed10005` | vision-only의 대표 실패: 축 옆 8 mm에서 멈춤 |

영상 상단에 모델, 성공률, seed, 실패 유형, 최종 오차(mm)가 표시된다. grasp_chip은 평가가 진행되는 대로 추가한다.

## 재현
- `scripts/analysis/analyze_sense.py`: 실패 유형과 짝지은 비교 → `analysis/episodes.json`
- `scripts/analysis/analyze_trace.py <tag>`: 테스트 중 감각 영향
- `scripts/analysis/plot_sense_analysis.py`: 그림
- `scripts/make_sense_clips.py episodes.json <out>`: 영상
- trace 켜기: 서버 환경변수 `OPENPI_MOE_TRACE=<file.jsonl>`. 호출당 4개 배치로 풀기 때문에 추론 시간이 약간 늘지만, 실제 행동은 같다(차이 < 1e-6).
