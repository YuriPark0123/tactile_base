# 평가 결과 종합

3090 시뮬레이터, seed 10000부터 연속 평가 (100회 = 10000-10099, 20회 = 10000-10019). **(20회)** 표시는 아직 20회만 평가한
결과로, 100회 평가가 끝나면 갱신합니다.

## 접촉 구간 카메라 하나 차단 학습 (DAgger 데이터 + 학습 방식)

DAgger 데이터로 학습할 때, 접촉 프레임에서 카메라 하나를 확률적으로 입력에서 빼는 방식입니다.
목표는 모든 task에서 일반 DAgger보다 높고, gear와 grasp_chip은 baseline보다도 높은 것입니다.

### 학습 데이터: demo만 (DAgger 데이터 사용 전)

| task | vision-only | OpenVTLA |
|---|---|---|
| insert_USB | 38% | 24% |
| empty_can_selection | 62% | 56% |
| gear_assembly | 79% | 84% |
| grasp_chip | 85% | 92% |

### 학습 데이터: demo + DAgger (DAgger 데이터 사용 후)

| task | vision-only | OpenVTLA | OpenVTLA + 카메라 차단 (가린 카메라) |
|---|---|---|---|
| insert_USB | 66% | 73% | **80% (16/20)** (머리) |
| empty_can_selection | 70% | 79% | **86%** (손목); 학습 seed 43: 70% (14/20) |
| gear_assembly | 평가 중 | 86% (43/50) | **92% (46/50)** (머리) |
| grasp_chip | 83% (25/30) | 88% | 아직 안 함 |

- 각 표 안의 모델은 task마다 같은 데이터로 학습했습니다.
  - demo만: demo 100개로 20k step 학습했습니다.
  - demo + DAgger: demo와 DAgger 데이터를 1:1로 섞어, 같은 입력의 demo 모델에서 시작해 5k step 학습했습니다.
- 카메라 차단은 OpenVTLA + DAgger와 데이터, 시작점, step이 모두 같고 학습 방식만 다릅니다.
- gear의 DAgger 데이터는 선별 데이터입니다. 선별 전 데이터로 학습한 결과는 vision-only 24% (24/50), OpenVTLA 57%입니다.
- 별도 표시가 없으면 100회 결과입니다. USB 카메라 차단은 20회 결과이고 50회 평가를 기다리고 있습니다. can 카메라 차단은 학습 seed를 바꾸자 재현되지 않았습니다.

**HF 모델:**
- `yrpark/openvtla-gear_assembly-dagger_sel_vdrop_head-r1`
- `yrpark/openvtla-insert_USB-dagger_vdrop_head-r1`
- `yrpark/openvtla-empty_can_selection-dagger_vdrop_wrist-r1`, `..._vdrop_wrist-r1_s43`

**config:** `openvtla_<task>_dagger_vdrop_head` / `_vdrop_wrist`. gear는 `openvtla_gear_assembly_dagger_sel_vdrop_head`입니다.

**학습 데이터** (비교 대상인 일반 DAgger 모델과 같은 데이터, demo : DAgger = 1 : 1 샘플링):

| task | demo | DAgger |
|---|---|---|
| gear_assembly | `gear_assembly_gelsight` 100 ep / 27,324 프레임 | `gear_assembly_dagger_sel_gelsight` (선별) 15 ep / 4,551 프레임 |
| insert_USB | `insert_USB_gelsight` 100 ep / 23,480 프레임 | `insert_USB_dagger_gelsight` 91 ep / 14,956 프레임 |
| empty_can_selection | `empty_can_selection_gelsight` 100 ep / 22,864 프레임 | `empty_can_selection_dagger_gelsight` 88 ep / 20,984 프레임 |
| grasp_chip | `grasp_chip_gelsight` 100 ep / 43,287 프레임 | `grasp_chip_dagger_gelsight` 59 ep / 26,336 프레임 |

**공통 학습 설정:**
- 시작 체크포인트: 각 task의 baseline (`openvtla_<task>/baseline/19999`, demo 100개로 20k step 학습).
- 5k step, batch는 일반 DAgger와 같고, lr은 warmup 200 step 후 2.5e-5에서 2.5e-6까지 cosine으로 줄입니다. 학습 seed는 42입니다 (can만 43도 학습).
- 데이터: `openvitac/<task>_gelsight`(demo)와 `openvitac/<task>_dagger_gelsight`(DAgger)를 1:1로 샘플링합니다.
  - gear는 DAgger 대신 `openvitac/gear_assembly_dagger_sel_gelsight`(선별 데이터)를 씁니다.
  - 선별 데이터는 r1+r2 DAgger 57개 개입 중 잘못된 개입(정상적으로 기어가 안착 중인데 끼어든 경우)을 뺀 15개 회복 구간입니다 ([dagger.md](dagger.md) "gear 데이터 선별").
- 차단 방식: 접촉 프레임에서 지정한 카메라의 이미지 토큰 전체를 확률 0.5로 attention에서 뺍니다. 샘플마다 따로 정합니다.
  - 다른 카메라와 촉각은 그대로입니다. 추가 loss는 없고, 추론할 때는 모든 카메라를 씁니다.
- 접촉 판정: 그리퍼가 닫혀 있고(손가락 위치 < 35 mm), 촉각 접촉 판별기가 접촉이라고 할 때입니다.
  - 판별기는 AnyTouch2 cls_pool2 토큰(센서별 평균)에 대한 로지스틱 회귀입니다 (`src/openpi/tactile/contact_probes/<task>.npz`).
  - held-out AUROC: gear 0.97, USB 0.88, can 0.92, chip 0.97.
- 평가: 3090 시뮬레이터, seed 10000부터 연속, 일반 DAgger 평가와 같은 task config입니다.

**비교용 (같은 데이터, 다른 차단 방식):**

| task | 차단 없음 | 머리만 | 손목만 | 둘 다 (각 p=0.3) |
|---|---|---|---|---|
| gear (선별 데이터) | 86% (43/50) | **92% (46/50)** | – | 75% (15/20) |
| insert_USB | 73% (73/100) | **80% (16/20)** | 65% (13/20) | 58% (58/100) |
| empty_can | 79% (79/100) | – | **86% (86/100)** / 70% (14/20, seed 43) | 79% (79/100) |
| grasp_chip | 88% (88/100) | – | – | 85% (17/20) |

**해석:**
- 카메라 하나만 가리면 오르고, 둘 다 가리면 USB처럼 정렬 정보가 사라지는 task에서는 크게 떨어집니다.
- 진단에서 행동은 거의 카메라와 관절 상태로 정해졌고, 촉각을 바꿔 넣었을 때의 영향은 노이즈 수준이었습니다.
  접촉 구간에서 카메라 하나를 빼면 한 시점에 과하게 의존하지 못하고, 남은 카메라와 촉각을 함께 써야 합니다.
- gear와 USB에서는 머리 카메라를 빼는 것이 맞았습니다.
  - 삽입 단계에서 머리 카메라는 멀고 가려지며, 정렬 정보는 손목 카메라와 촉각이 줍니다 (gear 막힘/안착 판별: 손목 0.964, 촉각 0.906).
- gear의 57%에서 86%로의 향상은 데이터 선별 효과이고, 카메라 차단이 그 위에 +6%p를 더했습니다.

**남은 일:**
- USB `vdrop_head` 50회 평가가 남았습니다.
- can은 학습 seed 사이 차이가 큽니다. 같은 seed 20개에서 19/20 대 14/20입니다.
- 가릴 카메라가 task마다 다릅니다. 그래서 task와 상관없이 카메라 하나를 무작위로 빼는 `_vdrop_one`을 학습할 예정입니다.
  - grasp_chip은 여기에 DAgger 비율을 25%로 낮춘 `_mix25_vdrop_one`도 학습합니다 ([dagger.md](dagger.md) "목표 기준과 카메라 하나 차단").

## baseline / DAgger / vision-only

| task | baseline (OpenVTLA) | DAgger | DAgger + event head | vision-only | vision-only DAgger |
|---|---|---|---|---|---|
| insert_USB | 24% (24/100) | **73% (73/100)** | 56% (56/100) | 38% (38/100) | 66% (66/100) |
| gear_assembly | **84% (84/100)** | 57% (57/100) | 72% (72/100) | 79% (79/100) | 24% (24/50, 50회) |
| empty_can_selection | 56% (56/100) | **79% (79/100)** | 76% (76/100) | 62% (62/100) | 70% (70/100) |
| grasp_chip | **92% (92/100)** | 88% (88/100) | 95% (19/20, 20회, 100회 평가 중) | 85% (85/100) | 83% (25/30, 30회) |

굵은 글씨는 100회 결과 중 task별 최고 성공률입니다 (20회 결과는 오차가 ±10%p 정도라 비교에서 뺐습니다).
baseline의 처음 20개 seed (10000-10019) 결과: insert_USB 3/20, gear 17/20, empty_can 12/20, grasp_chip 19/20.

- 모델 정의:
  - baseline: pi0.5 + AnyTouch2 촉각 토큰, demo 100개로 20k step 학습. HF `yrpark/openvtla-<task>`.
  - DAgger: baseline에서 시작해 demo:DAgger 데이터를 50:50으로 섞어 5k step 추가 학습.
  - DAgger + event head: DAgger에 촉각 이벤트 분류 loss(BCE, 가중치 0.1)를 더한 것. event head는 학습할 때만 쓰입니다.
  - vision-only: baseline과 같은 데이터와 설정에서 촉각 토큰만 뺀 것. HF `yrpark/pi05-vision-<task>`.
- 표의 DAgger 수치는 task별 최종 데이터로 학습한 모델입니다.
  - HF 이름 (`-<r>`): insert_USB `r1`, empty_can / grasp_chip `r2`, gear `still-r3`.
  - gear 최종 데이터는 r1+r2 데이터에서 회복 스크립트의 정지 프레임을 잘라낸 것입니다. 자르기 전 데이터로 학습한 모델은 8/20 이하였습니다.
  - 이전 라운드 결과 (참고, 모두 20회): empty_can r1 13/20 (event 14/20), gear r1 8/20 (event 5/20), gear r2 3/20 (event 6/20).
- grasp_chip vision-only: seed 10030은 시뮬레이터가 느린 상태로만 떠서 첫 평가에서 빠졌고, 따로 다시 돌려 성공했습니다 (85/100).
  - 같은 seed로 비교하면 vision만 실패한 경우가 7회, baseline만 실패한 경우가 1회입니다 (McNemar p ≈ 0.07).
- DAgger 100회: gear는 20회 (13/20)보다 크게 낮아져 baseline보다 나쁩니다 (57% vs 84%).
  - grasp_chip은 baseline과 비슷합니다 (88% vs 92%).
- baseline 실패 원인 (100회):
  - gear: 16회 모두 기어 삽입 후 회전 중 맞물림이 미끄러짐.
  - empty_can: 44회 중 39회가 무게를 잘못 판단해 다른 캔을 고름.
  - grasp_chip: 8회 (충돌 4, 과도하게 쥠 2, 시간 초과 2).
- DAgger vs DAgger + event head (100회): gear는 event가 높고 (72% vs 57%), insert_USB는 일반 DAgger가 높습니다 (73% vs 56%).
  - 두 task 모두 차이가 15%p 이상이라 우연으로 보기는 어렵습니다 (p ≈ 0.02 / 0.01).
  - empty_can은 차이가 없습니다 (79% vs 76%).
  - gear 실패: 끼운 뒤 회전하지 않고 멈춤 35 → 24회, 회전 중 미끄러짐 8 → 4회.
  - insert_USB 실패: 슬롯 입구에 걸림 17 → 26회, 슬롯 위 14 mm 이상 10 → 18회.
- 진행 중: grasp_chip DAgger + event head 100회.

자세한 내용: [dagger.md](dagger.md), [vision_baseline.md](vision_baseline.md).

## 촉각 DAgger vs vision-only DAgger (같은 DAgger 데이터, 입력만 다름)

| task | baseline → DAgger (촉각) | vision-only → vision-only DAgger | 차이 (촉각 − vision, DAgger 후) |
|---|---|---|---|
| insert_USB | 24% → **73%** (+49) | 38% → 66% (+28) | +7 |
| empty_can_selection | 56% → **79%** (+23) | 62% → 70% (+8) | +9 (올바른 캔 선택 82% vs 72%) |
| gear_assembly | 84% → 57% (−27) | 79% → 24% (−55, 50회) | +33 |
| grasp_chip | 92% → 88% (−4) | 85% → 83% (−2, 30회) | +5 (같은 seed 30개: 27/30 vs 25/30) |

- 같은 DAgger 데이터로 학습해도, DAgger 후 성공률은 4개 task 모두 촉각 모델이 높습니다. 향상폭은 성능이 낮던 USB, empty_can에서 촉각 쪽이 훨씬 큽니다.
- grasp_chip은 baseline이 이미 90% 안팎이라 DAgger로 오를 여지가 거의 없어, 두 모델 모두 소폭 하락했습니다 (100회 vs 30회라 차이는 오차 범위).
- empty_can 향상은 대부분 캔 선택(무게 판단) 개선에서 나옵니다. 캔 선택은 카메라로 구분할 수 없는 정보입니다.


## 성능이 좋지 않았던 실험 (요약)

모두 같은 DAgger 데이터에서 학습 방식만 바꾼 것입니다. 괄호 안은 일반 DAgger 대비 차이이고, gear는 선별 데이터 기준입니다.

- **카메라 둘 다 차단 (`_vdrop`, 각 카메라 p=0.3):** USB 58/100 (−15), can 79/100 (0), chip 17/20 (−3), gear 15/20 (선별만 한 모델 86% 대비 −11).
- **촉각 attention 하한 (`_tacattn`):** 접촉 구간에서 행동 토큰의 촉각 attention이 4% 미만이면 차이만큼 벌점을 줍니다.
  - 결과: gear 34/50 (68%), USB 14/20 (−3), can 11/20 (−24, 실패는 모두 다른 캔 선택), chip 평가 중.
  - attention 비중만 올라가고 유용한 정보는 늘지 않은 것으로 봅니다.
- **event head, v2 라벨 (`_event_v2*`):** 촉각으로 접촉 상태 분류를 보조 loss로 학습합니다.
  - 결과: USB 65/100 (−8), can 75/100 (−4), chip 27/30 (+2, baseline 92% 미달), gear 선별 데이터 14/20 (70%).
- **접촉 상태 토큰 (`_state_v2`):** 예측한 접촉 상태를 행동 expert에 토큰 하나로 넣습니다.
  - 결과: USB 56/100 (−17), can 65/100와 62/100 (seed 2개), chip 25/30와 26/30.
- **gear r5 데이터 + 접촉 상태 토큰 / event head:** 20/50, 25/50.
- **margin loss (예전 실험):** 잘못된 촉각을 넣으면 손실이 더 커지도록 강제합니다. USB 0/53으로 중단했습니다.
