# 평가 결과 종합

3090 시뮬레이터, seed 10000부터 연속 평가 (100회 = 10000-10099, 20회 = 10000-10019). **(20회)** 표시는 아직 20회만 평가한
결과로, 100회 평가가 끝나면 갱신합니다.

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
