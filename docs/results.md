# 평가 결과 종합

**주장:** DAgger 데이터를 더 모으지 않고, 같은 DAgger 데이터에서 촉각을 더 쓰게 하는 학습 방식(접촉 구간 카메라 하나 차단)만으로 성능이 오른다.

이 주장을 뒷받침하려면 같은 데이터로 학습한 모델끼리 비교해 다음을 보여야 합니다.
1. 촉각이 쓸모 있다: 같은 데이터에서 OpenVTLA가 vision-only보다 높다.
2. DAgger 데이터가 촉각 모델에 더 유리하다: DAgger로 오른 폭이 OpenVTLA에서 더 크다.
3. 학습 방식이 효과가 있다: 같은 DAgger 데이터에서 카메라 차단 모델이 일반 DAgger보다 모든 task에서 높고, gear와 grasp_chip은 baseline보다도 높다.
4. 그 향상이 촉각 덕분이다:
   - 같은 카메라 차단을 vision-only에 적용하면 그만큼 오르지 않는다.
   - 진단에서 촉각 사용(attention, 촉각 교체 시 행동 변화)이 커진다.

평가는 3090 시뮬레이터에서 seed 10000부터 연속으로 돌렸습니다. 별도 표시가 없으면 100회 결과이고, 20회 결과는 오차가 ±10%p 정도입니다.

## 1. 학습 데이터: demo만 (DAgger 데이터 사용 전)

| task | vision-only | OpenVTLA |
|---|---|---|
| insert_USB | **38%** | 24% |
| empty_can_selection | **62%** | 56% |
| gear_assembly | 79% | **84%** |
| grasp_chip | 85% | **92%** |

- 두 모델 모두 demo 100개로 20k step 학습했습니다. 다른 점은 촉각 토큰(AnyTouch2) 입력 여부뿐입니다.
- DAgger 전에는 USB와 can에서 vision-only가 더 높습니다.
  - baseline 실패 원인: USB는 슬롯 입구에 걸림, can은 44회 중 39회가 무게를 잘못 판단해 다른 캔을 고름.
  - 이 실패에서 벗어나는 상태가 demo에 없습니다.
- HF: `yrpark/pi05-vision-<task>`, `yrpark/openvtla-<task>`.

## 2. 학습 데이터: demo + DAgger (같은 DAgger 데이터)

| task | vision-only | vision-only + 카메라 차단 | OpenVTLA | OpenVTLA + 카메라 차단 (가린 카메라) |
|---|---|---|---|---|
| insert_USB | 66% | 50% (10/20) (머리) | **73%** | 68% (34/50) (머리) |
| empty_can_selection | 70% | 90% (18/20) (손목) | 79% | **86%** (손목); 학습 seed 43: 70% (14/20) |
| gear_assembly | 75% (15/20) | 90% (18/20) (머리) | 86% (43/50) | **92% (46/50)** (머리) |
| grasp_chip | 83% (25/30) | 학습 예정 | 88% | **92% (46/50)** (무작위 하나) |

- 한 행 안의 모델은 모두 같은 데이터로 학습했습니다.
  - demo와 DAgger를 1:1로 샘플링하고, 같은 입력의 demo 모델(1번 표)에서 시작해 5k step 학습했습니다.
  - 카메라 차단은 같은 입력의 일반 DAgger 모델과 데이터, 시작점, step이 모두 같고 학습 방식만 다릅니다.
- gear의 DAgger 데이터는 선별 데이터입니다(잘못된 개입을 뺀 회복 구간).
  - 선별 전 데이터로 학습한 결과: vision-only 24% (24/50), OpenVTLA 57%.
- 주장 2번: DAgger로 오른 폭은 USB가 OpenVTLA +49 대 vision-only +28, can이 +23 대 +8입니다.
  - DAgger 후에는 4개 task 모두 OpenVTLA가 높습니다.
  - can은 올바른 캔 선택률이 82% 대 72%입니다.
- 주장 3번:
  - gear는 같은 데이터 대비 +6, baseline 대비 +8입니다.
  - USB는 50회에서 68% (34/50)로 DAgger(73%)보다 낮습니다. 처음 20회는 16/20이었지만 나머지 30회는 18/30이었습니다.
  - grasp_chip은 카메라를 무작위로 하나 가리는 방식(`vdrop_one`)이 92% (46/50)입니다. DAgger(88%)보다는 높고 baseline(92%)과는 같습니다. 머리만 / 손목만 차단은 각각 18/20입니다.
  - can은 seed 42에서 +7이지만 학습 seed 43에서는 재현되지 않았습니다(같은 seed 20개 기준 19/20 대 14/20).
  - grasp_chip은 아직 학습하지 않았습니다.
- 주장 4번 (vision-only 대조군, 같은 카메라 차단):
  - USB 머리 차단, 같은 seed 20개(10000–10019) 기준:
    - vision-only: 17/20 → 10/20 (−7)
    - OpenVTLA: 14/20 → 16/20 (+2)
  - 같은 차단이 vision-only는 크게 떨어뜨리고 OpenVTLA는 떨어뜨리지 않습니다. 촉각이 있어야 카메라 하나를 잃어도 버틴다는 뜻입니다.
  - 다만 진단에서는 USB OpenVTLA의 촉각 교체 Δ가 늘지 않았습니다. 촉각이 어떤 경로로 보완하는지는 아직 설명하지 못합니다.
  - can 손목 차단, 같은 seed 20개 기준:
    - vision-only: 14/20 → 18/20 (+4, 올바른 캔 선택 18/20)
    - OpenVTLA: 16/20 → 19/20 (seed 42) / 14/20 (seed 43)
  - can에서는 vision-only도 똑같이, 혹은 더 오릅니다. can의 향상은 촉각 덕분이라고 할 수 없습니다.
    - 원인 후보: 이 시뮬레이터에서는 무게가 카메라에 보입니다. 손목 카메라만으로 빈 캔과 무거운 캔을 0.976으로 구분합니다(3-1).
    - 손목 카메라 차단은 무게 판단을 머리 카메라(팔 자세)로 옮기게 만든 것일 수 있습니다. 확인이 필요합니다.
  - gear 머리 차단, 같은 seed 20개 기준:
    - vision-only: 15/20 → 18/20 (+3)
    - OpenVTLA: 18/20 → 18/20
  - gear에서도 vision-only가 똑같이 오릅니다. 진단(촉각 사용이 늘지 않음)과 일치합니다.
  - **정리:** 접촉 구간 카메라 차단의 향상은 can과 gear에서 vision-only에도 나타납니다. 촉각 특유의 효과가 아니라, 접촉 중 특정 카메라에 기대지 않게 하는 일반적인 정규화로 보는 것이 맞습니다.
    - 촉각이 있어야 버티는 경우는 USB 하나입니다. 그 USB도 OpenVTLA가 DAgger보다 낮습니다.

## 3. 촉각을 실제로 쓰는가 (진단)

`scripts/tactile_reliance.py`로 측정했습니다. empty_can DAgger 프레임 중 무거운 캔을 든 상태 24개를 썼습니다.
- 촉각 attention: 행동 토큰의 attention 중 촉각 토큰에 가는 비율
- Δ: 입력을 바꿨을 때 정규화된 행동이 평균적으로 얼마나 변하는지
- 노이즈 Δ: noise seed만 바꿨을 때의 변화로, "영향 없음"의 기준값

| 모델 (empty_can) | 성공 | 촉각 attention | 촉각 교체 Δ | 노이즈 Δ | 카메라 전부 가림 Δ |
|---|---|---|---|---|---|
| OpenVTLA (demo) | 56% | 0.6% | 0.009 | 0.004 | 0.316 |
| vision-only + DAgger | 70% | – | – | 0.011 | 0.322 |
| OpenVTLA + DAgger | 79% | 1.4% | 0.013 | 0.011 | 0.314 |
| OpenVTLA + DAgger + 두 카메라 차단 | 79% | 0.9% | 0.009 | 0.015 | 0.188 |
| **OpenVTLA + DAgger + 손목 카메라 차단** | **86%** | **2.1%** | **0.064** | 0.016 | 0.296 |
| OpenVTLA + DAgger + 손목 카메라 차단 (학습 seed 43) | 70% (14/20) | 1.7% | 0.029 | 0.017 | – |

- 손목 카메라 차단 모델에서만 촉각을 바꾸면 행동이 노이즈의 4배만큼 바뀝니다. 다른 모델은 모두 노이즈 수준입니다.
  - 이 모델은 카메라 의존(카메라 전부 가림 Δ)은 그대로 두고 촉각을 추가로 씁니다.
- 두 카메라를 다 가린 모델은 카메라 의존만 줄고 촉각 사용은 늘지 않았습니다.
- 같은 방식을 학습 seed만 바꾼 모델(seed 43)은 촉각 교체 Δ가 노이즈의 1.7배로, seed 42(4배)보다 촉각을 덜 씁니다. 성공률도 낮습니다(같은 seed 20개 기준 14/20 대 19/20).
  - 즉, 같은 학습 방식 안에서도 촉각을 더 쓰는 모델이 더 잘합니다.
  - 동시에 이 방식이 촉각 사용을 안정적으로 끌어내지는 못한다는 뜻입니다.

**gear** (선별 데이터, 기어를 쥔 상태 3종 평균; 쥐기 전 상태는 제외):

| 모델 (gear) | 성공 | 촉각 attention | 촉각 교체 Δ | 노이즈 Δ | 머리 가림 Δ | 손목 가림 Δ |
|---|---|---|---|---|---|---|
| OpenVTLA + DAgger (선별) | 86% | 0.4% | 0.016 | 0.008 | 0.066 | 0.231 |
| OpenVTLA + DAgger + 머리 카메라 차단 | 92% | 0.3% | 0.013 | 0.009 | 0.005 | 0.187 |

- gear의 향상은 촉각 사용 증가로 설명되지 않습니다. 촉각 교체 Δ가 그대로이고, 촉각 attention도 늘지 않았습니다.
- 바뀐 것은 접촉 구간에서 머리 카메라 의존이 사라진 것입니다(가림 Δ 0.066 → 0.005). 대신 손목 카메라와 나머지 입력을 씁니다.
- 즉, can은 "촉각을 더 쓰게 된" 향상이고, gear는 "접촉 중 머리 카메라에 기대지 않게 된" 향상입니다.

**insert_USB** (접촉 상태 3종 평균: 입구에 걸림 / 들어가는 중 / 삽입됨):

| 모델 (USB) | 성공 | 촉각 attention | 촉각 교체 Δ | 노이즈 Δ | 머리 가림 Δ | 손목 가림 Δ |
|---|---|---|---|---|---|---|
| OpenVTLA + DAgger | 73% | 0.4% | 0.003 | 0.002 | 0.033 | 0.034 |
| OpenVTLA + DAgger + 머리 카메라 차단 | 68% (34/50) | 0.4% | 0.002 | 0.002 | 0.002 | 0.035 |

- USB도 gear와 같습니다. 촉각 사용은 그대로이고, 접촉 중 머리 카메라 의존만 사라졌습니다(0.033 → 0.002).

**정리:**
- 손목 카메라 차단(can)은 촉각을 더 쓰게 만들었습니다.
- 머리 카메라 차단(gear, USB)은 접촉 중 머리 카메라를 무시하게 만들었을 뿐, 촉각 사용은 늘지 않았습니다.
- 따라서 지금은 "촉각 덕분"이라는 주장(4번)을 can 한 경우만 뒷받침합니다. 그 can도 학습 seed를 바꾸면 성공률이 재현되지 않았습니다.
- gear와 USB의 향상이 촉각과 무관하다면, vision-only에 머리 카메라 차단을 해도 비슷하게 올라야 합니다. 그래서 vision-only 대조군이 결정적입니다.

## 3-1. 어느 카메라를 가려야 하는가 (분석 중)

두 가지 규칙을 검증하고 있습니다.

**A. 촉각으로 대체할 수 있는 카메라를 가린다** (`scripts/view_redundancy_probe.py`)
- 접촉 상태를 (다른 카메라 + 촉각)으로 맞히는 held-out probe에서, 그 카메라를 빼도 손실이 없으면 대체 가능하다고 봅니다.
- 접촉 구간 손실(AUROC):

| task | 머리를 뺄 때 | 손목을 뺄 때 | A의 예측 | 실제로 나은 쪽 |
|---|---|---|---|---|
| empty_can | −0.026 | +0.024 | 머리 | 손목 (86%; 머리 60%, 12/20) |
| gear | −0.003 | +0.011 | 머리 | 머리 (92%; 손목 82%, 41/50) |
| insert_USB | −0.006 | −0.007 | 구분 안 됨 | 머리 68% (34/50) ≥ 손목 65% (13/20) |
| grasp_chip | 0.000 | +0.008 | 머리 (약함) | 차이 없음: 머리 18/20, 손목 18/20 (`vdrop_one` 19/20) |

- can과 USB에서 맞지 않습니다.
- 카메라 하나만으로도 접촉 상태를 0.95–0.98로 맞혀서, 이 측정으로는 정렬 정밀도처럼 행동에 필요한 정보 차이가 드러나지 않습니다.
- can은 손목 카메라만으로 빈 캔과 무거운 캔을 0.976으로 구분합니다. 무거운 캔을 들 때 팔 자세나 드는 높이가 화면에 드러나는 것으로 보이며, 확인이 필요합니다.

**B. 접촉 중 모델이 가장 많이 기대는 카메라를 가린다** (DAgger 모델의 카메라 가림 Δ)
- can DAgger는 손목에 기댑니다(무거운 캔: 손목 0.290, 머리 0.062). 실제로도 손목 차단이 나았으므로 B가 맞습니다.
  - 같은 seed 20개 기준: 손목 차단 19/20, 머리 차단 12/20 (실패 8회 중 7회가 다른 캔 선택).
- gear DAgger도 손목에 더 기댑니다(쥔 상태: 손목 0.231, 머리 0.066). B는 손목을 예측하지만, 실제로는 머리 차단이 나았습니다.
  - 50회 기준: 머리 차단 46/50, 손목 차단 41/50. B는 gear에서 틀립니다.
- USB DAgger는 접촉 중 두 카메라에 비슷하게 기댑니다(머리 0.033, 손목 0.034). 그래서 B로는 어느 쪽인지 정해지지 않지만, 머리를 가린 쪽이 약간 나았습니다(68% 대 65%, 둘 다 DAgger 73%보다 낮음).

**현재 결론:** A와 B 모두 task 전체를 설명하지 못합니다.

| task | A (대체 가능한 카메라) | B (가장 기대는 카메라) | 실제로 나은 쪽 |
|---|---|---|---|
| empty_can | 머리 ✗ | 손목 ✓ | 손목 |
| gear | 머리 ✓ | 손목 ✗ | 머리 |
| insert_USB | 구분 안 됨 | 구분 안 됨 | 머리 |
| grasp_chip | 머리 (약함) | 진단 전 | 머리/손목 미학습 (`vdrop_one` 19/20) |

- 대신 task 성격으로는 나뉩니다.
  - 삽입 task(gear, USB)에서는 머리 카메라를 가리는 것이 낫습니다. 정렬 정보는 손목 카메라와 촉각에 있고, 머리 카메라 의존을 없애면 향상됩니다(진단: 촉각 사용은 그대로).
  - 무게 판단 task(can)에서는 모델이 크게 기대는 손목 카메라를 가려야 촉각을 쓰게 됩니다.
- 카메라를 고르지 않는 `vdrop_one`(접촉 중 무작위로 하나)은 grasp_chip에서 19/20입니다. 다른 task 결과가 나오면, 고를 필요 없이 이 방식으로 통일할 수 있는지 판단합니다.
- grasp_chip 머리/손목 차단 결과가 나오면 이 구분을 한 번 더 확인합니다.

## 4. 카메라 차단 학습 상세

**방법:**
- 접촉 프레임에서 지정한 카메라의 이미지 토큰 전체를 확률 0.5로 attention에서 뺍니다. 샘플마다 따로 정합니다.
- 다른 카메라와 촉각은 그대로 둡니다. 추가 loss는 없고, 추론할 때는 모든 카메라를 씁니다.

**접촉 판정:** 그리퍼가 닫혀 있고(손가락 위치 < 35 mm), 촉각 접촉 판별기가 접촉이라고 할 때입니다.
- 판별기는 AnyTouch2 cls_pool2 토큰(센서별 평균)에 대한 로지스틱 회귀입니다 (`src/openpi/tactile/contact_probes/<task>.npz`).
- held-out AUROC: gear 0.97, USB 0.88, can 0.92, chip 0.97.
- vision-only 대조군도 같은 판별기로 게이트를 계산합니다. 촉각은 게이트 계산에만 쓰고 모델에는 넣지 않습니다.

**학습 설정:** 5k step, lr은 warmup 200 step 후 2.5e-5에서 2.5e-6까지 cosine으로 줄입니다. seed는 42입니다.

**학습 데이터** (demo : DAgger = 1 : 1 샘플링, 2번 표의 모든 모델 공통):

| task | demo | DAgger |
|---|---|---|
| gear_assembly | `gear_assembly_gelsight` 100 ep / 27,324 프레임 | `gear_assembly_dagger_sel_gelsight` (선별) 15 ep / 4,551 프레임 |
| insert_USB | `insert_USB_gelsight` 100 ep / 23,480 프레임 | `insert_USB_dagger_gelsight` 91 ep / 14,956 프레임 |
| empty_can_selection | `empty_can_selection_gelsight` 100 ep / 22,864 프레임 | `empty_can_selection_dagger_gelsight` 88 ep / 20,984 프레임 |
| grasp_chip | `grasp_chip_gelsight` 100 ep / 43,287 프레임 | `grasp_chip_dagger_gelsight` 59 ep / 26,336 프레임 |

gear 선별 데이터는 r1+r2 DAgger의 57개 개입 중, 기어가 정상적으로 안착하던 중에 잘못 끼어든 개입을 뺀 15개 회복 구간입니다
([dagger.md](dagger.md) "gear 데이터 선별").

**차단 방식별 비교** (OpenVTLA, 같은 데이터):

| task | 차단 없음 | 머리만 | 손목만 | 둘 다 (각 p=0.3) |
|---|---|---|---|---|
| gear (선별) | 86% (43/50) | **92% (46/50)** | 82% (41/50) | 75% (15/20) |
| insert_USB | **73%** | 68% (34/50) | 65% (13/20) | 58% |
| empty_can | 79% | 60% (12/20) | **86%** / 70% (14/20, seed 43) | 79% |
| grasp_chip | 88% | 90% (18/20) | 90% (18/20) | 85% (17/20) |

- 카메라 하나만 가리면 오르고, 둘 다 가리면 정렬 정보가 사라져 USB가 크게 떨어집니다.
- gear와 USB의 삽입 단계에서는 머리 카메라가 멀고 가려집니다. 정렬 정보는 손목 카메라와 촉각이 줍니다.
  - 근거: gear 막힘/안착 판별 정확도가 손목 0.964, 촉각 0.906.
- can은 무게 판단이 핵심이라 손목 카메라를 뺀 쪽이 나은 것으로 보입니다.

**config와 HF 모델:**

| 모델 | config | HF |
|---|---|---|
| OpenVTLA + 머리 카메라 차단 | `openvtla_<task>_dagger_vdrop_head` (gear: `openvtla_gear_assembly_dagger_sel_vdrop_head`) | `yrpark/openvtla-<task>-dagger[_sel]_vdrop_head-r1` |
| OpenVTLA + 손목 카메라 차단 | `openvtla_<task>_dagger_vdrop_wrist` | `yrpark/openvtla-empty_can_selection-dagger_vdrop_wrist-r1[_s43]` |
| vision-only 대조군 | `pi05_vision_<task>_dagger_vdrop_head` / `_vdrop_wrist` / `_vdrop_one` (gear: `pi05_vision_gear_assembly_dagger_sel_...`) | 학습 예정 |
| 카메라 무작위 하나 차단 | `openvtla_<task>_dagger_vdrop_one` (gear: `..._sel_vdrop_one`) | 학습 예정 |

## 5. 필요한 추가 학습 (중요한 순서)

1. **머리 / 손목 차단 전체 비교:** 어느 경우에 어느 카메라를 가려야 하는지 분석하려면, 모든 task에서 두 카메라를 같은 조건으로 비교해야 합니다.
   - 지금은 USB만 둘 다 있고, gear와 can은 한쪽만, chip은 둘 다 없습니다.
   - 학습할 것:
     - `openvtla_gear_assembly_dagger_sel_vdrop_wrist`
     - `openvtla_empty_can_selection_dagger_vdrop_head`
     - `openvtla_grasp_chip_dagger_vdrop_head`
     - `openvtla_grasp_chip_dagger_vdrop_wrist`
   - 각 task의 카메라별 정보량(촉각으로 대체 가능한지, `scripts/view_redundancy_probe.py`)과 모델의 카메라 의존도(`scripts/tactile_reliance.py`)를 함께 비교해, 결과를 예측하는 규칙을 찾습니다.
2. **vision-only + 카메라 차단 대조군 (주장 4번):** OpenVTLA에서 효과가 있던 카메라를 같은 설정으로 학습합니다.
   - `pi05_vision_insert_USB_dagger_vdrop_head`
   - `pi05_vision_empty_can_selection_dagger_vdrop_wrist`
   - `pi05_vision_gear_assembly_dagger_sel_vdrop_head`
3. **학습 seed 재현 (주장 3번):** can은 seed 43에서 재현되지 않았습니다.
   - `openvtla_gear_assembly_dagger_sel_vdrop_head --seed 43`
   - `openvtla_insert_USB_dagger_vdrop_head --seed 43`
4. **task 공통 방법과 grasp_chip:**
   - 카메라 하나를 무작위로 빼는 `openvtla_<task>_dagger_vdrop_one` (gear: `..._sel_vdrop_one`)
   - grasp_chip은 DAgger 비율을 25%로 낮춘 `openvtla_grasp_chip_dagger_mix25_vdrop_one`
   - 대조군: `pi05_vision_<task>_dagger_vdrop_one`

학습 명령:

```bash
XLA_PYTHON_CLIENT_MEM_FRACTION=0.45 uv run scripts/train.py <config> --exp-name=r1 \
    --grad-accum-steps 1 --num-workers 8 --no-wandb-enabled            # seed 43: --seed 43 --exp-name=r1_s43
```

HF 이름은 `yrpark/<openvtla|pi05-vision>-<task>-<config 접미사>-r1`입니다. 올라오면 3090 평가 큐가 20회 평가합니다.
DAgger보다 높으면 50회까지 자동으로 늘립니다.

## 6. 참고: baseline과 일반 DAgger 세부

- 이전 라운드 결과(20회): empty_can r1 13/20, gear r1 8/20, gear r2 3/20.
- gear 선별 전 DAgger(57%)는 r1+r2 데이터에서 회복 스크립트의 정지 프레임을 잘라낸 데이터로 학습했습니다. HF는 `still-r3`입니다.
  - 일반 DAgger 데이터의 회복 구간 39개 중 29개가 정상 동작 중의 잘못된 개입이었고, 이를 빼자 86%가 됐습니다.
- grasp_chip vision-only: seed 10030은 시뮬레이터가 느린 상태로만 떠서 따로 다시 돌렸습니다(85/100).
  - 같은 seed 기준으로 vision만 실패한 경우가 7회, OpenVTLA만 실패한 경우가 1회입니다(McNemar p ≈ 0.07).
- baseline 실패 원인(100회): gear는 16회 모두 회전 중 맞물림이 미끄러짐, grasp_chip은 8회(충돌 4, 과도하게 쥠 2, 시간 초과 2).

자세한 내용: [dagger.md](dagger.md), [vision_baseline.md](vision_baseline.md).

## 7. 성능이 좋지 않았던 실험 (요약)

모두 같은 DAgger 데이터에서 학습 방식만 바꾼 OpenVTLA 모델입니다. 괄호 안은 같은 데이터의 일반 DAgger 대비 차이입니다.

- **카메라 둘 다 차단 (`_vdrop`, 각 p=0.3):** USB 58% (−15), can 79% (0), chip 17/20 (−3), gear 15/20 (−11).
- **촉각 attention 하한 (`_tacattn`):** 접촉 구간에서 행동 토큰의 촉각 attention이 4% 미만이면 차이만큼 벌점을 줍니다.
  - 결과: gear 34/50 (−18), USB 14/20 (−3), can 11/20 (−24, 실패는 모두 다른 캔 선택), chip 평가 중.
- **event head (이진 촉각 이벤트 분류 보조 loss):** 선별 전 데이터 기준으로 USB 56% (−17), gear 72% (+15), can 76% (−3), chip 19/20.
  - 선별 데이터 gear는 14/20 (−16).
- **event head, v2 접촉 상태 라벨 (`_event_v2*`):** USB 65% (−8), can 75% (−4), chip 27/30 (+2, baseline 92% 미달).
- **접촉 상태 토큰 (`_state_v2`):** USB 56% (−17), can 65%와 62% (seed 2개), chip 25/30와 26/30.
- **gear r5 데이터 + 접촉 상태 토큰 / event head:** 20/50, 25/50.
- **margin loss (초기 실험):** 잘못된 촉각을 넣으면 손실이 더 커지도록 강제했습니다. USB 0/53으로 중단했습니다.
