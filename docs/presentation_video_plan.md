# 발표 슬라이드별 영상과 멘트

영상은 HF dataset `yrpark/openvitac-presentation-videos`에 있다. 폴더가 없는 이름은 저장소 최상위 파일이다.
- **영상 화면 구성:** 왼쪽부터 top 카메라, gripper 카메라, 오른쪽 위·아래 GelSight 2개다.
- **`sense_weights/` 영상의 아래 패널**
  - 왼쪽: 그 순간 router가 expert에 준 weight (top / gripper / touch, 합 1)
  - 오른쪽: 그 감각을 뺐을 때 행동이 바뀌는 크기
  - 맨 아래 띠: 에피소드 전체의 weight. 검은 선이 현재 시점이다.
- 마지막 프레임은 2초간 멈춰 있다.

슬라이드 번호는 artifact 순서다.

| # | 슬라이드 | 영상 |
|---|---|---|
| 1 | 표지 | 없음 |
| 2 | 기존 결과 (build-up) | `10_dagger_collection_usb_seed20001`, `01_usb_demo_vs_dagger_seed10000`, `03_gear_touch_ablation_seed10000` |
| 3 | 기존 방식의 한계 | `06_gear_cameras_off_in_contact_seed10000` |
| 4–8 | 구조, 설계 이유, 비교, 설정, 결과표 | 없음 |
| 9 | 실패 유형 | `sense_moe/insert_USB_1_…_seed10005`, `sense_moe/insert_USB_2_…_seed10011`, `sense_moe/gear_assembly_1_…_seed10008`, `sense_moe/gear_assembly_3_…_vision-only_seed10005` |
| 10 | router weight | `sense_weights/gear_assembly_success_seed10050`, `sense_weights/gear_assembly_fail_seed10052` |
| 11 | 테스트 중 감각 영향 | `sense_weights/insert_USB_fail_seed10051` (+ `insert_USB_success_seed10050`), `sense_weights/gear_assembly_fail_seed10052` |
| 12–14 | 진단, v2 계획, 영상 목록 | 없음 |

---

## 2. 기존 결과 (build-up)

**① `10_dagger_collection_usb_seed20001.mp4`: DAgger 데이터를 어떻게 모았나**
- 멘트: "demo만으로 학습한 정책을 돌리다가, 플러그가 슬롯 입구에 걸리는 순간 스크립트 전문가가 개입합니다. 초록은 정책, 주황은 전문가 구간입니다. 이 회복 구간을 데이터로 모았습니다."

**② `01_usb_demo_vs_dagger_seed10000.mp4`: DAgger의 효과 (같은 seed, 위 demo / 아래 DAgger)**
- 멘트: "같은 장면입니다. demo만 본 모델은 입구에 걸려 멈추고, DAgger 데이터를 넣은 모델은 꽂습니다. USB가 24%에서 73%로 올랐습니다."

**③ `03_gear_touch_ablation_seed10000.mp4`: 정책은 촉각에 의존한다**
- 멘트: "같은 모델에 촉각 입력만 '접촉 없음' 프레임으로 고정했습니다. 기어를 축 위로 옮기는 것까지는 똑같은데, 끼우고 돌리는 단계로 넘어가지 못합니다. 20번 중 18번 성공하던 것이 0번이 됩니다. 정책이 '축에 닿았다'를 촉각으로 판단한다는 뜻입니다."

## 3. 기존 방식의 한계

**`06_gear_cameras_off_in_contact_seed10000.mp4`: 촉각만으로는 안 된다**
- 멘트: "그렇다고 촉각만 있으면 되는 것은 아닙니다. 접촉하는 동안 두 카메라를 끄면 촉각이 있어도 gear 50번 중 0번입니다. 촉각은 카메라를 대신하지 못하고, 함께 쓰일 때 결정적입니다. 그래서 '언제 어떤 감각을 얼마나 쓰나'를 모델이 고르게 하는 구조가 필요했습니다."

## 9. 실패 유형

USB는 두 실패 영상을 이어서 보여 주면 대비가 잘 된다.

**`sense_moe/insert_USB_1_xy_misaligned_at_slot_sense_nodrop_seed10005.mp4`**
- 멘트: "USB는 잡기에서는 한 번도 실패하지 않습니다. 실패는 전부 플러그가 슬롯 위에 얹힌 채 끝납니다. 이 경우는 슬롯과 2 mm 넘게 어긋났습니다. 상단에 시뮬레이터가 잰 최종 오차가 나옵니다."

**`sense_moe/insert_USB_2_aligned_but_not_pushed_in_sense_nodrop_seed10011.mp4`**
- 멘트: "이건 1.1 mm 이내로 맞췄는데도 입구에 걸려 못 들어간 경우입니다. 위치는 맞췄지만 밀어 넣는 동작이 안 됩니다."

**`sense_moe/gear_assembly_1_gear_not_on_shaft_sense_nodrop_seed10008.mp4`**
- 멘트: "gear의 실패는 대부분 기어가 축에 안 들어가는 경우입니다. 이 MoE 모델의 실패 7건 중 4건이 이 유형입니다."

**`sense_moe/gear_assembly_3_gear_not_on_shaft_vision-only_seed10005.mp4`**
- 멘트: "촉각이 없는 vision-only 모델은 실패 16건 중 15건이 이 유형입니다. 영상에서는 축 옆 8 mm에서 멈춥니다. 촉각의 효과가 '축에 끼우기' 단계에 몰려 있다는 근거입니다."

## 10. router weight

두 영상을 나란히 또는 연달아 틀고, 아래 패널 왼쪽의 **초록(touch) 막대**를 가리킨다.

**`sense_weights/gear_assembly_success_seed10050.mp4`** (12초)
- 9초 전후로 기어를 축에 맞추는 구간이 시작된다. 이 구간에서 touch weight가 평균 0.04 → 0.105로 오르고, 10초쯤 최대 0.18이 된다.
- 멘트: "router는 대부분 두 카메라를 고르지만, 성공한 에피소드에서는 기어를 축에 맞추는 순간 촉각 expert의 weight가 올라갑니다."

**`sense_weights/gear_assembly_fail_seed10052.mp4`** (20초)
- 같은 구간(9초 이후)에서 touch weight는 0.06 → 0.08로 거의 그대로다.
- 멘트: "실패한 에피소드는 같은 구간에서 촉각을 덜 고릅니다. 실패 에피소드가 2개뿐이라 근거는 약하지만, 우리 가설과 같은 방향의 신호이고, v2에서 이걸 키우려고 합니다."

## 11. 테스트 중 감각 영향

이 슬라이드에서는 아래 패널 **오른쪽 막대(감각을 뺐을 때 행동 변화)**를 가리킨다.

**`sense_weights/insert_USB_fail_seed10051.mp4`** (15초): USB는 둔하다
- 0–6초(옮겨서 맞추기): gripper 막대가 크다(평균 0.14).
- 6초 이후(삽입 구간): 모든 막대가 작아진다(gripper 0.04, touch 0.009). 플러그가 슬롯 위에 얹힌 채 15초 끝까지 그대로다.
- 멘트: "플러그가 슬롯 위에 걸려 있는데, 어느 감각을 빼도 행동이 거의 안 바뀝니다. 정책이 감각 정보에 반응해서 다시 들어 올려 맞추는 동작을 하지 않습니다."
- 비교로 `insert_USB_success_seed10050.mp4`(10초)를 틀면, 7초에 삽입 구간에 들어가 바로 끝난다.

**`sense_weights/gear_assembly_fail_seed10052.mp4`** (20초): gear는 과민하다
- 9초 이후(축 맞추기): gripper 막대가 평균 0.10 → 0.46으로 커지고 12초쯤 가장 크다. touch도 0.012 → 0.051로 4배다.
- 멘트: "반대로 gear 실패는 감각 하나만 바뀌어도 행동이 크게 흔들립니다. 기어를 밀고 비트는 동작을 반복하다 시간이 끝납니다. USB는 둔해서, gear는 과민해서 실패합니다."

## 쓰지 않는 영상 (참고)
- **can (`sense_weights/empty_can_selection_*`)**: 발표 기준으로 can은 "실험 전"이므로 쓰지 않는다.
- **chip (`sense_weights/grasp_chip_success_seed10000`)**: 53초로 길고 실패 영상이 없다. 질문이 나오면 보여 준다. 끝부분(50초)에서 touch weight가 0.17까지 오른다.
- **`sense_moe/`의 `_sense` 영상 2개**(`gear_assembly_2_…_sense_seed10008`, `insert_USB_3_…_sense_seed10006`): 부록 모델이라 쓰지 않는다.
