# 증거별 MoE (Evidence-typed Mixture of Experts)

![architecture](figures/moe_architecture.png)

**질문:** 접촉 조작에서 시각과 촉각을 언제, 무엇을 위해 쓰는가. 이 모델은 그 역할 분담을 router가 학습하게 하고, 학습한 분담을
직접 읽을 수 있게 만든 것입니다. 아직 학습 전이라 성능 결과는 없습니다.

## 설계 근거 (우리 결과에서)

| 관찰 ([results.md](results.md)) | 설계 |
|---|---|
| 촉각을 고정하면 gear 18→0, chip 19→4인데 can 16→13, USB 14→13 (20회): 촉각이 필요한 결정이 task마다 다름 | 감각별 expert를 두고 행동 토큰마다 router가 선택 |
| 촉각을 강제하는 loss(margin, attention 하한 등)는 DAgger보다 낮음 | 어느 감각을 쓰라고 지시하지 않는 router loss |
| 유용한 카메라가 task마다 다름 (gear 머리 차단, can 손목 차단이 유리) | 머리와 손목 카메라를 다른 expert로 분리 |
| 접촉 중 카메라를 모두 끄면 거의 실패 | 감각을 끄지 않고 residual로 더함. 결합 expert도 둠 |
| 카메라 차단의 이득이 vision-only에도 나타남 | 같은 구조의 vision-only 대조군을 처음부터 포함 |

## 구조 (`src/openpi/models/tactile_moe.py`)

1. action expert의 출력 `h`(행동 토큰 50개)가 query입니다.
2. expert 4개가 각자 허용된 증거만 cross-attention으로 읽습니다: 머리 카메라 / 손목 카메라 / 촉각 / 전부.
   - 증거는 **VLM에 들어가기 전** 토큰입니다(SigLIP 이미지 토큰, AnyTouch 2 토큰 18개). VLM 출력은 이미지 위치에도 촉각이 섞여
     있어서 "시각만 보는 expert"를 정의할 수 없습니다.
   - 단, query `h`는 기존 pi0.5처럼 모든 입력을 본 값입니다. expert가 나뉘는 것은 "추가로 읽는 증거"입니다.
3. router가 `h`와 손가락별 평균 촉각을 보고 행동 토큰마다 상위 2개 expert를 고릅니다.
4. 가중합을 `h`에 더한 뒤 기존 action head로 속도를 냅니다. expert 출력층은 0에서 시작하므로 학습 시작점이 기존 모델과 같습니다.

**학습 loss:** `flow loss + 0.01 * H(접촉 단계 | expert) + 0.001 * (log E - H(expert))`
- 둘째 항: expert를 알면 접촉 단계(비접촉/접촉)를 알 수 있게 합니다. 단계마다 router가 달라지게 할 뿐, 어느 단계에 어느 감각을
  쓸지는 정하지 않습니다. 접촉 라벨은 기존 접촉 판별기에서 오고, 학습 때만 씁니다.
- 셋째 항: 안 쓰이는 expert가 생기지 않게 하는 약한 항입니다. 균등 사용을 강요하지 않도록 작게 뒀습니다.
- 두 항의 gradient는 router에만 갑니다. 로그에 찍히는 loss에는 이 항들이 포함되므로 일반 DAgger의 loss와 바로 비교하면 안 됩니다.

## 참고한 논문과의 차이

| 논문 | 가져온 것 | 다른 점 |
|---|---|---|
| [ForceVLA](https://arxiv.org/abs/2505.22159) (NeurIPS 2025) | VLM 뒤에서 융합하고 행동 토큰에 더하는 위치, expert 4개 | expert별로 읽는 증거를 나눔, 증거를 VLM 이전 토큰에서 가져옴, top-1 대신 top-2, 0 초기화 |
| [MoDE-VLA](https://arxiv.org/abs/2603.08122) (arXiv 2026) | 힘/촉각을 residual로 주입 | 위와 같음 |
| [Multi-Modal Policy Consensus](https://arxiv.org/abs/2509.23468) (arXiv 2025) | 감각별 expert와 router | 정책 여러 개를 합치지 않고 VLA 하나에 residual로 붙임 |
| Mod-Squad (CVPR 2023) | 상호정보량으로 expert를 특화 | task 대신 접촉 단계와의 상호정보량 |

논문의 공식 코드를 재현한 것이 아니라 새로 구현한 것입니다.

## 실험 (같은 데이터, 같은 시작 체크포인트, 5k step)

| config 접미사 | 내용 | 답하는 질문 |
|---|---|---|
| `openvtla_<task>_dagger[_sel]` (기존) | 일반 DAgger | 기준 |
| **`..._moe`** | 제안 방법 | DAgger를 넘는가 |
| **`pi05_vision_..._moe`** | expert와 router 모두 촉각 없음 | 이득이 촉각 덕분인가 |
| `..._moe_dense` | 같은 expert, router 없이 똑같은 비중 | 선택이 중요한가, 파라미터가 늘어서인가 |
| `..._moe_untyped` | 모든 expert가 전부 읽음 (ForceVLA 방식) | 증거를 나누는 것이 중요한가 |
| `..._moe_nomi` | 접촉 단계 loss 없음 | router loss가 필요한가 |

**판정 기준 (학습 전에 정함):**
- 방법이 효과가 있다: 같은 seed 평가에서 `_moe`가 일반 DAgger보다 높고, 학습 seed 42와 43에서 모두 그렇다.
- 그 효과가 촉각 덕분이다: OpenVTLA의 상승폭이 vision-only의 상승폭보다 크고, 촉각 expert를 끄면 성공률이 떨어진다.
- 50회 평가의 95% 오차는 최대 ±14%p입니다. 몇 %p 차이는 50회로 구분되지 않으므로 100회 이상과 seed 2개가 필요합니다.
- chip, gear는 DAgger가 이미 86~88%라 오를 여지가 작습니다. USB(73%)와 can(79%)이 주된 비교 대상입니다.

## B200 학습

```bash
cd tactile_base && git pull
export HF_LEROBOT_HOME=/path/to/lerobot OPENPI_DATA_HOME=/path/to/openpi_cache
UPLOAD=1 bash scripts/train_moe.sh              # 1단계: 제안 방법 + vision-only, 4 task (8개)
SEED=43 UPLOAD=1 bash scripts/train_moe.sh      # 1단계가 DAgger를 넘으면 seed 재현
STAGE=2 UPLOAD=1 bash scripts/train_moe.sh      # 구성 요소 비교 (12개)
# 일부만: CONFIGS="openvtla_insert_USB_dagger_moe pi05_vision_insert_USB_dagger_moe" UPLOAD=1 bash scripts/train_moe.sh
```

- 새로 설치할 라이브러리는 없습니다. 데이터와 시작 체크포인트는 스크립트가 HF에서 받습니다.
- 끝난 모델은 건너뛰고, 중단된 모델은 이어서 학습하고, 하나가 실패해도 다음으로 넘어갑니다. `DRY=1`이면 목록만 출력합니다.
- `UPLOAD=1`은 HF 로그인이 필요합니다. 이름: `yrpark/openvtla-<task>-dagger[_sel]_moe-r1` (seed 43은 `-r1_s43`).

## 분석

```bash
# 접촉 상태별로 어느 expert를 쓰는가 + expert를 하나씩 껐을 때 행동 변화
uv run scripts/moe_routing.py --config openvtla_insert_USB_dagger_moe --ckpt <.../4999> --out r.json
# 시뮬레이터 평가에서 expert 끄기 (0 머리, 1 손목, 2 촉각, 3 결합)
OPENPI_MOE_KNOCKOUT=2 uv run scripts/serve_policy.py --port 8000 policy:checkpoint --policy.config <config> --policy.dir <.../4999>
```

router 비중만으로 "촉각을 썼다"고 말할 수 없습니다. expert를 껐을 때의 성공률 변화와 함께 봐야 합니다.

테스트: `JAX_PLATFORMS=cpu uv run pytest src/openpi/models/tactile_moe_test.py`. 그림: `docs/figures/draw_moe.py`.
