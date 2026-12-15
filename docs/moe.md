# 감각별 MoE (per-sense Mixture of Experts)

![architecture](figures/moe_architecture.png)

**질문:** 접촉 조작에서 top view, gripper view, 촉각이 행동에 각각 얼마나, 어느 순간에 기여하는가.
**결과 (2026-12-15, 50회):** top-2, dense, touchmoe 모두 기준선 OpenVTLA DAgger보다 유의하게 낫지 않습니다. dense와 touchmoe는 router가 1/3씩 균등하게 수렴했습니다. 표와 분석은 [results.md](results.md)의 "감각별 MoE" 두 절, 논문 형식은 [paper_moe.md](paper_moe.md).

## 왜 이렇게 설계했나

| 우리 결과 ([results.md](results.md)) | 설계 |
|---|---|
| 촉각을 고정하면 gear 18→0, chip 19→4, can 16→13, USB 14→13 (20회): 촉각이 필요한 정도가 task마다 다름 | 행동 토큰마다 감각을 고르는 router |
| 촉각을 강제하는 방법은 DAgger를 안정적으로 넘지 못함 | 어느 감각을 쓰라고 지시하지 않고, **실제로 행동 오차를 줄인 감각**을 router의 정답으로 씀 |
| 가렸을 때 유리한 카메라가 task마다 다름 (gear top, can gripper) | 두 카메라를 다른 expert로 분리 |
| 촉각 고정 실험은 정책이 본 적 없는 입력이라 해석이 제한됨 | 학습 때 감각을 무작위로 빼서, 감각이 빠진 입력도 정책이 다룰 수 있게 함 |

## 구조 (`src/openpi/models/tactile_moe.py`)

1. 기존 OpenVTLA(pi0.5)는 그대로 두고, action expert의 출력 `h`를 query로 씁니다.
2. expert 3개가 자기 감각만 다시 읽습니다: top view, gripper view, 촉각. 감각이 섞이기 전, VLM 이전 토큰을 씁니다.
3. router가 행동 토큰마다 상위 2개를 골라 가중합하고 `h`에 더합니다. 출력층은 0에서 시작하므로 학습 시작점이 기존 모델과 같습니다.

**학습에서 추가한 것**
- **router 정답 (0.01):** expert 하나만 썼을 때 줄어드는 행동 오차를 재고, 많이 줄인 expert를 고르도록 가르칩니다.
- **expert 단독 loss (0.1):** 각 expert가 자기 감각만으로 남은 행동 오차를 줄이게 합니다.
- **감각 빼기 (30%):** 샘플의 30%는 감각의 무작위 부분집합만 입력에 남깁니다. 본체와 expert 모두에서 뺍니다.
- 안 쓰이는 expert를 막는 약한 항(0.001). 로그의 loss에는 이 항들이 포함되므로 일반 DAgger의 loss와 바로 비교하면 안 됩니다.

## 기여도 측정 (`scripts/sense_contribution.py`)

router 비중은 기여도가 아닙니다. 본체도 모든 감각을 보기 때문입니다. 그래서 입력에서 직접 빼서 잽니다.
- 감각 3개의 부분집합 8가지로 같은 프레임을 돌려 행동 오차를 잽니다.
- 기여도 = 그 감각을 더했을 때 줄어드는 오차를, 더하는 순서 전체에 대해 평균한 값 (Shapley value).
- 세 기여도의 합은 "감각이 없을 때의 오차 - 모두 있을 때의 오차"와 정확히 같습니다. 음수면 그 감각이 행동을 나쁘게 만든 것입니다.

```bash
uv run scripts/sense_contribution.py --config openvtla_gear_assembly_dagger_sel_sense --ckpt <.../4999> --episode 0 --out contrib
# contrib.png: 접촉 상태별 기여도 / contrib_ep0.png: 시간에 따른 기여도 / contrib.json: 수치와 95% 구간
OPENPI_DROP_SENSES=touch uv run scripts/serve_policy.py ...   # 시뮬레이터에서 감각을 뺀 성공률 (top, grip, touch)
```

**한계**
- 기본 프레임은 학습에 쓴 데이터입니다. 접촉 상태끼리 비교하는 용도이고 성능의 근거는 아닙니다. 학습에 안 쓴 데이터는 `--repo`로 넣습니다.
- 오차는 전문가 행동과의 차이이지 성공률이 아닙니다. 성공률 기여는 `OPENPI_DROP_SENSES` 평가로 따로 확인해야 합니다.
- 촉각을 눌림과 전단으로 나누지 않습니다. AnyTouch 2 토큰에는 둘이 섞여 있습니다. 공개 체크포인트의 힘 예측기를 캐시에 붙여 보니
  수직 힘은 쓸 만했지만(세게 쥔 chip 구분 AUROC 0.90), 전단은 무거운 캔과 빈 캔을 구분하지 못했습니다(0.50~0.59).

## 학습할 모델 (같은 데이터, 같은 시작 체크포인트, 5k step)

| config | 내용 | 답하는 질문 |
|---|---|---|
| `openvtla_<task>_dagger[_sel]` (기존) | 일반 DAgger | 기준 |
| **`..._sense`** | 본 모델 | 감각별 기여도, DAgger보다 나은가 |
| **`..._sense_nodrop`** | 감각 빼기 없음 | 기여도를 재려고 감각을 뺀 것이 성능을 떨어뜨리는가 |
| `pi05_vision_..._sense` | 카메라 2개만 | 성능 이득이 있다면 촉각 덕분인가 |
| `..._sense_nodrop_dense` (`STAGE=dense`) | router가 3개 expert를 모두 섞음(top_k=3) | top-2가 촉각 expert를 덜 학습시켰나 |
| `pi05_vision_..._touchmoe` (`STAGE=touchmoe`) | vision-only backbone, 촉각은 MoE로만, balance 0 | 촉각이 router를 거쳐야만 들어가면 router weight가 촉각 사용량과 맞는가 |

카메라를 빼고 학습한 이전 실험에서 USB 성능이 떨어진 적이 있습니다(73→58%). `_sense`에서도 같은 일이 생길 수 있어 `_nodrop`을 함께
돌립니다. 50회 평가의 95% 오차는 최대 ±14%p라, 몇 %p 차이로 우열을 말할 수 없습니다.

## B200 학습

```bash
cd tactile_base && git pull
export HF_LEROBOT_HOME=/path/to/lerobot OPENPI_DATA_HOME=/path/to/openpi_cache
UPLOAD=1 bash scripts/train_moe.sh              # _sense, _sense_nodrop, 4 task (8개)
STAGE=2 UPLOAD=1 bash scripts/train_moe.sh      # vision-only 대조군 (4개)
# 일부만: CONFIGS="openvtla_gear_assembly_dagger_sel_sense" UPLOAD=1 bash scripts/train_moe.sh
```

- 새 라이브러리나 데이터 변환은 필요 없습니다. 데이터와 시작 체크포인트는 스크립트가 HF에서 받습니다.
- 끝난 모델은 건너뛰고, 중단되면 이어서 합니다. `DRY=1`이면 목록만, `SEED=43`이면 seed를 바꿔 돌립니다.
- HF 이름: `yrpark/openvtla-<task>-dagger[_sel]_sense-r1`.

## 관련 연구

| 논문 | 같은 점 | 다른 점 |
|---|---|---|
| [ForceVLA](https://arxiv.org/abs/2505.22159) (NeurIPS 2025) | VLM 뒤에서 MoE로 힘을 융합해 행동에 더함 | expert마다 읽는 감각을 하나로 제한 |
| [Multi-Modal Policy Consensus](https://arxiv.org/abs/2509.23468) (arXiv 2025) | 감각별 expert와 router | 정책 여러 개가 아니라 VLA 하나에 residual로 추가 |
| [MoDE-VLA](https://arxiv.org/abs/2603.08122) (arXiv 2026) | 힘과 촉각을 residual로 추가 | 시각도 expert로 두고 함께 고름 |

감각별 expert와 router, Shapley value는 각각 이미 있는 방법입니다. 새로 한 것은 행동 오차 감소량으로 router를 가르치고, 같은 정책에서
감각별 기여도를 잴 수 있게 학습한 조합입니다. 관련 연구를 모두 조사한 것은 아니라 최초라고 말할 수는 없습니다.

이전 버전(`_moe`, `_moe_nomi`, `_moe_untyped`, `_moe_dense`: 결합 expert 포함, 접촉 단계 loss)의 config도 남아 있지만 학습 목록에는 없습니다.
