# SOTA 비교: N0-VTLA

## 무엇인가

- 논문: *N0-VTLA: Scaling Vision-Tactile-Language-Action Model with Latent Tactile Tokens* (arXiv 2607.23782, 2026)
- 코드: https://github.com/neoteai/N0-VTLA — `third_party/N0-VTLA`에 submodule로 고정(commit `5146e06`)
- 가중치: https://huggingface.co/NeoteAI/n0-vtla-base (대규모 visuo-tactile 사전학습 base)
- 구조:
  - pi0.5와 같은 구조입니다(PaliGemma 2B + Gemma 300M action expert, flow matching, 50-step chunk).
  - 촉각은 frozen DINOv2로 `tac_t - tac_0`(현재 프레임 - 에피소드 첫 프레임)을 인코딩합니다.
  - 이를 cross-attention predictor로 5개 latent tactile token으로 압축해 action expert에 넣습니다.
- 공개 코드와 가중치가 모두 있는 촉각 VLA 중 가장 최신입니다.
  - UniVTAC 시뮬레이터(단일 팔, GelSight 2개, 관절 행동)용 설정 `sim_single_arm_tactile`이 있어, OpenViTac과 구조가 같습니다.
  - 그래서 N0-VTLA 코드는 수정하지 않고, 아래 어댑터만으로 붙였습니다.

다른 후보는 다음 이유로 제외했습니다.

| 후보 | 제외 이유 |
|---|---|
| VTLA (Zhang et al. 2025) | 공식 코드 없음 |
| OmniVTLA | 공식 코드 없음 |
| Tactile-VLA | 공식 코드 없음 |
| TACO tactile VLA | 6축 힘/토크 입력이라 GelSight 이미지와 맞지 않음 |
| TacRL-VTLA | 비공식 구현 |

## 어댑터 (`sota/n0vtla/`)

| 파일 | 역할 | 실행 환경 |
|---|---|---|
| `convert_openvitac.py` | OpenViTac LeRobot 데이터(demo [+ DAgger])를 N0-VTLA `sim_single_arm_tactile` 형식의 LeRobot v2.1 데이터 하나로 변환 | tactile_base (`uv run`) |
| `train_openvitac.sh` | 변환 → norm stats → 학습 → (선택) HF 업로드 | tactile_base 루트에서 bash |
| `serve_openvitac.py` | OpenViTac 평가 클라이언트의 관측을 N0-VTLA 입력으로 바꿔 서빙 (port 8000, openpi websocket 프로토콜) | N0-VTLA 환경 |

**데이터 변환:**
- 열 이름을 바꿉니다: `image→observation.images.top`, `wrist_image→…wrist_l`, `left/right_tactile_image→…tactile_a/b`, `state→observation.state`, `actions→action`.
- 촉각 기준 프레임: N0-VTLA는 에피소드 첫 프레임을 촉각 기준(`tac_0`)으로 씁니다.
  - DAgger 회복 구간은 접촉 중에 시작하므로, 첫 프레임 앞에 "접촉 없는" 촉각 프레임(첫 demo의 0번 프레임)을 붙입니다.
  - 평가 때는 클라이언트가 보내는 tactile background(그 rollout의 첫 촉각 프레임)를 기준으로 씁니다.
- demo와 DAgger 비율: DAgger 에피소드를 `round(demo 프레임 / DAgger 프레임)`번 반복해 대략 1:1로 맞춥니다. tactile_base DAgger 설정과 같습니다.
- gear는 선별 DAgger 데이터(`gear_assembly_dagger_sel_gelsight`)를 씁니다.

**학습 프로토콜 (OpenVTLA와 같음):**

| stage | 시작점 | 데이터 | step | lr | HF 이름 |
|---|---|---|---|---|---|
| `demo` | n0-vtla-base | demo 100개 | 20k | N0-VTLA sim 기본값(warmup 1k, 5e-5) | `yrpark/n0vtla-<task>` |
| `dagger` | demo stage 마지막 ckpt | demo + DAgger 1:1 | 5k | warmup 200, 2.5e-5 → 2.5e-6 cosine | `yrpark/n0vtla-<task>-dagger-r1` |

- batch 64, EMA 0.999, eager attention, 촉각 모듈 lr ×0.1은 N0-VTLA 기본값입니다.
- 행동은 관절 delta(그리퍼는 절대값)이고, 출력에서 절대값으로 되돌립니다.
- norm stats는 demo 데이터로 한 번 계산하고, dagger stage에서도 그대로 씁니다. OpenVTLA DAgger가 base norm stats를 쓰는 것과 같습니다.

## B200 설치 (한 번만)

```bash
cd tactile_base && git pull && git submodule update --init third_party/N0-VTLA
cd third_party/N0-VTLA

# 1) 환경: Python 3.11, CUDA 12 (requirements.txt는 torch 2.7.1 / transformers 4.53.2 / jax 0.5.3 / lerobot@0cf8648 고정)
conda create -n vtla python=3.11 -y && conda activate vtla
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip install -e . --no-deps
#    B200(sm_100)에서 torch 2.7.1 cu12 wheel이 GPU를 못 잡으면, B200을 지원하는 torch/torchvision으로만 바꿔 설치:
#    python -m pip install --upgrade torch torchvision --index-url https://download.pytorch.org/whl/cu128

# 2) N0-VTLA 필수 패치: transformers 일부 파일 교체 (PaliGemma/Gemma adaRMS 등)
cp -r n0vtla/models_pytorch/transformers_replace/* "$CONDA_PREFIX/lib/python3.11/site-packages/transformers/"

# 3) DINOv2 캐시 (train.sh는 오프라인으로 실행)
export N0VTLA_DATA_HOME="$PWD/models" HF_HOME="$PWD/models/huggingface"
HF_HUB_OFFLINE=0 TRANSFORMERS_OFFLINE=0 python -c "from transformers import AutoModel; AutoModel.from_pretrained('facebook/dinov2-base')"

# 4) 사전학습 base
hf download NeoteAI/n0-vtla-base --local-dir checkpoints/n0-vtla-base

# 5) 확인 (tactile 경로가 base와 일치하는지 N0-VTLA 자체 회귀 테스트)
python scripts/gate_c_check.py
```

- tactile_base의 `uv` 환경은 그대로 둡니다. 데이터 변환만 이 환경에서 돌고, 학습과 서빙은 `vtla` conda 환경에서 돕니다.
- OpenViTac 데이터셋(`$HF_LEROBOT_HOME/openvitac/<task>_gelsight`, `<task>_dagger_gelsight`, gear는 `gear_assembly_dagger_sel_gelsight`)은 tactile_base 학습에 쓰던 것과 같습니다.
  - 없으면 HF `yrpark/openvitac-openvtla-data`의 `lerobot/openvitac/...`에서 받습니다.

## B200 학습

```bash
cd tactile_base
export HF_LEROBOT_HOME=<OpenViTac LeRobot 루트> DATA_ROOT=/data/n0vtla_openvitac N0VTLA_ENV=vtla
export BASE_CKPT=$PWD/third_party/N0-VTLA/checkpoints/n0-vtla-base UPLOAD=1
for T in grasp_chip gear_assembly empty_can_selection insert_USB; do
  TASK=$T STAGE=demo   bash sota/n0vtla/train_openvitac.sh
  TASK=$T STAGE=dagger bash sota/n0vtla/train_openvitac.sh
done
```

- 업로드하면 `<step>/model.safetensors`와 `<step>/assets/openvitac_<task>/norm_stats.json`만 올라갑니다(optimizer 제외).
- 3090 평가 큐가 `yrpark/n0vtla-*`를 자동으로 평가합니다.
- 변환 데이터 크기(PNG in parquet): chip demo+DAgger가 약 20 GB입니다. 다른 task는 이보다 작습니다.
- 학습 전 `CHECK_ONLY=1` 점검(GPU, ckpt, 데이터, norm stats, DINOv2 캐시)은 스크립트가 자동으로 먼저 실행합니다.

## 3090 평가 (서빙)

평가 큐가 아래 명령으로 서버를 띄웁니다. 수동 실행도 같습니다.

```bash
cd tactile_base/third_party/N0-VTLA && conda activate vtla
PYTHONPATH=$PWD python ../../sota/n0vtla/serve_openvitac.py --dir <ckpt>/<step> --port 8000
```

- 클라이언트는 OpenVTLA와 같은 deploy yml(`deploy_openvtla_<task>.yml`: 촉각 history 4장 + background, abs joint, temporal ensemble)을 씁니다.
- N0-VTLA는 50-step chunk를 내고, 클라이언트는 앞 20 step을 ensemble합니다.
- 3090에도 위 설치 1–3단계의 `vtla` 환경이 필요합니다.

## 비교 계획

- 결과는 `docs/results.md`의 같은 데이터 표에 행을 추가해 비교합니다.
  - demo만: OpenVTLA / vision-only / N0-VTLA
  - demo + DAgger: 같은 세 모델
- 평가 때 촉각을 고정하는 ablation도 같은 방식으로 돌립니다(접촉 없는 프레임으로 고정 → 서버에서 `tac_t = tac_0`). 이를 통해 N0-VTLA가 촉각을 실제로 쓰는지 OpenVTLA와 비교합니다.
