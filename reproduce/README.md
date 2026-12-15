# 환경 복구 (다른 서버에서 같은 환경으로 실험하기)

원래 환경: Ubuntu 22.04, `nvidia/cuda:12.4.1-cudnn-devel-ubuntu22.04`, RTX 3090 (driver 580), Isaac Sim 4.5.0, Isaac Lab 2.1.1, Python 3.10(conda `OpenViTac`) + 3.11(uv, 이 저장소).

## 어디에 무엇이 있나

| 대상 | 위치 |
|---|---|
| 이 저장소(openpi fork: OpenVTLA, MoE, 분석 스크립트) | GitHub `YuriPark0123/tactile_base` |
| 평가 서버 스크립트(`sense_eval.py`, `eval_queue.py`, watchdog 등) | 이 저장소 `eval_server/` (원래 위치 `/workspace/openpi_data/logs/`) |
| OpenViTac 시뮬레이터 코드(수정본, TacEx·빌드된 libuipc 포함) | HF private `yrpark/openvitac-workspace-backup`의 `code/openvitac_code.tar.gz`. GitHub `YuriPark0123/openvitac-workspace-backup` 브랜치 `tactile-vla` (데이터·빌드 산출물 제외) |
| IsaacLab·cuRobo(빌드 산출물 포함, `.git` 제외) | 같은 HF 저장소 `code/openvitac_third_party_built.tar.gz`. 커밋은 `third_party_pins.txt` |
| conda env `OpenViTac` 전체 (conda-pack) | 같은 HF 저장소 `conda_OpenViTac.tar.gz` |
| conda env `vtla` (N0-VTLA 비교 모델 서버) | 같은 HF 저장소 `conda_vtla.tar.gz`, 명세 `conda_vtla.yml`, `pip_freeze_vtla.txt` |
| 이 저장소에 커밋 안 된 작업 파일 | 같은 HF 저장소 `code/uncommitted/` |
| Claude 메모리(작업 규칙 메모) | 같은 HF 저장소 `code/claude_memory.tar.gz` |
| 학습 데이터(LeRobot), DAgger raw | HF `yrpark/openvitac-openvtla-data` |
| 모델 체크포인트 | HF `yrpark/openvtla-*`, `yrpark/pi05-vision-*`, `yrpark/n0vtla-*` |
| 평가 결과·영상, trace, 분석, 로그, 기타 데이터 | HF `yrpark/openvitac-workspace-backup`(`/workspace` 구조 그대로: `OpenViTac/eval_result/`, `openpi_data/...`) |
| 발표 영상 | HF `yrpark/openvitac-presentation-videos` |
| 환경 명세 | 이 폴더: `conda_OpenViTac.yml`, `pip_freeze_OpenViTac.txt`, `apt_commands.txt`, `dpkg_list.txt`, `tool_versions.txt` |

## 방법 1: Docker 이미지 빌드 (권장)

```bash
git clone --recurse-submodules https://github.com/YuriPark0123/tactile_base.git && cd tactile_base
export HF_TOKEN=...   # yrpark 계정 토큰 (private 백업 저장소 읽기)
DOCKER_BUILDKIT=1 docker build -f reproduce/Dockerfile --secret id=hf_token,env=HF_TOKEN -t tactile-vla:latest .
docker run --gpus all -it --shm-size 32g tactile-vla:latest
```

`RESTORE=backup`(기본)은 백업한 conda env와 코드를 그대로 풀어서 원래 환경과 같습니다. `--build-arg RESTORE=scratch --build-arg OPENVITAC_REPO=<git url>`는 `OpenViTac/scripts/install.sh`로 처음부터 설치합니다(libuipc 컴파일로 오래 걸림).

## 방법 2: 지금 컨테이너를 그대로 이미지로 저장 (호스트에서)

컨테이너 안에는 docker가 없어서 호스트에서 해야 합니다. 쓰기 레이어 전체가 들어가 가장 확실하지만 크기가 큽니다(수십 GB). 호스트에 마운트된 `/root/miniconda3/envs`, `/root/.cache/*`는 포함되지 않으니 방법 1의 백업과 함께 쓰세요.

```bash
docker ps                                   # 컨테이너 이름 확인
docker commit <container> tactile-vla:snapshot-2026-12-15
docker save tactile-vla:snapshot-2026-12-15 | pigz > tactile-vla-snapshot.tar.gz
```

## 복구 후 데이터

```bash
hf download yrpark/openvitac-openvtla-data --repo-type dataset --include "lerobot/openvitac/<dataset>/**" --local-dir /workspace/openpi_data
hf download yrpark/openvitac-workspace-backup --repo-type dataset --include "OpenViTac/eval_result/**" --local-dir /workspace
```

경로는 원래와 같게(`/workspace/OpenViTac`, `/workspace/tactile_base`, `/workspace/openpi_data`, `/root/miniconda3`) 두어야 합니다. editable 설치와 평가 스크립트가 절대 경로를 씁니다.
