# 접촉 조작에서 시각과 촉각을 어떻게 나눠 쓰는가: 행동 기여도로 학습하는 감각별 Mixture-of-Experts

*중간 보고 — 2026-12-13. 감각별 MoE를 계속 발전시킨다는 전제에서, 1차 결과와 그 진단, 2차(v2) 실험 계획을 정리한다. 수치는 평가 진행 중인 값이며 각 표에 에피소드 수를 적었다.*

## 초록

Vision-language-action(VLA) 정책에 촉각을 넣으면 접촉이 중요한 과제의 성공률이 오른다. 하지만 정책이 *어느 감각을 언제 얼마나* 쓰는지는 알기 어렵다.
OpenViTac 시뮬레이터의 네 과제(USB 삽입, 기어 조립, 칩 집기, 빈 캔 고르기)에서 pi0.5 + AnyTouch2 촉각 토큰(OpenVTLA)을 기준선으로 실험했다. 먼저 다음 사실을 확인했다.
(1) DAgger 데이터로 학습하면 네 과제 모두 촉각 모델이 vision-only보다 높다.
(2) 그런데 촉각을 더 쓰도록 강제하는 학습 목표는 모두 성능을 떨어뜨렸다.
(3) 카메라를 가리는 학습으로 얻은 향상은 vision-only에도 똑같이 나타나는 일반적인 정규화였다.
(4) 기존 융합 구조(촉각 토큰을 VLM prefix에 이어 붙임)에서는 감각별 기여를 잴 수 없었다.

이 문제를 풀기 위해 **감각별 MoE**를 설계했다. 구조는 다음과 같다.
- 기준선의 action expert 출력을 query로 쓴다.
- top view, gripper view, 촉각마다 따로 둔 expert가 각자 자기 감각의 원본 토큰만 cross-attention으로 다시 읽는다.
- router가 행동 토큰마다 두 expert를 골라 그 출력을 action head 앞에 더한다.

router는 load balancing이 아니라 **각 expert가 혼자서 행동 오차를 얼마나 줄였는가**를 정답으로 학습한다. 테스트 중 매 호출의 router weight와 감각별 영향을 기록해, 정책이 어느 감각을 언제 쓰는지 분석했다.

1차 결과는 다음과 같다.
- 3k step 추가 학습 결과, MoE는 아직 기존 DAgger 모델을 넘지 못했다(USB 67%, gear 84%, chip 100% (8/8) vs 73%, 86%, 88%).
- 분석에서는 세 가지를 확인했다.
  - (i) 모든 과제·단계에서 gripper view가 행동을 결정한다.
  - (ii) 촉각의 효과는 기어를 축에 끼우는 단계와 USB 가장자리 정렬에 몰려 있다.
  - (iii) router는 촉각 expert를 거의 고르지 않는다(weight 0.01–0.12). 단, gear 축 맞추기 구간에서는 성공 에피소드의 촉각 weight가 더 높다.
- 테스트 중 추적에서 두 과제의 실패 양상이 정반대였다. USB는 접촉 후 어떤 감각을 빼도 행동이 거의 바뀌지 않은 채 멈추고, gear는 접촉 후 감각에 과민하게 흔들린다. USB의 실패 상태에서는 감각 가중치를 바꾸는 것만으로는 행동이 달라지지 않으므로, 융합 개선만으로는 고치기 어렵다. 다만 융합 표현에 실패를 구분할 정보가 들어 있는지는 아직 검증하지 않았다(8절).

---

## 1. 서론

접촉이 많은 조작에서는 카메라가 가려지거나 해상도가 모자라는 순간이 있다. 이때 촉각이 필요하다고 흔히 말한다. 하지만 실제 정책이 촉각을 어디에 쓰는지는 과제와 단계마다 다르다.
- 칩을 쥘 때는 힘 조절에 쓴다.
- 기어를 끼울 때는 "닿았다/들어갔다"는 판단에 쓴다.
- USB 정렬에서는 카메라가 대부분의 정보를 준다.

기존 VLA의 촉각 융합은 촉각 토큰을 이미지·언어 토큰과 한 시퀀스에 이어 붙인다. 이 구조에서는 감각별 기여를 분리할 수 없다. 그래서 "촉각을 더 쓰게 하면 좋아진다"는 가설도 직접 검증하기 어렵다.

이 연구의 질문은 **"접촉 조작에서 시각과 촉각을 어떻게 적절히 나눠 쓰는가"**다. 2절에서는 기존 모델의 한계를 실험으로 정리한다(build-up). 3절에서는 이를 해결하려고 설계한 감각별 MoE를 설명한다.

**기여**
1. 같은 데이터로 학습한 모델들만 비교해, 촉각을 강제하는 접근과 카메라 차단 접근의 한계를 정리했다(2절).
2. action expert 출력을 query로 써서 감각별 expert가 원본 증거를 다시 읽는 MoE를 설계했다. router는 실제로 행동 오차를 줄인 정도로 학습한다(3절).
3. 성공률 외에 세 층의 분석 도구를 만들었다(5절).
   - 최종 상태 기반 실패 유형 분류
   - 테스트 중 매 호출의 router weight
   - 테스트 중 같은 노이즈로 감각을 하나씩 뺀 행동 변화 추적
4. USB 실패 상태에서는 감각을 바꿔도 행동이 변하지 않아 융합 가중치로는 고칠 수 없다는 근거를 얻었다. gear 실패는 반대로 감각에 과민하다(6절).

## 2. 배경과 기존 실험 (build-up)

### 2.1 설정
- **시뮬레이터:** OpenViTac. Franka 팔 하나, 손가락 끝에 GelSight 센서 2개.
- **관측:** top(head) 카메라, gripper(wrist) 카메라, 촉각 이미지 2장, 관절 상태 8차원.
- **기준선(OpenVTLA):** pi0.5(PaliGemma 2B + action expert 300M, flow matching, 50-step action chunk)에 AnyTouch2 촉각 토큰(손가락당 9개, 총 18개)을 prefix로 넣은 모델. vision-only는 촉각 토큰만 뺀 같은 모델이다.
- **데이터:** 과제마다 demo 100개와 DAgger 회복 데이터(15–91 에피소드), 1:1로 샘플링.
- **평가:** seed 10000부터 같은 초기 장면 순서로 평가한다.

### 2.2 기존 실험 결과

**(a) DAgger 후에는 촉각 모델이 vision-only보다 높다.**

| 데이터 | 모델 | USB | can | gear | chip |
|---|---|---|---|---|---|
| demo | vision-only | **38%** | **62%** | 79% | 85% |
| demo | OpenVTLA | 24% | 56% | **84%** | **92%** |
| demo + DAgger | vision-only | 66% | 70% | 68% | 74% |
| demo + DAgger | OpenVTLA | **73%** | **79%** | **86%** | **88%** |
| demo + DAgger | N0-VTLA (SOTA) | 32% | 46% | 44% | **94%** |

- demo만 쓸 때는 USB와 can에서 촉각 모델이 더 낮다. demo에는 실패에서 벗어나는 상태가 없기 때문이다.
- DAgger 후에는 네 과제 모두 촉각 모델이 높다. DAgger로 오른 폭도 촉각 모델이 크다(USB +49 vs +28).

**(b) 정책은 실제로 촉각에 의존한다.** 평가할 때 촉각 입력을 "접촉 없음" 프레임으로 고정한 결과(20회):

| 과제 | 정상 → 촉각 고정 |
|---|---|
| gear | 18 → 0 |
| chip | 19 → 4 |
| can | 16 → 13 |
| USB | 14 → 13 |

**(c) 촉각을 더 쓰게 강제하면 오히려 떨어진다.** 같은 DAgger 데이터에서 학습 목표만 바꾼 결과(DAgger 대비):
- 촉각 attention 하한: gear −18, can −24
- 촉각 이벤트 보조 분류: USB −17
- 접촉 상태 토큰: USB −17
- margin loss: USB 0/53

**(d) 카메라 차단 학습의 향상은 촉각 효과가 아니었다.**
- 접촉 중 카메라 하나를 확률적으로 가리면 gear 92%, can 86%까지 오른다.
- 하지만 같은 차단으로 vision-only도 같은 크기만큼 오른다(can 70→80, gear 68→84, chip 74→78).
- 학습 seed를 바꾸면 재현되지 않았다(gear 84%, can 72%).
- 어느 카메라를 가려야 하는지도 과제마다 다르고(gear는 top, can은 gripper), 미리 정하는 규칙 두 가지 모두 실패했다.

**(e) 촉각만으로는 안 된다.** 접촉 중 카메라를 모두 끄면 촉각이 있어도 실패한다(50회: gear 0, chip 0, USB 1).

### 2.3 기존 모델의 한계 → 설계 요구사항

| 관찰된 한계 | 원인 해석 | MoE 설계에서의 대응 |
|---|---|---|
| 촉각 attention은 0.4–2%인데 촉각을 고정하면 gear가 18→0으로 무너진다. 융합 결과만 보고는 어느 감각이 언제 기여하는지 알 수 없다 | 모든 감각이 VLM 안에서 양방향 attention으로 섞인다 | 감각마다 따로 둔 expert가 **VLM 이전** 원본 토큰만 읽는다 |
| "촉각을 써라"는 목표는 모두 성능을 떨어뜨렸다 | 필요한 감각이 과제·단계마다 다른데 하나를 정답으로 지시했다 | 정답 감각을 지시하지 않는다. **그 순간 행동 오차를 실제로 줄인 감각**을 router 정답으로 쓴다 |
| 가려야 할 카메라가 과제마다 다르다 | 감각 선택이 데이터와 단계에 달려 있다 | 두 카메라를 별도 expert로 두고, 행동 토큰마다 router가 고른다 |
| 촉각을 "접촉 없음"으로 바꾸는 실험은 거짓 입력이다. "쓴다"와 "속는다"를 구분할 수 없다 | 융합 결과만으로는 감각별 사용량을 볼 수 없다 | 감각마다 expert를 두고 router weight로 감각 선택을 **드러나게** 한다. 테스트 중 매 호출의 weight와 감각별 영향을 기록한다 |
| 기존 모델의 성능은 지켜야 한다 | 새 모듈이 처음부터 행동을 흔들면 안 된다 | 출력층을 0으로 초기화한 residual이다. 학습 시작점이 기존 DAgger 모델과 정확히 같다 |

## 3. 방법: 감각별 MoE

![architecture](figures/moe_architecture.png)

### 3.1 구조
기준선 pi0.5의 action expert가 행동 토큰 T=50개의 hidden `h ∈ R^{T×D}`를 낸다. 기존 모델은 이것을 바로 action head(`W_out`)로 velocity로 바꾼다. 우리는 그 사이에 MoE를 넣는다.

```
h        = ActionExpert(prefix[이미지, 언어, 촉각], 상태, x_t)          # 기존 OpenVTLA, [T, D]
E_s      = 감각 s의 VLM 이전 토큰  (top: SigLIP 256개, gripper: SigLIP 256개, touch: AnyTouch2 18개)
z_s      = CrossAttn_s(query = h, key/value = [null_s ; E_s])          # expert s는 자기 감각만 본다
z_s      = z_s + FFN_s(z_s)
p        = softmax(Router(sg(h), sg(pool(touch))))                    # 행동 토큰마다 [T, 3]
w        = top-2(p) 재정규화,  빠진 감각은 -∞로 마스킹
v_t      = W_out( h + Σ_s w_s · Out_s(z_s) )                           # Out_s는 0 초기화
```

### 3.2 설계 이유

**왜 action expert 출력 `h`를 query로 쓰는가**
- `h`는 이미 모든 입력과 현재 노이즈 단계를 반영한 "지금 내려는 행동"의 표현이다. 그래서 "이 행동을 정하려면 어떤 증거를 다시 봐야 하나"를 묻는 query로 적합하다.
- 행동 토큰마다 query가 다르다. 그래서 같은 chunk 안에서도 가까운 미래 step과 먼 미래 step이 다른 감각을 고를 수 있다.
- MoE 출력이 `W_out` 바로 앞에 더해진다. 따라서 expert의 기여를 **velocity 공간에서 직접** 잴 수 있다: `c_s = Out_s(z_s) · W_out`. 이 성질이 3.3의 "행동 오차로 router를 가르치는 학습"을 가능하게 한다.

**왜 VLM 이전 토큰을 다시 읽는가**
- pi0.5의 prefix는 양방향 attention이다. 그래서 VLM 출력의 이미지 위치에는 이미 촉각이 섞여 있다.
- 감각별 expert가 의미를 가지려면 섞이기 전의 증거를 읽어야 한다. 각 expert는 attention mask로 다른 감각의 토큰을 볼 수 없다.
- null token을 두어, 감각이 통째로 빠져도 expert 출력이 정의되게 했다.

**왜 router가 `h`를 stop-gradient로 읽는가**
- router 손실이 기준선의 표현을 바꾸지 않게 하기 위해서다.
- 손가락별로 평균한 촉각 벡터를 router에 함께 넣어, 한쪽 접촉과 양쪽 접촉을 구분할 수 있게 했다.

**왜 top-2, zero-init residual인가**
- 감각 3개 중 2개를 섞을 수 있게 했다. 예를 들어 정렬 단계는 gripper view + 촉각을 쓸 수 있다.
- 0으로 초기화하면 학습 0 step의 정책이 기존 DAgger 모델과 같다. 그래서 MoE가 기존 성능을 깎지 않고 "추가 정보"로만 들어가는지 볼 수 있다.

### 3.3 학습 목표

flow matching 손실에 세 항을 더한다. `r = u_t − W_out(h)`는 기준선이 못 맞춘 velocity 잔차다(stop-gradient).

1. **expert 단독 손실 (가중치 0.1):** 각 expert가 자기 감각만으로 잔차를 줄이게 한다. `gain_s = |r|² − |r − c_s|²`를 키운다. 이 항이 없으면 router가 아직 학습되지 않은 expert들 사이에서 고르게 된다.
2. **효용 기반 router 학습 (0.01):** router의 정답 분포를 `softmax(gain_s / scale)`로 두고 cross-entropy로 학습한다.
   - 한 토큰의 gain은 flow 노이즈에 크게 흔들려서, 10개 토큰 단위로 평균한다. 빠진 감각은 정답에서 뺀다.
   - "어느 감각을 써라"를 사람이 정하지 않는다. **실제로 행동 오차를 줄인 감각**을 고르게 한다. 2.2(c)의 실패에 대한 직접적인 대응이다.
3. **약한 균형 항 (0.001):** 한 번도 쓰이지 않는 expert만 막는다. 사용 빈도가 균등할 필요는 없으므로 약하게 둔다.

### 3.4 기존 MoE 방식과의 차이

| | ForceVLA (NeurIPS 2025) | MoDE-VLA (arXiv 2026) | Multi-Modal Policy Consensus (arXiv 2025) | Mod-Squad (CVPR 2023) | **본 연구** |
|---|---|---|---|---|---|
| expert가 보는 입력 | VLM 출력 + 힘 특징, 모든 expert가 같은 입력 | 힘·촉각 특징 | 감각마다 별도 정책 | 과제별 공유 입력 | **expert당 감각 하나, VLM 이전 원본** |
| query / 삽입 위치 | VLM 뒤 융합 토큰 | action 쪽 residual | 정책 출력 단계에서 합의 | 백본 내부 | **action expert 출력이 query, action head 바로 앞 residual** |
| router 학습 신호 | 행동 손실 + 부하 균형 | 행동 손실 | 학습된 합의 가중치 | 과제–expert 상호정보량 | **expert별 행동 오차 감소량(효용)을 정답으로 지도** |
| 감각 기여 측정 | – | – | 가중치로 해석 | – | **테스트 중 매 호출의 router weight + 감각별 영향 추적** |

- 각 구성 요소(감각별 expert, router)는 이미 있는 기법이다. 새로운 점은 조합이다.
  - action expert 출력을 query로 써서 velocity 공간 효용을 정의했다.
  - 그 효용으로 router를 지도했다.
  - 테스트 중 감각 선택과 영향을 매 호출 기록했다.
- 관련 연구를 모두 조사하지는 않아서 "최초"라고 말하지 않는다.

## 4. 실험 설정

- **모델:** 감각별 MoE(`_sense_nodrop`). 3절의 구조와 학습 목표를 쓴다.
- **비교군:** 기준선 OpenVTLA + DAgger(MoE 없음, MoE 학습의 시작점), vision-only + DAgger, 카메라 하나 차단, N0-VTLA. 모두 같은 데이터로 학습했다.
- **초기화와 학습**
  - 각 과제의 OpenVTLA DAgger 모델(5k step)에서 시작해, MoE를 추가하고 3k step을 더 학습했다(B200, batch 64, lr 2.5e-5 → 2.5e-6 cosine).
  - 데이터는 2.2의 DAgger 모델과 같다(demo : DAgger = 1:1, gear는 선별 DAgger).
  - 기준선 대비 학습 step이 3k 더 많다. 출발점이 기준선과 같으므로 "같은 모델에 MoE를 붙여 더 학습했을 때"의 비교다.
- **평가:** seed 10000부터 연속으로 평가했다. 실패 분석은 seed 10000–10049에서 모델끼리 짝지어 비교했다(McNemar 검정). 50회 평가의 95% 신뢰구간은 최대 ±14%p다.
- **분석 지표**
  - **실패 유형:** 시뮬레이터의 성공 진단값(플러그–슬롯 오차, 기어–축 오차와 회전각)으로 최종 상태를 분류한다.
  - **router weight:** 테스트 중 매 policy 호출에서 감각별 expert에 준 top-2 weight.
  - **감각별 영향:** 매 호출마다 같은 노이즈로 "전체 / 감각 하나 제거" 4개를 한 배치로 풀어, 50-step chunk의 RMS 변화량을 잰다. 실제 실행되는 행동은 바뀌지 않는다(차이 < 1e-6). 모델당 7–8 에피소드.
    - 주의: 이 모델은 감각이 빠진 입력을 학습한 적이 없어서, 영향의 절대 크기는 부풀려질 수 있다. 같은 모델 안에서 단계별, 성공·실패별 비교로만 해석한다.

## 5. 결과

**표 1. 성공률** (괄호는 성공/평가 에피소드 수, 2026-12-13 01:50 기준)

| 모델 | USB | gear | chip | can |
|---|---|---|---|---|
| vision-only + DAgger | 66% | 68% | 74% | 70% |
| **기준선:** OpenVTLA + DAgger (MoE 시작점) | 73% | 86% | 88% | 79% |
| OpenVTLA + DAgger + 카메라 하나 차단 | 68% | 92% | 92% | 86% |
| N0-VTLA + DAgger (SOTA) | 32% | 44% | 94% | 46% |
| **감각별 MoE (+3k)** | 67% (39/58) | 84% (49/58) | 100% (8/8) | 실험 전 |

- MoE는 아직 기준선을 넘지 못했다. USB −6, gear −2로 오차 범위 안이고, chip은 8회뿐이다.
- gear에서 같은 seed로 짝지은 비교가 유의한 것은 vision-only와 촉각 모델들 사이뿐이다(p=0.004–0.049). MoE와 기준선은 차이가 없다.

## 6. 분석

### 6.1 실패 유형: 어디서 실패하는가

![failure modes](figures/sense_failure_modes.png)

**USB**
- 모든 모델·에피소드에서 잡기는 성공한다(잡는 시점 53±1 step, 다시 잡기 0회).
- 실패는 전부 **플러그가 슬롯 위 9–24 mm에 얹힌 채 끝난 경우**다. 두 유형으로 나뉜다.
  - **2 mm 넘게 어긋남:** vision-only 13건, MoE 8, 카메라 차단 6, 기준선 4. 촉각은 이 유형을 줄이지만, MoE는 기준선보다 많다.
  - **정렬됐지만 못 밀어 넣음:** 기준선 11, MoE 8, vision-only 6. 정렬 이후의 삽입 동작이 남은 병목이다.

**gear**
- vision-only는 실패 16건 중 15건이 **기어가 축에 안 들어감**이다. 촉각 모델은 이 유형이 3–4건이다. 촉각의 효과가 "축에 끼우기" 한 단계에 몰려 있다.
- MoE의 실패 구성(축 미삽입 4, 회전 실패 3)은 기준선과 같다.

### 6.2 router는 촉각 expert를 거의 고르지 않는다

테스트 중 router가 각 expert에 준 평균 weight(top-2, 합 1):

| 과제 · 구간 | top view | gripper view | touch |
|---|---|---|---|
| USB · 정렬까지(step < 130) | 0.49 | 0.48 | 0.03–0.04 |
| USB · 삽입 구간(step ≥ 130) | 0.50 | 0.50 | 0.006–0.008 |
| gear · 축 맞추기 전(step < 180) | 0.48 | 0.47 | 0.05 |
| gear · 축 맞추기(step ≥ 180), 성공 / 실패 | 0.46 / 0.48 | 0.43 / 0.46 | **0.105 / 0.062** |
| chip · 전체 | 0.47 | 0.47 | 0.06 |
| can · 전체 | 0.46 | 0.44 | 0.09–0.12 |

- 모든 과제에서 router는 두 카메라를 고른다. 촉각 expert weight는 0.01–0.12다.
- 원인: 촉각 expert의 단독 효용(gain)이 카메라 expert보다 작다. 그래서 효용을 정답으로 학습한 router가 top-2를 두 카메라로 고정한다.
- 접촉이 결정적인 구간에서도 마찬가지다. USB 삽입 구간에서는 촉각 weight가 오히려 가장 낮다(0.006–0.008).
- **예외적 신호:** gear 축 맞추기 구간에서 성공 에피소드의 촉각 weight(0.105)가 실패 에피소드(0.062)보다 높다. router가 촉각을 더 고른 에피소드가 성공했다. MoE 가설과 같은 방향이지만, 실패 에피소드가 2개뿐이다.

### 6.3 테스트 중 감각 영향

![trace](figures/trace_by_step.png)

| 과제 · 구간, 성공 / 실패 | top view | gripper view | touch |
|---|---|---|---|
| USB · step < 130 | 0.055 / 0.066 | 0.143 / 0.141 | 0.020 / 0.019 |
| USB · step ≥ 130 | 0.027 / 0.036 | 0.029 / 0.031 | 0.004 / 0.008 |
| gear · step < 180 | 0.012 / 0.012 | 0.105 / 0.101 | 0.010 / 0.011 |
| gear · step ≥ 180 | 0.008 / 0.031 | 0.214 / 0.273 | 0.012 / 0.031 |
| chip · 전체(모두 성공) | 0.012 | 0.115 | 0.009 |

- **gripper view가 행동을 결정한다.** 모든 과제의 접근 단계에서 gripper view를 뺄 때의 행동 변화가 가장 크다. 촉각의 7–13배다.
- **USB: 접촉 후 감각에 둔하다.**
  - 정렬까지는 성공·실패의 지표가 같다.
  - 삽입 구간(step ≥ 130)에서는 세 감각 모두 영향이 0.03 이하로 떨어진다. 실패 에피소드는 300 step까지 이 수준으로 평탄하게 남는다.
  - 플러그가 슬롯 위에 얹혀 있는데도 어느 감각을 빼도 행동이 거의 안 바뀐다. 다시 들어 올려 맞추는 회복 동작이 보이지 않는다.
- **gear: 접촉 후 감각에 과민하다.**
  - 축 맞추기 구간에서 실패 에피소드의 영향이 성공보다 크다. top view 4배, 촉각 2.6배, gripper view 1.3배다.
  - 감각 하나만 바뀌어도 행동이 크게 변하는 상태에서, 기어를 밀고 비트는 동작을 반복하다 끝난다.

## 7. 한계
- **표본 크기:** 평가가 진행 중이다(chip 8회, can 미완료). 성공률 차이 대부분이 통계적으로 유의하지 않다. 테스트 중 추적은 모델당 실패 에피소드가 2개다.
- **학습량:** 같은 3k step을 MoE 없이 더 학습한 대조군이 없어서, 추가 학습의 효과와 MoE의 효과를 분리하지 못했다.
- **감각 영향의 크기:** 감각이 빠진 입력을 학습하지 않은 모델에서 감각을 빼고 쟀다. 크기는 부풀려졌을 수 있고, 상대 비교로만 해석했다.
- **촉각 표현:** AnyTouch2 토큰 하나로만 다뤘다. 눌림(normal)과 전단(shear)을 나누지 않았다.
- **vision-only MoE 대조군**(`pi05_vision_*_sense_nodrop`)은 아직 학습하지 않았다.

## 8. 진단과 v2 계획

### 8.1 왜 아직 결과가 좋지 않은가
1차 결과는 "융합은 잘 됐는데 행동이 안 나왔다"가 아니다. **의도한 감각 선택형 융합이 아직 일어나지 않았다.** 따라서 MoE 가설은 기각된 것이 아니라 아직 제대로 검증되지 않았다.

1. **router 쏠림:** 촉각 expert의 단독 효용이 카메라보다 작아, router가 top-2를 두 카메라로 고정했다(촉각 weight 0.01–0.12). 단계마다 감각을 골라 쓰는 동작이 생기지 않았다.
2. **기존 경로의 지배:** 촉각은 VLM prefix에도 그대로 들어간다. MoE는 이미 수렴한 기준선 위에 붙인 0 초기화 residual이고, 낮은 학습률로 3k step만 학습했다. expert의 보정이 작아 성능이 기준선과 같다. router weight도 "촉각을 얼마나 쓰는가"를 나타내지 못한다. 촉각이 router를 거치지 않고 backbone으로 들어가기 때문이다.
3. **융합 품질은 아직 측정하지 않았다:** USB 실패 상태에서는 감각을 빼도 행동이 거의 바뀌지 않는다(6.3). 실패를 구분할 정보가 `h`에 들어 있는지 probe로 확인해야 원인을 가를 수 있다.
   - 들어 있으면 원인은 행동 생성(회복 동작이 없는 데이터)이다.
   - 없으면 원인은 융합이다.

### 8.2 v2 실험 계획

| 변경 | 겨냥한 원인 | 참고한 아이디어 | 확인 지표 |
|---|---|---|---|
| 촉각을 VLM prefix에서 빼고 **expert 경로로만** 입력 | 2 | ForceVLA: 힘 신호를 MoE로만 융합 | router weight = 촉각 사용량, 촉각 고정 시 하락 |
| 촉각 expert를 **항상 켜는 shared expert**로 두고, 카메라는 top-1 선택 | 1 | DeepSeekMoE의 shared expert | 접촉 구간의 촉각 weight |
| 접촉 단계–expert **상호정보량 loss** 사용(코드에 있음, 현재 가중치 0), 효용 정답의 온도 완화 | 1 | Mod-Squad (CVPR 2023) | 단계별 router 분포 차이 |
| demo base에서 5k step 학습(원래 프로토콜) + "MoE 없이 +3k" 대조군 | 2 | docs/moe.md 프로토콜 | 같은 seed 짝지은 성공률 |
| `h`에서 실패 상태(정렬 오차, 걸림) linear probe | 3 | probing | AUROC |
| 감각 기여를 "빼기" 대신 **다른 장면의 감각으로 바꿔 넣기**로 측정 | 측정 | 2.2(b)의 촉각 고정 실험 | 바꿔 넣을 때의 행동 변화 |

- **v2의 목표**
  - (a) 촉각이 필요한 단계(기어 축 끼우기, USB 가장자리)에서 router가 촉각 expert를 고른다. 6.2의 gear 신호(성공 시 촉각 weight가 높음)를 키우는 방향이다.
  - (b) USB 73%, gear 86% 이상으로 기준선 이상을 회복한다.
  - (c) 6.1의 실패 유형 중 촉각이 줄여야 할 유형(USB 어긋남, gear 축 미삽입)이 줄어든다.
- **진행 중:** 감각별 MoE gear 5k step 모델 평가, can 3k 평가.

### 8.3 지금까지 얻은 것
- 테스트 중 매 호출의 router weight와 감각별 영향을 기록하는 분석 도구가 생겼다. 실패 유형 분류와 함께 v2를 평가할 기준이 된다.
- 이 벤치마크에서 행동은 gripper view가 결정하고, 촉각의 효과는 특정 접촉 단계(기어 축 끼우기, USB 가장자리 정렬)에 몰려 있다. v2가 겨냥할 지점이 이 단계들이다.
- USB는 접촉 후 감각에 둔하고 gear는 과민하다. v2에서는 성공률과 함께 이 두 지표가 바뀌는지를 본다.

## 부록 A. 감각 제거 학습 변형(`_sense`)

본문 모델과 같은 구조에, 학습 샘플의 30%에서 무작위 감각 부분집합을 입력(backbone과 expert 모두)에서 지우고 학습한 변형이다. 감각이 빠진 입력을 학습해 두면 감각을 지워서 기여도를 재는 측정이 공정해진다는 것이 목적이었다. USB 성능이 떨어져 본문 모델에서 제외했다.

| | USB | gear | chip |
|---|---|---|---|
| `_sense` (+3k, 감각 제거 p=0.3) | 52% (30/58) | 79% (56/71) | 80% (16/20) |
| 본문 MoE (`_sense_nodrop`) | 67% (39/58) | 84% (49/58) | 100% (8/8) |

- **같은 seed 58개로 짝지은 비교:** USB 12 vs 21 seed (p=0.16), gear 4 vs 7 (p=0.55).
- **USB에서 손해였던 이유 (추정)**
  - 슬롯과 2 mm 넘게 어긋나는 실패가 10건으로, 본문 MoE(8)와 기준선(4)보다 많다.
  - 남길 감각 수를 0–2개 중 고르기 때문에 샘플의 약 10%가 감각 0개로 학습됐다.
  - 정렬 구간에서 gripper view를 뺄 때의 행동 변화가 0.02–0.04로 작다. gripper view 의존이 줄어든 것으로 보인다.
- **학습 프레임 Shapley 기여** (B200, 상태별 128 프레임, 감각 3개의 부분집합 8개로 정확히 계산):
  - 모든 상태에서 gripper view가 40–79%로 가장 크고, 촉각은 8–22%(95% 구간이 0을 넘음)다.
  - USB에서는 삽입이 진행될수록 촉각 몫이 커진다(10% → 19% → 22%).
  - router의 촉각 weight는 0.00–0.13이다.

![sense shares](figures/sense_shares.png)

## 부록 B. 재현
- 모델 코드: `src/openpi/models/tactile_moe.py`, `src/openpi/models/pi0.py`(`_moe_sources`, `keep_senses`, `sample_actions(trace=True)`)
- config: `openvtla_<task>_dagger[_sel]_sense`, `..._sense_nodrop` (`src/openpi/training/config.py`)
- 분석 스크립트
  - `scripts/sense_contribution.py`: Shapley
  - `scripts/analysis/analyze_sense.py`: 실패 유형
  - `scripts/analysis/analyze_trace.py`: 테스트 중 추적
  - `scripts/make_sense_clips.py`: 영상
- 영상: HF `yrpark/openvitac-presentation-videos`, `sense_moe/`
- 세부 분석: [sense_analysis.md](sense_analysis.md), 기존 실험 전체: [results.md](results.md)

## 부록 C. 발표 영상과 멘트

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

### 2. 기존 결과 (build-up)

**① `10_dagger_collection_usb_seed20001.mp4`: DAgger 데이터를 어떻게 모았나**
- 멘트: "demo만으로 학습한 정책을 돌리다가, 플러그가 슬롯 입구에 걸리는 순간 스크립트 전문가가 개입합니다. 초록은 정책, 주황은 전문가 구간입니다. 이 회복 구간을 데이터로 모았습니다."

**② `01_usb_demo_vs_dagger_seed10000.mp4`: DAgger의 효과 (같은 seed, 위 demo / 아래 DAgger)**
- 멘트: "같은 장면입니다. demo만 본 모델은 입구에 걸려 멈추고, DAgger 데이터를 넣은 모델은 꽂습니다. USB가 24%에서 73%로 올랐습니다."

**③ `03_gear_touch_ablation_seed10000.mp4`: 정책은 촉각에 의존한다**
- 멘트: "같은 모델에 촉각 입력만 '접촉 없음' 프레임으로 고정했습니다. 기어를 축 위로 옮기는 것까지는 똑같은데, 끼우고 돌리는 단계로 넘어가지 못합니다. 20번 중 18번 성공하던 것이 0번이 됩니다. 정책이 '축에 닿았다'를 촉각으로 판단한다는 뜻입니다."

### 3. 기존 방식의 한계

**`06_gear_cameras_off_in_contact_seed10000.mp4`: 촉각만으로는 안 된다**
- 멘트: "그렇다고 촉각만 있으면 되는 것은 아닙니다. 접촉하는 동안 두 카메라를 끄면 촉각이 있어도 gear 50번 중 0번입니다. 촉각은 카메라를 대신하지 못하고, 함께 쓰일 때 결정적입니다. 그래서 '언제 어떤 감각을 얼마나 쓰나'를 모델이 고르게 하는 구조가 필요했습니다."

### 9. 실패 유형

USB는 두 실패 영상을 이어서 보여 주면 대비가 잘 된다.

**`sense_moe/insert_USB_1_xy_misaligned_at_slot_sense_nodrop_seed10005.mp4`**
- 멘트: "USB는 잡기에서는 한 번도 실패하지 않습니다. 실패는 전부 플러그가 슬롯 위에 얹힌 채 끝납니다. 이 경우는 슬롯과 2 mm 넘게 어긋났습니다. 상단에 시뮬레이터가 잰 최종 오차가 나옵니다."

**`sense_moe/insert_USB_2_aligned_but_not_pushed_in_sense_nodrop_seed10011.mp4`**
- 멘트: "이건 1.1 mm 이내로 맞췄는데도 입구에 걸려 못 들어간 경우입니다. 위치는 맞췄지만 밀어 넣는 동작이 안 됩니다."

**`sense_moe/gear_assembly_1_gear_not_on_shaft_sense_nodrop_seed10008.mp4`**
- 멘트: "gear의 실패는 대부분 기어가 축에 안 들어가는 경우입니다. 이 MoE 모델의 실패 7건 중 4건이 이 유형입니다."

**`sense_moe/gear_assembly_3_gear_not_on_shaft_vision-only_seed10005.mp4`**
- 멘트: "촉각이 없는 vision-only 모델은 실패 16건 중 15건이 이 유형입니다. 영상에서는 축 옆 8 mm에서 멈춥니다. 촉각의 효과가 '축에 끼우기' 단계에 몰려 있다는 근거입니다."

### 10. router weight

두 영상을 나란히 또는 연달아 틀고, 아래 패널 왼쪽의 **초록(touch) 막대**를 가리킨다.

**`sense_weights/gear_assembly_success_seed10050.mp4`** (12초)
- 9초 전후로 기어를 축에 맞추는 구간이 시작된다. 이 구간에서 touch weight가 평균 0.04 → 0.105로 오르고, 10초쯤 최대 0.18이 된다.
- 멘트: "router는 대부분 두 카메라를 고르지만, 성공한 에피소드에서는 기어를 축에 맞추는 순간 촉각 expert의 weight가 올라갑니다."

**`sense_weights/gear_assembly_fail_seed10052.mp4`** (20초)
- 같은 구간(9초 이후)에서 touch weight는 0.06 → 0.08로 거의 그대로다.
- 멘트: "실패한 에피소드는 같은 구간에서 촉각을 덜 고릅니다. 실패 에피소드가 2개뿐이라 근거는 약하지만, 우리 가설과 같은 방향의 신호이고, v2에서 이걸 키우려고 합니다."

### 11. 테스트 중 감각 영향

이 슬라이드에서는 아래 패널 **오른쪽 막대(감각을 뺐을 때 행동 변화)**를 가리킨다.

**`sense_weights/insert_USB_fail_seed10051.mp4`** (15초): USB는 둔하다
- 0–6초(옮겨서 맞추기): gripper 막대가 크다(평균 0.14).
- 6초 이후(삽입 구간): 모든 막대가 작아진다(gripper 0.04, touch 0.009). 플러그가 슬롯 위에 얹힌 채 15초 끝까지 그대로다.
- 멘트: "플러그가 슬롯 위에 걸려 있는데, 어느 감각을 빼도 행동이 거의 안 바뀝니다. 정책이 감각 정보에 반응해서 다시 들어 올려 맞추는 동작을 하지 않습니다."
- 비교로 `insert_USB_success_seed10050.mp4`(10초)를 틀면, 7초에 삽입 구간에 들어가 바로 끝난다.

**`sense_weights/gear_assembly_fail_seed10052.mp4`** (20초): gear는 과민하다
- 9초 이후(축 맞추기): gripper 막대가 평균 0.10 → 0.46으로 커지고 12초쯤 가장 크다. touch도 0.012 → 0.051로 4배다.
- 멘트: "반대로 gear 실패는 감각 하나만 바뀌어도 행동이 크게 흔들립니다. 기어를 밀고 비트는 동작을 반복하다 시간이 끝납니다. USB는 둔해서, gear는 과민해서 실패합니다."

### 쓰지 않는 영상 (참고)
- **can (`sense_weights/empty_can_selection_*`)**: 발표 기준으로 can은 "실험 전"이므로 쓰지 않는다.
- **chip (`sense_weights/grasp_chip_success_seed10000`)**: 53초로 길고 실패 영상이 없다. 질문이 나오면 보여 준다. 끝부분(50초)에서 touch weight가 0.17까지 오른다.
- **`sense_moe/`의 `_sense` 영상 2개**(`gear_assembly_2_…_sense_seed10008`, `insert_USB_3_…_sense_seed10006`): 부록 모델이라 쓰지 않는다.
