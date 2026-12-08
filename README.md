# 13팀 - Causal Attention의 마스킹 방식 비교와 FlashAttention을 통한 최적화

- 주제: 우리가 구현한 Causal Attention을 출발점으로, 마스킹 방식과 FlashAttention이라는 다른 선택지를 비교한다
- 핵심 질문: **우리 구현은 T×T Score를 모두 계산한 뒤 절반을 버린다. 처음부터 계산하지 않을 수는 없을까?**
- 비교 대상: 명시적 마스킹(곱셈 후 재정규화 · Boolean Masking · Additive Masking)과 커널 최적화(FlashAttention)

> 마스킹 방식은 **무엇을 가릴지**를 정하고, FlashAttention은 **어떻게 계산할지**를 정한다.

---

## 0. 도입 — 이 주제를 고른 이유

- **계기**: Day 4~5에서 Causal Attention을 공부하며 마스킹 방식의 차이와 FlashAttention을 처음 알게 되었다.
- **계획**: Day 8까지 과제를 끝낸 뒤 직접 구현해 비교해 보려 했다.
- **현실**: 시간 관계상 구현까지는 하지 못했다.
- **차별점**: 과제 범위를 넘어 "우리 구현을 다르게 만든다면?"을 공부한 것 자체를 차별점으로 준비했다.

> 이 발표는 직접 구현한 Day 4~5의 Attention을 기준으로 한다.
> FlashAttention은 구현하지 않았고, "이 방향으로 바꿨다면 무엇이 달라졌을까"를 분석한다.

---

## 1. 우리가 만든 Causal Attention

```mermaid
flowchart LR
    X["입력 Token<br/>(B, T, d_in)"] --> QKV["Q, K, V 생성<br/>(B, H, T, D)"]
    QKV --> SCORE["Attention Score<br/>(B, H, T, T)"]
    SCORE --> MASK["Causal Mask<br/>미래 위치 = -∞"]
    MASK --> SOFTMAX["Softmax / √D"]
    SOFTMAX --> OUT["Value와 가중합<br/>(B, T, d_out)"]

    classDef input fill:#dbeafe,stroke:#2563eb,color:#1e3a8a
    classDef process fill:#ede9fe,stroke:#7c3aed,color:#3b0764
    classDef mask fill:#fef3c7,stroke:#d97706,color:#78350f
    classDef output fill:#dcfce7,stroke:#16a34a,color:#14532d

    class X,QKV input
    class SCORE,SOFTMAX process
    class MASK mask
    class OUT output
```

우리 코드의 핵심 세 줄 (`src/attention_practice.py`, `src/attention.py`):

```python
mask = self.mask.bool()[:T, :T]                               # context_length × context_length 버퍼를 잘라 씀
attn_scores = attn_scores.masked_fill(mask, float("-inf"))    # True(미래 위치)를 -∞로
attn_weights = torch.softmax(attn_scores / D ** 0.5, dim=-1)  # exp(-∞) = 0
```

- 미래 Token을 보면 정답을 미리 보는 셈이므로, 대각선 위쪽을 차단한다.
- 대각선(자기 자신)은 가리지 않는다. 그래서 모든 행에 참고할 위치가 최소 하나 남는다.

```text
          Key
          1  2  3  4
Query  1 [O  X  X  X]
       2 [O  O  X  X]      O: 참고 가능
       3 [O  O  O  X]      X: 차단 (mask = True)
       4 [O  O  O  O]
```

**여기서 출발한 질문**

- X 자리도 일단 Score를 **계산한 뒤** 버린다. T가 길어지면 버리는 계산과 메모리가 T²에 비례해 커진다.
- Mask를 **표현하는 방법**은 이것 하나뿐일까?

---

## 2. 마스킹 표현 방식과 적용 방식 비교

세 방식 모두 "미래 Weight = 0"이라는 결과는 같다. 이 방식들은 같은 기준으로 나란히 놓이는 것이 아니라, 두 가지 기준으로 나뉜다.

- **표현 방식**: 차단할 위치를 무엇으로 나타내는가 (True/False, 0/-∞)
- **적용 방식**: 언제, 어떻게 미래를 지우는가 (Softmax 전 -∞, Softmax 후 0을 곱함)

| 방식 | 표현 | 적용 | 장점 | 한계 |
|---|---|---|---|---|
| 곱셈 후 재정규화 (교재 3.5.1의 첫 방법) | 0/1 행렬 | Softmax 뒤에 0을 곱하고 행 합으로 다시 나눔 | 직관적 | 연산이 한 번 더 필요 |
| Boolean Masking (**우리 구현**) | True/False | `masked_fill`로 True 위치를 -∞로 채운 뒤 Softmax | 차단 위치가 한눈에 보임 | API마다 True의 의미가 다름 |
| Additive Masking | 0/-∞ 행렬 | Score에 더한 뒤 Softmax | Padding mask와 **더해서** 합치기 쉬움 | Mask 행렬을 실수로 저장 |

- Boolean과 Additive는 서로 다른 알고리즘이 아니다. 우리 구현도 **Boolean으로 표현하고 -∞로 적용**한다.
- PyTorch의 `F.scaled_dot_product_attention`도 Boolean Mask를 Additive Mask 형태로 바꿔 처리할 수 있다.
- `is_causal=True`는 별도의 마스킹 방식이 아니다. PyTorch에 "인과적 마스킹을 적용하라"고 전달하는 옵션이다. 실제 계산은 입력 조건에 따라 FlashAttention, Memory-Efficient Attention, 일반 C++ 구현 중 하나가 선택된다. 이 내용은 3장에서 다룬다.

### 2.1 -∞를 쓰는 이유

```text
Score          [2.0, 1.5, 3.0, 2.5]
-∞로 차단      [2.0, 1.5,  -∞,  -∞]  → Softmax [0.62, 0.38, 0.00, 0.00]
0으로 차단     [2.0, 1.5, 0.0, 0.0]  → Softmax [0.53, 0.32, 0.07, 0.07]   ← 미래로 정보가 샘
```

- `exp(-∞) = 0`이므로 차단한 위치의 Weight가 정확히 0이 된다.
- 0은 "점수가 낮다"는 뜻일 뿐, `exp(0) = 1`이라 Weight가 남는다.

### 2.2 같은 True, 반대 의미 — Boolean Mask의 함정

| 사용처 | `True`의 의미 |
|---|---|
| 우리 구현 (`masked_fill`) | **가린다** |
| PyTorch `F.scaled_dot_product_attention`의 `attn_mask` | **참고한다** |

- 같은 Boolean Mask를 그대로 넘기면 과거를 가리고 미래만 보는 정반대 결과가 된다.
- Shape는 맞기 때문에 오류 없이 실행된다. 그래서 `test_future_weights_are_zero` 같은 값 검증이 필요하다.

### 2.3 -∞의 함정 — 행 전체가 가려지면

- 한 행이 전부 -∞이면 Softmax의 분모가 0이 되어 `nan`이 나온다.
- Causal Mask만 쓰면 대각선이 남아 생기지 않는다.
- Padding Mask를 더하는 경우(예: 왼쪽 Padding)에는 생길 수 있어 주의해야 한다.

**정리**: 세 방식은 표현과 적용 시점만 다를 뿐 결과는 같다. 하지만 **모두 T×T Score를 만든 뒤 지운다는 한계**가 같다.

```text
명시적 마스킹   T×T Score 전체 계산 → 미래 위치를 Mask로 제거      (계산한 결과를 지운다)
FlashAttention  블록 단위 계산      → 미래에 해당하는 블록은 건너뜀 (지울 계산을 하지 않는다)
```

---

## 3. FlashAttention — 계산하지 않는 방향

### 3.1 병목은 연산이 아니라 메모리 이동

기존 Attention은 T×T Score와 Weight를 GPU 메모리(HBM)에 썼다가 다시 읽는다. 이 읽고 쓰는 비용이 크다.

```mermaid
flowchart TB
    subgraph A["기존 Attention (우리 구현)"]
        A1["T×T Score 전체 계산"]
        A2["T×T 행렬을 메모리에 저장"]
        A3["Mask → Softmax → 가중합"]
        A1 --> A2 --> A3
    end

    subgraph B["FlashAttention"]
        B1["Q, K, V를 블록으로 분할"]
        B2["빠른 메모리(SRAM)에서 블록 계산"]
        B3["Online Softmax로 결과 누적"]
        B1 --> B2 --> B3
    end

    classDef old fill:#fee2e2,stroke:#dc2626,color:#7f1d1d
    classDef fast fill:#dcfce7,stroke:#16a34a,color:#14532d

    class A1,A2,A3 old
    class B1,B2,B3 fast
```

- **Online Softmax**: 블록을 하나씩 볼 때마다 최댓값과 합을 갱신하며 이어서 계산한다. 그래서 전체 행을 한 번에 펼치지 않아도 같은 결과가 나온다.
- FlashAttention은 Attention의 수학적 결과를 근사하지 않는 **Exact Attention** 알고리즘이다. 다만 부동소수점 연산 순서와 정밀도 차이로 실제 출력에는 미세한 오차가 생길 수 있다.

### 3.2 Causal과 만나면 — 지우지 않고 건너뛴다

```text
블록 단위로 본 Causal Attention (블록 4×4)

[계산  건너뜀 건너뜀 건너뜀]
[계산  계산   건너뜀 건너뜀]
[계산  계산   계산   건너뜀]
[계산  계산   계산   계산  ]
```

- 우리 구현: 대각선 위쪽도 계산한 뒤 -∞로 지운다.
- FlashAttention(-2): 대각선 위쪽 블록은 **아예 계산하지 않는다.** 대각선에 걸친 블록에서만 Mask를 적용한다.
- 즉 Mask가 "값을 지우는 연산"에서 **"계산을 생략하는 규칙"**으로 바뀐다.

| 비교 | 우리 구현 | FlashAttention |
|---|---|---|
| T×T Score·Weight 저장 | 중간 결과로 메모리(HBM)에 저장 | 저장하지 않고 블록 단위로 계산 |
| 중간 메모리 | T×T 행렬만큼 필요 | 전체 행렬이 없어 크게 줄어듦 |
| 미래 위치 | 계산 후 -∞ | 블록 단위로 건너뜀 |
| Mask 버퍼 | `context_length²` 크기로 등록 | 필요 없음 |
| Attention Weight 반환 | 가능 | 전체 행렬을 만들지 않아 불가 |

---

## 4. 우리 코드에 적용했다면 — Trade-off

PyTorch에서는 Day 4 함수 자리를 다음 한 줄로 바꿀 수 있다.

```python
context_vec = F.scaled_dot_product_attention(queries, keys, values, is_causal=True)
```

이 줄은 FlashAttention을 **직접 호출하는 것이 아니다.** GPU, dtype, 입력 크기 같은 조건이 맞을 때 PyTorch가 FlashAttention 커널을 선택할 수 있을 뿐이다.

하지만 우리 과제에서는 그대로 바꿀 수 없다.

- 우리 테스트는 `return_attention_weights=True`로 Weight를 받아 **행 합 = 1, 미래 Weight = 0, 대각선은 가리지 않음**을 직접 확인한다.
- FlashAttention은 Weight 행렬을 만들지 않으므로 이 검증을 할 수 없다.

| 선택 | 얻는 것 | 잃는 것 |
|---|---|---|
| 우리 구현 (명시적 Mask) | Weight를 보고 검증·시각화 가능 | 긴 문장에서 T×T 중간 행렬의 메모리 부담 |
| FlashAttention | 속도, 중간 메모리 감소 | Weight를 볼 수 없음 |

**제안하는 방향**: 학습·검증 단계는 명시적 Mask로 정확성을 확인하고, 이후 같은 입력에서 두 방식의 출력이 같은지 비교한 뒤 FlashAttention으로 교체한다.

---

## 5. 검증 상태

| 항목 | 확인할 내용 | 상태 |
|---|---|---|
| Boolean Masking (우리 구현) | 미래 Weight = 0, 행 합 = 1, 대각선 유지 | 확인함: `tests/test_attention_practice.py`, `tests/test_attention.py` 통과 |
| 미래 차단 | 미래 Token을 바꿔도 과거 출력이 그대로인가 | 확인함: `test_changing_future_does_not_change_past` |
| Additive Masking | 우리 구현과 출력이 같은가 | 미실험 |
| FlashAttention | 우리 구현과 출력이 같은가 (`is_causal=True`) | 미실험 |
| 속도·메모리 | T를 늘릴 때 차이 | 미실험 (GPU 필요) |

### 5.1 실험한다면 주의할 점

- 실행 환경이 CPU 버전 PyTorch라 GPU용 FlashAttention 커널의 효과는 측정할 수 없다.
- `scaled_dot_product_attention`을 불렀다고 FlashAttention이 쓰였다고 가정하면 안 된다. 하드웨어·dtype·입력 크기에 따라 다른 커널이 선택된다.
- 부동소수점 특성상 출력값에 미세한 차이가 생길 수 있으므로 `torch.allclose`로 비교한다.
- 성능 수치를 인용할 때는 논문의 값임을 밝힌다.

---

## 6. 결론

1. Causal Attention은 미래 Token의 정보가 현재 Token에 들어오는 것을 막는다.
2. 곱셈·Boolean·Additive 방식은 표현과 적용 시점만 다를 뿐 같은 결과를 만들고, 모두 T×T Score를 만든 뒤 지운다.
3. FlashAttention은 마스킹 방식이 아니라 커널 최적화다. Mask 규칙은 그대로 두고 계산 순서를 바꿔, **지울 계산과 메모리 이동을 처음부터 줄인다.**
4. 대신 Attention Weight를 볼 수 없으므로, **검증 가능성과 효율 사이의 선택**이 된다.

---

## 7. 참고 자료

- [Attention Is All You Need](https://arxiv.org/abs/1706.03762)
- [FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness](https://arxiv.org/abs/2205.14135)
- [FlashAttention-2](https://arxiv.org/abs/2307.08691)
- [PyTorch Scaled Dot Product Attention](https://pytorch.org/docs/stable/generated/torch.nn.functional.scaled_dot_product_attention.html)

---

## 8. 발표 구성 (4분)

| 시간 | 내용 | 핵심 |
|---|---|---|
| 0:00~0:25 | 도입 | Day 4~5에서 알게 됨, 구현은 못 했지만 공부 자체가 차별점 |
| 0:25~1:00 | 우리가 만든 Causal Attention | -∞ Mask 세 줄, "절반을 계산하고 버린다" |
| 1:00~1:55 | 마스킹 표현·적용 방식 비교 | 세 방식, -∞를 쓰는 이유, True 의미가 반대인 함정 |
| 1:55~2:55 | FlashAttention | 메모리 이동이 병목, 블록 계산, 대각선 위 블록 건너뛰기 |
| 2:55~3:35 | 우리 코드에 적용했다면 | Weight 검증 vs 속도·메모리 Trade-off |
| 3:35~4:00 | 결론 | 지우는 Mask에서 건너뛰는 계산으로 |

발표 대본: [docs/presentation-script.md](docs/presentation-script.md)
