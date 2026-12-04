# 13팀 - Causal Attention의 마스킹 방식 비교와 FlashAttention을 통한 최적화

- 주제: 미래 Token을 차단하는 Causal Mask의 동작 원리와 구현 방식 비교
- 핵심 질문: **미래 Token을 차단하는 방법은 어떻게 다르며, Attention 연산을 더 효율적으로 만들 수 있을까?**
- 비교 대상: Additive Masking · Boolean Masking · FlashAttention

---

## 1. 전체 흐름

![Causal Attention 전체 흐름](docs/images/causal-attention-flow.svg)

```mermaid
flowchart LR
    X["입력 Token"] --> QKV["Q, K, V 생성"]
    QKV --> SCORE["Attention Score 계산"]
    SCORE --> MASK["Causal Mask 적용"]
    MASK --> SOFTMAX["Softmax"]
    SOFTMAX --> WEIGHT["Attention Weight"]
    WEIGHT --> OUT["Value와 가중합"]
    
    classDef input fill:#dbeafe,stroke:#2563eb,color:#1e3a8a
    classDef process fill:#ede9fe,stroke:#7c3aed,color:#3b0764
    classDef mask fill:#fef3c7,stroke:#d97706,color:#78350f
    classDef output fill:#dcfce7,stroke:#16a34a,color:#14532d
    
    class X,QKV input
    class SCORE,SOFTMAX,WEIGHT process
    class MASK mask
    class OUT output
```

- Q(Query): 현재 Token이 참고할 정보를 찾기 위한 기준
- K(Key): 각 Token이 가진 정보를 비교하기 위한 기준
- V(Value): 실제로 전달할 정보
- Attention Score: Query와 Key의 유사도를 계산한 점수
- Causal Mask: 현재 Token이 미래 Token을 참고하지 못하도록 차단
- Attention Weight: Softmax를 통해 정규화한 참고 비율

**핵심 흐름**

`Q, K, V → Attention Score → Causal Mask → Softmax → Attention Weight → Output`

---

## 2. Causal Attention이 필요한 이유

일반적인 Self-Attention은 입력된 모든 Token을 서로 참고할 수 있다.

하지만 GPT와 같은 Autoregressive 언어 모델은 다음 Token을 예측하는 방식으로 동작한다.

이때 현재 Token이 미래 Token의 정보를 참고하면 정답을 미리 보는 문제가 발생한다.

따라서 **현재 Token은 자신보다 뒤에 있는 Token을 참고할 수 없도록 제한해야 한다.**

### 2.1 Causal Mask의 동작

예를 들어 다음과 같은 4개의 Token이 있다고 가정한다.

`[나는, 오늘, 학교에, 간다]`

각 Token이 참고할 수 있는 범위는 다음과 같다.

| Query | 나는 | 오늘 | 학교에 | 간다 |
|---|---:|---:|---:|---:|
| 나는 | O | X | X | X |
| 오늘 | O | O | X | X |
| 학교에 | O | O | O | X |
| 간다 | O | O | O | O |

- O: 참고 가능
- X: 참고 불가능

```text
          Key
          1  2  3  4
Query  1 [O  X  X  X]
       2 [O  O  X  X]
       3 [O  O  O  X]
       4 [O  O  O  O]
```

- 대각선 아래쪽과 대각선은 참고할 수 있다.
- 대각선 위쪽은 미래 Token이므로 차단한다.
- 이를 통해 각 위치에서 과거와 현재 정보만 사용하도록 만든다.

---

## 3. 마스킹 방식 비교

Causal Mask는 미래 Token을 차단한다는 목적은 같지만, 구현 과정에서 마스크를 표현하고 적용하는 방식에는 차이가 있다.

### 3.1 Additive Masking — -∞를 더하는 방식

**핵심**

- 미래 Token에 해당하는 Attention Score에 음의 무한대(-∞)를 더한다.
- Softmax 이전에 적용한다.
- Softmax에서 -∞에 해당하는 값은 0이 된다.

```mermaid
flowchart LR
    A["Attention Score"] --> B["미래 위치에 -∞ 적용"]
    B --> C["Softmax"]
    C --> D["미래 위치의 Weight = 0"]
    
    classDef normal fill:#dbeafe,stroke:#2563eb,color:#1e3a8a
    classDef mask fill:#fef3c7,stroke:#d97706,color:#78350f
    classDef result fill:#dcfce7,stroke:#16a34a,color:#14532d
    
    class A normal
    class B mask
    class C,D result
```

예시:

```text
Mask 적용 전
[2.0, 1.5, 3.0, 2.5]

Mask 적용 후
[2.0, 1.5, -∞, -∞]

Softmax 결과
[0.62, 0.38, 0, 0]
```

- 미래 Token의 Attention Weight가 0이 된다.
- 따라서 현재 Token은 미래 Token의 정보를 참고하지 않는다.

### 3.2 Boolean Masking — True / False로 구분하는 방식

**핵심**

- Boolean 값으로 참고할 위치와 차단할 위치를 구분한다.
- True와 False의 의미는 사용하는 API에 따라 달라질 수 있다.
- 내부적으로는 -∞를 더하는 방식이나 이에 상응하는 연산으로 처리될 수 있다.

예시:

```text
참고 가능 = True
참고 불가 = False

[True,  True,  False, False]
```

```mermaid
flowchart LR
    A["Boolean Mask"] --> B["참고 가능 / 불가능 구분"]
    B --> C["Attention 연산에 적용"]
    C --> D["미래 Token 차단"]
    
    classDef normal fill:#dbeafe,stroke:#2563eb,color:#1e3a8a
    classDef process fill:#ede9fe,stroke:#7c3aed,color:#3b0764
    classDef result fill:#dcfce7,stroke:#16a34a,color:#14532d
    
    class A normal
    class B,C process
    class D result
```

- 마스크를 Boolean 값으로 표현하기 때문에 차단할 위치를 직관적으로 구분할 수 있다.
- 다만 Boolean Mask와 Additive Masking은 완전히 다른 수학적 알고리즘이 아니다.
- 동일한 차단 규칙을 표현하는 방식이 다르며, 실제 계산 결과는 같아야 한다.

### 3.3 방식 비교

| 비교 항목 | Additive Masking | Boolean Masking |
|---|---|---|
| 표현 방식 | 0 또는 -∞ | True 또는 False |
| 적용 목적 | 미래 Score 차단 | 참고 위치 구분 |
| 적용 위치 | Softmax 이전 | Attention 연산 내부 |
| 결과 | 미래 Weight = 0 | 미래 Weight = 0 |
| 특징 | 수학적 원리가 명확함 | 마스크 표현이 직관적 |

**핵심 결론**

두 방식은 동일한 Causal Mask 규칙을 구현할 수 있다. 따라서 어느 방식이 무조건 더 빠르다고 단정할 수 없으며, 실제 성능은 프레임워크와 연산 커널의 구현에 따라 달라진다.

---

## 4. FlashAttention — Attention 연산 최적화

기존 Attention은 Attention Score와 Attention Weight 등의 중간 행렬을 계산하고 GPU 메모리에 저장하는 과정에서 메모리 접근 비용이 발생한다.

FlashAttention은 이러한 메모리 접근을 줄이기 위해 Attention을 작은 블록 단위로 나누어 계산한다.

### 4.1 기존 Attention과 FlashAttention

```mermaid
flowchart TB
    subgraph A["기존 Attention"]
        A1["전체 Attention Score 계산"]
        A2["중간 행렬 저장"]
        A3["Softmax 및 Weight 계산"]
        A1 --> A2 --> A3
    end
    
    subgraph B["FlashAttention"]
        B1["Q, K, V를 작은 블록으로 분할"]
        B2["블록 단위 Attention 계산"]
        B3["Online Softmax로 결과 누적"]
        B1 --> B2 --> B3
    end
    
    classDef old fill:#fee2e2,stroke:#dc2626,color:#7f1d1d
    classDef fast fill:#dcfce7,stroke:#16a34a,color:#14532d
    
    class A1,A2,A3 old
    class B1,B2,B3 fast
```

| 비교 | 기존 Attention | FlashAttention |
|---|---|---|
| 계산 방식 | 전체 행렬 중심 | 블록 단위 계산 |
| 중간 행렬 | GPU 메모리에 저장 | 전체 행렬을 저장하지 않음 |
| 메모리 접근 | 상대적으로 많음 | 불필요한 접근 감소 |
| 목적 | Attention 계산 | 계산 속도 및 메모리 효율 개선 |

### 4.2 Causal Attention과의 관계

FlashAttention은 Causal Mask 자체를 대체하는 새로운 마스킹 방식이 아니다.

Causal Mask의 규칙을 유지하면서 Attention 계산을 효율적으로 수행하는 최적화 알고리즘이다.

- Causal Attention: 미래 Token을 참고하지 못하게 제한하는 원리
- FlashAttention: Attention 계산 과정의 메모리 접근을 줄이는 최적화 방법

즉, **Causal Attention은 무엇을 참고할 수 있는지 결정하고, FlashAttention은 그 계산을 어떻게 효율적으로 수행할지 개선한다.**

---

## 5. 검증 및 비교 결과

동일한 입력과 Causal Mask 규칙을 사용해 구현 방식에 따른 결과를 비교한다.

| 검증 항목 | 확인할 내용 | 결과 |
|---|---|---|
| Additive Masking | 미래 위치의 Score가 -∞로 적용되는가? | 실험 후 기록 |
| Boolean Masking | 미래 위치가 차단되는가? | 실험 후 기록 |
| Attention Weight | 미래 위치의 Weight가 0인가? | 실험 후 기록 |
| 출력 비교 | 두 마스킹 방식의 결과가 일치하는가? | 실험 후 기록 |
| FlashAttention | 기존 방식과 메모리 및 연산 과정이 어떻게 다른가? | 분석 후 기록 |

### 5.1 실험 시 주의사항

- Boolean Mask와 Additive Masking은 동일한 조건에서 결과가 같아야 한다.
- 부동소수점 연산 특성상 출력값에 미세한 차이가 발생할 수 있다.
- FlashAttention은 하드웨어, 입력 크기, 프레임워크에 따라 실제 사용되는 커널과 성능이 달라질 수 있다.
- FlashAttention을 사용했다고 가정하지 말고 실제 실행 환경에서 적용 여부를 확인해야 한다.

---

## 6. 결론

이번 발표에서는 Causal Attention의 핵심인 미래 Token 차단 원리를 살펴보고, 이를 구현하는 Additive Masking과 Boolean Masking을 비교한다.

두 방식은 표현 방법에 차이가 있지만 동일한 마스킹 결과를 만들 수 있다.

또한 FlashAttention은 마스킹 규칙을 바꾸는 기술이 아니라, Attention 계산 과정에서 발생하는 메모리 접근을 줄여 효율을 개선하는 기술이다.

**핵심 정리**

1. Causal Attention은 미래 Token의 정보가 현재 Token에 유입되는 것을 방지한다.
2. Additive Masking과 Boolean Masking은 마스킹 규칙을 표현하고 적용하는 방식에 차이가 있다.
3. FlashAttention은 Causal Mask를 유지하면서 Attention 연산의 메모리 효율을 개선한다.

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
| 0:00~0:40 | Causal Attention | 미래 Token을 차단해야 하는 이유 |
| 0:40~1:20 | Causal Mask | 마스킹 행렬과 동작 원리 |
| 1:20~2:40 | 마스킹 방식 비교 | Additive Masking vs Boolean Masking |
| 2:40~3:20 | FlashAttention | 메모리 접근 최적화 |
| 3:20~4:00 | 결과 및 결론 | 방식별 차이와 핵심 정리 |

