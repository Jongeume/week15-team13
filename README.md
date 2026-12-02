# LLM 추론 최적화: KV Cache의 내부 동작과 성능 분석

## 1. 개요

대규모 언어 모델(LLM)은 Autoregressive 방식으로 다음 Token을 하나씩 생성합니다.

이 과정에서 Transformer는 이전 Token들의 정보를 활용해 새로운 Token을 예측합니다. 하지만 새로운 Token을 생성할 때마다 이전 Token의 Key와 Value를 반복해서 계산하면 불필요한 연산이 발생합니다.

본 발표에서는 이러한 문제를 해결하는 **KV Cache(Key-Value Cache)의 내부 동작 원리와 성능 최적화 효과**를 분석합니다.

단순히 캐싱을 적용하는 것에서 끝나지 않고, Attention 계산 과정에서 어떤 연산을 재사용할 수 있는지, 캐시가 메모리를 얼마나 사용하는지, 입력 길이에 따라 성능 차이가 어떻게 달라지는지를 살펴봅니다.

### 학습 및 분석 목표

- Autoregressive 추론의 Prefill과 Decoding 과정 이해
- Self-Attention에서 Query, Key, Value가 생성되는 과정 분석
- KV Cache의 저장 및 재사용 원리 이해
- KV Cache 적용 전후의 연산량과 메모리 사용량 비교
- Context Length에 따른 추론 성능 변화 분석

---

## 2. 문제 제기: Autoregressive 추론의 중복 연산

### 2.1 Autoregressive 생성 과정

LLM은 이전까지 생성된 Token을 바탕으로 다음 Token을 예측합니다.

**[그림 1] Autoregressive Token 생성 과정**

```mermaid
flowchart TD
    A["입력: I like"] --> B["다음 Token 예측"]
    B --> C["I like AI"]
    C --> D["다음 Token 예측"]
    D --> E["I like AI models"]
    E --> F["다음 Token 예측"]
    F --> G["I like AI models."]
```

생성 단계가 반복될수록 모델이 참고해야 하는 이전 문맥의 길이도 증가합니다.

### 2.2 반복 계산 문제

KV Cache가 없다면 이전 Token들의 Key와 Value 표현을 다음 생성 단계에서도 다시 계산하게 됩니다.

**[그림 2] KV Cache 미사용 시 반복 계산**

```mermaid
flowchart TD
    A["1번째 생성"] --> B["Token 1의 K, V 계산"]
    B --> C["2번째 생성"]
    C --> D["Token 1, 2의 K, V 재계산"]
    D --> E["3번째 생성"]
    E --> F["Token 1, 2, 3의 K, V 재계산"]
    F --> G["4번째 생성"]
    G --> H["Token 1, 2, 3, 4의 K, V 재계산"]
```

이러한 방식은 이전 단계에서 이미 계산한 결과를 반복해서 생성한다는 문제가 있습니다.

### 핵심 질문

- 이전 Token의 Key와 Value는 왜 다시 계산하지 않아도 되는가?
- KV Cache는 Attention의 어떤 연산 결과를 저장하는가?
- 캐시를 적용하면 연산량과 메모리 사용량은 어떻게 달라지는가?
- 긴 문장을 생성할수록 KV Cache의 효과가 커지는가?

---

## 3. Transformer Attention의 내부 계산

### 3.1 Query, Key, Value 생성

Self-Attention은 입력 표현을 Query, Key, Value 세 가지 벡터로 변환합니다.

\[
Q=XW_Q,\quad K=XW_K,\quad V=XW_V
\]

- Query: 현재 Token이 참고하려는 정보
- Key: 각 Token이 가지고 있는 정보의 특징
- Value: Attention을 통해 전달할 실제 정보

**[그림 3] Query, Key, Value 생성 구조**

```mermaid
flowchart TD
    A["입력 표현 X"] --> B["Query Projection"]
    A --> C["Key Projection"]
    A --> D["Value Projection"]
    B --> E["Q"]
    C --> F["K"]
    D --> G["V"]
    E --> H["Attention"]
    F --> H
    G --> H
    H --> I["Attention Output"]
```

### 3.2 Scaled Dot-Product Attention

Attention은 Query와 Key의 유사도를 계산하고, 그 결과를 이용해 Value를 가중합합니다.

\[
Attention(Q,K,V)=
softmax\left(\frac{QK^T}{\sqrt{d_k}}\right)V
\]

여기서 \(d_k\)는 Key 벡터의 차원입니다.

계산 과정은 다음과 같습니다.

1. Query와 Key의 내적을 계산합니다.
2. Key 차원의 제곱근으로 나누어 Scaling합니다.
3. Softmax를 적용하여 Attention Weight를 계산합니다.
4. Attention Weight와 Value를 곱해 결과를 생성합니다.

### 3.3 Causal Attention과 KV 재사용

GPT는 미래 Token을 참조하지 못하도록 Causal Mask를 사용합니다.

따라서 이미 처리한 과거 Token의 Key와 Value는 새로운 Token이 생성되더라도 다시 계산할 필요가 없습니다.

이러한 특성이 KV Cache를 사용할 수 있는 근거입니다.

---

## 4. KV Cache의 내부 동작 원리

### 4.1 KV Cache의 구조

KV Cache는 각 Transformer Layer에서 계산된 과거 Token의 Key와 Value를 저장합니다.

현재 시점의 과거 캐시를 \(K_{past}\), \(V_{past}\)라고 하면 새로운 Token의 Key와 Value를 추가합니다.

\[
K_{cache}=concat(K_{past},k_t)
\]

\[
V_{cache}=concat(V_{past},v_t)
\]

이후 Attention은 새 Query와 캐시에 저장된 Key, Value를 사용합니다.

\[
Attention(q_t,K_{cache},V_{cache})
\]

### 4.2 KV Cache 적용 과정

**[그림 4] KV Cache의 데이터 흐름**

```mermaid
flowchart TD
    A["Prompt 입력"] --> B["Prefill"]
    B --> C["전체 입력의 K, V 계산"]
    C --> D["KV Cache 저장"]
    D --> E["새로운 Token 입력"]
    E --> F["새 Token의 Q, K, V 계산"]
    F --> G["기존 Cache에 K, V 추가"]
    G --> H["새 Query와 전체 Cache로 Attention 계산"]
    H --> I["다음 Token 생성"]
    I --> E
```

핵심은 과거 Token의 Key와 Value Projection 결과를 재사용한다는 것입니다.

새로운 Token에 대해서는 Q, K, V를 계산하지만, 이전 Token의 K와 V는 다시 Projection하지 않습니다.

### 4.3 Prefill과 Decoding

LLM 추론은 크게 두 단계로 나눌 수 있습니다.

**[그림 5] Prefill과 Decoding 비교**

```mermaid
flowchart TD
    A["Prompt 입력"] --> B["Prefill 단계"]
    B --> C["전체 Prompt 병렬 처리"]
    C --> D["초기 KV Cache 생성"]
    D --> E["Decoding 단계"]
    E --> F["새 Token의 K, V 계산"]
    F --> G["KV Cache 업데이트"]
    G --> H["Attention 및 다음 Token 예측"]
    H --> E
```

| 구분 | Prefill | Decoding |
|---|---|---|
| 입력 | 전체 Prompt | 새로 생성할 Token |
| 처리 방식 | 여러 Token 병렬 처리 | Token 순차 생성 |
| 주요 작업 | 초기 K, V 계산 및 캐시 생성 | 기존 Cache 재사용 |
| 특징 | 초기 입력 처리 | 반복적인 다음 Token 예측 |

---

## 5. 연산량 및 메모리 사용량 분석

### 5.1 KV Cache 적용 전후의 연산 차이

KV Cache가 없다면 생성 단계마다 과거 Token의 Key와 Value Projection을 반복 계산합니다.

KV Cache를 사용하면 과거 Token의 K, V Projection을 재사용하고 새로운 Token에 대해서만 계산합니다.

| 구분 | KV Cache 미사용 | KV Cache 사용 |
|---|---|---|
| 과거 K, V Projection | 반복 계산 | 재사용 |
| 현재 Token K, V | 계산 | 계산 |
| Attention 대상 | 전체 문맥 | 전체 캐시 |
| 메모리 사용량 | 상대적으로 적음 | 캐시 저장 공간 필요 |
| 중복 Projection 연산 | 발생 | 감소 |

주의할 점은 KV Cache를 사용해도 Attention 자체가 없어지는 것은 아니라는 것입니다. 새 Query는 여전히 과거 전체 Key와 Value를 참고합니다.

### 5.2 연산량의 차이

Prompt 길이를 \(P\), 생성 Token 수를 \(G\)라고 가정합니다.

KV Cache를 사용하지 않을 때 과거 Token의 K, V Projection을 반복 계산하는 양은 다음과 같이 증가합니다.

\[
P+(P+1)+\cdots+(P+G-1)
\]

이를 정리하면 다음과 같습니다.

\[
GP+\frac{G(G-1)}{2}
\]

KV Cache를 사용하면 과거 Token의 K, V Projection은 재사용하고 새로운 Token의 Projection만 계산합니다.

\[
P+G
\]

위 식은 Token별 Projection 작업량을 단순화한 비교입니다. 전체 Transformer 연산량이나 Attention 연산량 자체를 의미하지는 않습니다.

### 5.3 KV Cache 메모리 계산

KV Cache는 Token이 생성될수록 저장 공간이 증가합니다.

다음과 같은 변수를 사용합니다.

- \(B\): Batch Size
- \(L\): Transformer Layer 수
- \(H_{kv}\): Key/Value Head 수
- \(D_h\): Head Dimension
- \(T\): 현재까지 처리한 Token 수
- \(S\): 데이터 타입의 Byte 크기

KV Cache 메모리 사용량은 다음과 같이 계산할 수 있습니다.

\[
M=2 \times B \times L \times H_{kv}
\times T \times D_h \times S
\]

앞의 2는 Key와 Value 두 종류를 저장하기 때문에 사용합니다.

**[그림 6] Context Length에 따른 KV Cache 메모리 증가**

```mermaid
xychart-beta
    title "KV Cache Memory Growth"
    x-axis "Context Length" [128, 256, 512, 1024]
    y-axis "Relative Memory" 0 --> 1024
    line [128, 256, 512, 1024]
```

위 그래프는 다른 조건을 동일하게 유지했을 때 Context Length에 비례하여 캐시 메모리가 증가하는 이론적 관계를 나타냅니다. 실제 측정 결과가 아닙니다.

메모리 사용량은 다음 요인에 영향을 받습니다.

- Batch Size 증가
- Layer 수 증가
- KV Head 수 증가
- Context Length 증가
- 데이터 타입의 Byte 크기 증가

---

## 6. 실험 및 성능 검증

### 6.1 실험 목적

KV Cache 적용 여부에 따라 추론 속도와 메모리 사용량이 어떻게 달라지는지 측정합니다.

### 6.2 실험 조건

| 항목 | 실험 조건 |
|---|---|
| 모델 | 동일한 GPT 모델 |
| 모델 가중치 | 동일한 Checkpoint |
| 입력 데이터 | 동일한 Prompt |
| 생성 Token 수 | 동일하게 설정 |
| Batch Size | 동일하게 설정 |
| 비교 방식 | KV Cache 사용 / 미사용 |
| 측정 항목 | 추론 시간, Token 생성 속도, 메모리 사용량 |

실험에서는 Cache 적용 여부 외의 조건을 동일하게 유지해야 합니다.

### 6.3 측정 지표

**① Total Generation Time**

전체 Token을 생성하는 데 걸린 시간입니다.

**② Time to First Token(TTFT)**

Prompt 입력 후 첫 번째 Token이 생성될 때까지 걸리는 시간입니다.

**③ Inter-Token Latency(ITL)**

연속된 Token 사이의 생성 지연 시간입니다.

**④ Tokens Per Second(TPS)**

초당 생성한 Token 수입니다.

**⑤ Peak Memory Usage**

추론 중 사용한 최대 메모리입니다.

### 6.4 Context Length에 따른 비교

Prompt 길이를 다르게 설정하고 KV Cache 적용 전후의 성능을 비교합니다.

| Prompt 길이 | Cache 미사용 시간 | Cache 사용 시간 | Cache 미사용 메모리 | Cache 사용 메모리 |
|---|---:|---:|---:|---:|
| 128 | 측정값 | 측정값 | 측정값 | 측정값 |
| 256 | 측정값 | 측정값 | 측정값 | 측정값 |
| 512 | 측정값 | 측정값 | 측정값 | 측정값 |
| 1024 | 측정값 | 측정값 | 측정값 | 측정값 |

실제 실험 환경에서 지원하는 최대 입력 길이에 맞춰 조정합니다.

### 6.5 결과 분석

실험 결과를 바탕으로 다음 내용을 분석합니다.

- Prompt 길이가 증가할수록 KV Cache의 성능 차이는 어떻게 달라지는가?
- KV Cache를 사용하면 메모리 사용량은 얼마나 증가하는가?
- 생성 속도 개선과 메모리 사용량 증가 사이에는 어떤 관계가 있는가?
- 짧은 입력과 긴 입력에서 Cache의 효율성은 동일한가?

**[그림 7] 실험 결과 그래프 삽입 위치**

실제 측정이 끝난 뒤 다음 그래프를 추가합니다.

- Context Length별 추론 시간 비교
- Context Length별 Peak Memory 비교
- Cache 적용 전후의 Tokens Per Second 비교

---

## 7. KV Cache의 한계와 개선 방향

### 7.1 메모리 사용량 증가

KV Cache는 과거 Token의 K, V를 계속 저장하므로 문맥이 길어질수록 메모리 사용량이 증가합니다.

특히 Batch Size와 Layer 수가 큰 모델에서는 캐시가 메모리 병목이 될 수 있습니다.

### 7.2 Cache Offloading

KV Cache의 일부를 GPU가 아닌 CPU 메모리에 저장하는 방식입니다.

GPU 메모리 부족 문제를 완화할 수 있지만 CPU와 GPU 사이의 데이터 이동 비용이 발생합니다.

### 7.3 Multi-Query Attention(MQA)

여러 Query Head가 하나의 Key Head와 Value Head를 공유하도록 설계하는 방식입니다.

KV Head 수를 줄여 캐시 메모리 사용량을 감소시킬 수 있습니다.

### 7.4 Grouped-Query Attention(GQA)

Query Head를 여러 그룹으로 나누고 각 그룹이 Key와 Value Head를 공유하도록 구성합니다.

MHA와 MQA 사이의 구조를 통해 추론 효율성과 모델 표현력을 절충할 수 있습니다.

---

## 8. 결론

KV Cache는 Autoregressive 추론 과정에서 반복적으로 발생하는 과거 Key와 Value Projection 연산을 줄이기 위한 최적화 기법입니다.

Causal Attention의 특성을 이용해 이미 계산된 과거 K, V를 저장하고 재사용함으로써 불필요한 계산을 줄입니다.

그러나 캐시를 저장하기 위한 추가 메모리가 필요하며, 문맥 길이와 Batch Size가 증가할수록 메모리 부담도 커집니다.

따라서 LLM 추론 최적화에서는 단순히 연산량을 줄이는 것뿐 아니라 메모리 사용량, 데이터 이동, 생성 지연 시간까지 함께 고려해야 합니다.

**핵심 결론: KV Cache는 연산 재사용을 통해 Autoregressive 추론을 최적화하지만, 성능 개선은 메모리 비용과 함께 평가해야 합니다.**

---

## 9. 참고 자료

- [Attention Is All You Need](https://arxiv.org/abs/1706.03762)
- [Hugging Face - How KV Cache Works](https://huggingface.co/docs/transformers/main/cache_explanation)
- [Hugging Face - KV Cache Strategies](https://huggingface.co/docs/transformers/en/kv_cache)
- [GQA: Training Generalized Multi-Query Transformer Models](https://arxiv.org/abs/2305.13245)
