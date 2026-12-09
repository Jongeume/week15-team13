# 13팀 - Causal Attention의 마스킹 방식 비교와 FlashAttention을 통한 최적화

- 구조 : `Q, K, V -> Attention Score -> Causal Mask(-∞) -> Softmax -> Value 가중합`
- 결과 : 전체 테스트 84 passed · 미래 Weight = 0 검증 · FlashAttention은 구현하지 않고 분석

> 마스킹 방식은 **무엇을 가릴지**를 정하고, FlashAttention은 **어떻게 계산할지**를 정한다.

**핵심 질문 : 우리 구현은 T×T Score를 모두 계산한 뒤 절반을 버린다. 처음부터 계산하지 않을 수는 없을까?**

---

## 0. 도입 — 이 주제를 고른 이유

```mermaid
flowchart LR
    D1["📖 Day 4~5<br/>Causal Attention 공부<br/>FlashAttention을 알게 됨"] --> D2["✅ Day 8<br/>과제 완료"]
    D2 --> D3["🛠 구현 시도 계획"]
    D3 --> D4["⏰ 시간 관계상<br/>구현은 못 함"]
    D4 --> D5["⭐ 공부한 것 자체가<br/>우리의 차별점"]

    classDef study fill:#dbeafe,stroke:#2563eb,color:#1e3a8a
    classDef done fill:#dcfce7,stroke:#16a34a,color:#14532d
    classDef miss fill:#fef3c7,stroke:#d97706,color:#78350f
    classDef point fill:#ede9fe,stroke:#7c3aed,color:#3b0764
    class D1 study
    class D2 done
    class D3,D4 miss
    class D5 point
```

- 이 발표는 직접 구현한 Day 4~5의 Attention을 기준으로 한다.
- FlashAttention은 구현하지 않았고, "이 방향으로 바꿨다면 무엇이 달라졌을까"를 분석한다.

---

## 1. 전체 흐름

```mermaid
flowchart LR
    X["입력 x<br/>(B, T, d_in)"] --> QKV["Q, K, V<br/>(B, H, T, D)"] --> S["Score<br/>(B, H, T, T)"] --> M["Causal Mask<br/>미래 = -∞"] --> SM["Softmax / √D<br/>Weight (B, H, T, T)"] --> O["Value 가중합<br/>(B, T, d_out)"]
    SM -. "Weight 반환<br/>(검증용)" .-> V["테스트<br/>행 합 = 1 · 미래 = 0"]

    classDef fwd fill:#dbeafe,stroke:#2563eb,color:#1e3a8a
    classDef mask fill:#fef3c7,stroke:#d97706,color:#78350f
    classDef test fill:#dcfce7,stroke:#16a34a,color:#14532d
    class X,QKV,S,SM,O fwd
    class M mask
    class V test
```

- 실선 : Forward · 점선 : 검증을 위한 Weight 반환 · 노란색 : 이 발표의 주제인 Mask
- 우리 코드의 핵심 세 줄 (`src/attention_practice.py`, `src/attention.py`)

```python
mask = self.mask.bool()[:T, :T]                               # context_length × context_length 버퍼를 잘라 씀
attn_scores = attn_scores.masked_fill(mask, float("-inf"))    # True(미래 위치)를 -∞로
attn_weights = torch.softmax(attn_scores / D ** 0.5, dim=-1)  # exp(-∞) = 0
```

### 1.1 Causal Mask — 누가 누구를 볼 수 있나

`[나는, 오늘, 학교에, 간다]` 네 token의 경우

| Query ＼ Key | 나는 | 오늘 | 학교에 | 간다 |
|---|:---:|:---:|:---:|:---:|
| **나는** | 🟩 | ⬛ | ⬛ | ⬛ |
| **오늘** | 🟩 | 🟩 | ⬛ | ⬛ |
| **학교에** | 🟩 | 🟩 | 🟩 | ⬛ |
| **간다** | 🟩 | 🟩 | 🟩 | 🟩 |

🟩 참고 가능　⬛ 차단 (`mask = True`, 미래 위치)

- 미래 Token을 보면 정답을 미리 보는 셈이므로, 대각선 위쪽을 차단한다.
- 대각선(자기 자신)은 가리지 않는다. 그래서 모든 행에 참고할 위치가 최소 하나 남는다.

### 1.2 여기서 출발한 질문 — 버려지는 계산

⬛ 칸도 일단 Score를 **계산한 뒤** 버린다. T가 커질수록 버리는 비율은 50%에 가까워진다.

| T | 전체 칸 | 버려지는 칸 | 버려지는 비율 |
|---:|---:|---:|---|
| 4 | 16 | 6 | `███████░░░░░░░░░░░░░` 37.5% |
| 8 | 64 | 28 | `█████████░░░░░░░░░░░` 43.8% |
| 64 | 4,096 | 2,016 | `██████████░░░░░░░░░░` 49.2% |
| 1,024 | 1,048,576 | 523,776 | `██████████░░░░░░░░░░` 49.95% |

(버려지는 칸 = `T(T-1)/2`, 비율 = `(T-1) / (2T)`)

---

## 2. 방식마다 저장하고 계산하는 것

| 방식 | 표현 (무엇을 저장) | 적용 (언제·어떻게) | 계산하는 Score |
|---|---|---|---|
| 곱셈 후 재정규화 | 0/1 행렬 | Softmax 뒤에 곱하고 행 합으로 다시 나눔 | T×T 전체 |
| Boolean Masking (**우리 구현**) | True/False (`context_length²` 버퍼) | True 위치를 -∞로 채운 뒤 Softmax | T×T 전체 |
| Additive Masking | 0/-∞ 행렬 | Score에 더한 뒤 Softmax | T×T 전체 |
| FlashAttention | Mask 행렬을 저장하지 않음 (위치로 판단) | 블록 단위로 계산, 미래 블록은 건너뜀 | 필요한 블록만 (T×T Score·Weight 전체를 중간 결과로 저장하지 않음) |

- Boolean과 Additive는 서로 다른 알고리즘이 아니다. 우리 구현도 **Boolean으로 표현하고 -∞로 적용**한다.
- PyTorch의 `F.scaled_dot_product_attention`도 Boolean Mask를 Additive Mask 형태로 바꿔 처리할 수 있다.
- `is_causal=True`는 별도의 마스킹 방식이 아니다. PyTorch에 "인과적 마스킹을 적용하라"고 전달하는 옵션이다. 실제 계산은 입력 조건에 따라 FlashAttention, Memory-Efficient Attention, 일반 C++ 구현 중 하나가 선택된다.

---

## 3. 마스킹 방식 비교에서 짚을 것

- 세 방식 모두 결과는 같다 : 미래 Weight = 0
- 차이는 **무엇으로 표현하고(True/False, 0/-∞) 언제 적용하는가(Softmax 전, 후)**
- 짚을 것 세 가지 : -∞를 쓰는 이유 · True의 의미 · 행 전체가 가려지는 경우

```mermaid
flowchart LR
    A["3.1 -∞<br/>왜 0이 아닌가"] --> B["3.2 True의 의미<br/>API마다 반대"] --> C["3.3 nan<br/>행 전체가 가려지면"]

    classDef step fill:#ede9fe,stroke:#7c3aed,color:#3b0764
    class A,B,C step
```

---
### 3.1 -∞ — 값의 처리

**핵심**
- 차단할 위치의 Score를 -∞로 만들면 Softmax 뒤 Weight가 정확히 0이 된다. 0으로 채우면 `exp(0) = 1`이라 Weight가 남는다

| ❌ 흔한 오해 | ✅ 바로잡기 |
|---|---|
| 차단하려면 Softmax 이전에 Score를 0으로 채우면 된다 | `exp(0)=1`이라 확률이 남는다. 차단할 위치는 -∞로 만들어야 한다 |
| -∞는 값을 지우는 것이다 | Softmax를 거쳐야 Weight 0이 된다. 적용 시점이 Softmax 전이다 |

Score `[2.0, 1.5, 3.0, 2.5]`에서 뒤의 두 칸이 미래라고 하고, **Softmax 이전에** 그 위치를 -∞ 또는 0으로 만들면

```text
-∞로 차단   Softmax 결과
  1번째  ████████████░░░░░░░░  0.62
  2번째  ████████░░░░░░░░░░░░  0.38
  3번째  ░░░░░░░░░░░░░░░░░░░░  0.00   ← 정확히 0
  4번째  ░░░░░░░░░░░░░░░░░░░░  0.00

0으로 차단  Softmax 결과
  1번째  ███████████░░░░░░░░░  0.53
  2번째  ██████░░░░░░░░░░░░░░  0.32
  3번째  █░░░░░░░░░░░░░░░░░░░  0.07   ← 미래로 정보가 샘
  4번째  █░░░░░░░░░░░░░░░░░░░  0.07   ← 미래로 정보가 샘
```

**Attention에서 역할**
- 미래 Token의 정보가 현재 Token으로 들어오지 못하게 한다 → `test_future_weights_are_zero`, `test_changing_future_does_not_change_past`

---
### 3.2 True의 의미 — Boolean Mask의 함정

**핵심**
- 같은 Boolean Mask를 넘겨도 **True의 의미가 반대**다. Shape가 맞아서 오류 없이 정반대로 동작한다

| 사용처 | `True`의 의미 | 이 mask가 만드는 결과 |
|---|---|---|
| 우리 구현 (`masked_fill`) | **가린다** | 🟩 과거만 참고 (정상) |
| PyTorch `F.scaled_dot_product_attention`의 `attn_mask` | **참고한다** | ⬛ 과거를 가리고 미래만 참고 (정반대) |

| ❌ 흔한 오해 | ✅ 바로잡기 |
|---|---|
| Boolean Mask는 어디서나 True = 가린다 | API마다 반대. 문서를 확인하고 **값으로 검증**한다 |
| Shape가 맞으면 맞게 쓴 것이다 | 오류 없이 반대로 동작할 수 있다. Weight 값 검증이 필요하다 |

---
### 3.3 nan — 행 전체가 가려지면

**핵심**
- 한 행이 전부 -∞이면 Softmax 분모가 0이 되어 `nan`이 나온다. Causal Mask만 쓰면 대각선이 남아 생기지 않는다

| ❌ 흔한 오해 | ✅ 바로잡기 |
|---|---|
| -∞를 쓰면 항상 안전하다 | Padding Mask를 더하는 경우(예: 왼쪽 Padding)에는 한 행이 전부 -∞가 될 수 있다 |
| 대각선은 가려도 된다 | 자기 자신은 참고해야 한다. 가리면 첫 행이 전부 -∞가 된다 |

---

## 4. FlashAttention — 계산하지 않는 방향

### 4.1 병목은 연산이 아니라 메모리 이동

기존 Attention은 T×T Score와 Weight를 GPU 메모리(HBM)에 썼다가 다시 읽는다. 이 읽고 쓰는 비용이 크다.

```mermaid
flowchart TB
    subgraph A["기존 Attention (우리 구현)"]
        A1["T×T Score 전체 계산"]
        A2["T×T 행렬을 메모리(HBM)에 저장"]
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

T×T Score를 저장하는 데 필요한 메모리 (계산 예시 : fp16, 헤드 1개, 배치 1개)

| T | Score 행렬 크기 | 필요한 메모리 | 1,024 대비 |
|---:|---|---:|---:|
| 1,024 | 1,024² | 2 MiB | 1배 |
| 4,096 | 4,096² | 32 MiB | **16배** |
| 16,384 | 16,384² | 512 MiB | **256배** |

T가 4배가 되면 메모리는 16배가 된다. 여기에 헤드 수와 배치 크기가 곱해진다.

- **Online Softmax** : 블록을 하나씩 볼 때마다 최댓값과 합을 갱신하며 이어서 계산한다. 그래서 전체 행을 한 번에 펼치지 않아도 같은 결과가 나온다.
- FlashAttention은 Attention의 수학적 결과를 근사하지 않는 **Exact Attention** 알고리즘이다. 다만 부동소수점 연산 순서와 정밀도 차이로 실제 출력에는 미세한 오차가 생길 수 있다.

### 4.2 Causal과 만나면 — 지우지 않고 건너뛴다

블록 4×4로 나눈 Causal Attention (개념도. 실제 블록 크기와 처리 방식은 커널 구현에 따라 다르다)

| Query 블록 ＼ Key 블록 | 1 | 2 | 3 | 4 |
|---|:---:|:---:|:---:|:---:|
| **1** | 🟨 | ⬜ | ⬜ | ⬜ |
| **2** | 🟩 | 🟨 | ⬜ | ⬜ |
| **3** | 🟩 | 🟩 | 🟨 | ⬜ |
| **4** | 🟩 | 🟩 | 🟩 | 🟨 |

🟩 전부 계산 (Mask 불필요)　🟨 계산 + 대각선 Mask 적용　⬜ **건너뜀 (계산하지 않음)**

- 우리 구현 : 16블록을 모두 계산한 뒤 위쪽 6블록을 -∞로 지운다.
- Causal FlashAttention : 미래에 해당하는 블록(⬜)은 **건너뛰고**, 대각선에 걸친 블록(🟨)은 **블록 안에서** Causal Mask를 적용한다.
- 즉 Mask가 "값을 지우는 연산"에서 **"계산을 생략하는 규칙"** 이 되고, 일부 위치에서만 값을 지운다.

| 비교 | 명시적 마스킹 | FlashAttention |
|---|---|---|
| 계산 | T×T Score 전체 | 블록 단위 |
| 미래 위치 | Mask로 **제거** | 해당 블록은 **건너뜀** |
| 비유 | 다 쓴 뒤 지우개로 지움 | 처음부터 쓰지 않음 |
| T×T Score·Weight 저장 | 중간 결과로 HBM에 저장 | 저장하지 않음 |
| 전체 Attention Weight 출력 | ✅ 가능 | ❌ 전체 행렬을 출력하지 않음 (기본 API) |

---

## 5. 우리 코드에 적용했다면 — Trade-off

PyTorch에서는 Day 4 함수 자리를 다음 한 줄로 바꿀 수 있다.

```python
context_vec = F.scaled_dot_product_attention(queries, keys, values, is_causal=True)
```

이 줄은 FlashAttention을 **직접 호출하는 것이 아니다.** GPU, dtype, 입력 크기 같은 조건이 맞을 때 PyTorch가 FlashAttention 커널을 선택할 수 있을 뿐이다.

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 600}}}%%
flowchart LR
    subgraph A["① 명시적 Mask (우리 구현)"]
        direction TB
        A1["✅ Weight를 직접 확인"]
        A2["✅ 행 합·미래 Weight 검사"]
        A3["❌ T×T 중간 행렬 부담"]
    end
    subgraph B["② FlashAttention"]
        direction TB
        B1["✅ 속도·중간 메모리 절감"]
        B2["✅ 출력 기준 검증 가능"]
        B3["❌ Weight를 직접 볼 수 없음"]
    end
    A <-- "출력(Context Vector)을 allclose로 비교" --> B

    classDef explicit fill:#fef3c7,stroke:#d97706,color:#78350f
    classDef flash fill:#dcfce7,stroke:#16a34a,color:#14532d
    class A1,A2,A3 explicit
    class B1,B2,B3 flash
```

- 학습·디버깅처럼 Weight가 필요하면 ①, 같은 출력임을 확인한 뒤 긴 입력의 속도·메모리가 중요하면 ②를 쓴다.

우리 과제에서 그대로 바꿀 수 없는 이유

- 우리 테스트는 `return_attention_weights=True`로 Weight를 받아 **행 합 = 1, 미래 Weight = 0, 대각선은 가리지 않음**을 직접 확인한다.
- FlashAttention은 전체 Weight 행렬을 출력하지 않으므로, **Weight를 직접 검사하는 테스트**(행 합 = 1, 미래 Weight = 0)는 어렵다.
- 대신 **출력(Context Vector)을 기준으로 한 검증**은 그대로 쓸 수 있다. 예를 들어 `test_changing_future_does_not_change_past`처럼 미래 Token을 바꿔도 과거 출력이 같은지, 그리고 명시적 Mask 구현의 출력과 `torch.allclose`로 같은지 비교한다.

**제안하는 방향** : Weight가 필요한 학습·디버깅 단계는 명시적 Mask를 쓰고, 같은 입력에서 두 방식의 출력이 같은지 비교한 뒤 FlashAttention으로 교체한다.

### 결론

1. Causal Attention은 미래 Token의 정보가 현재 Token에 들어오는 것을 막는다.
2. 곱셈·Boolean·Additive 방식은 표현과 적용 시점(Softmax 전·후)만 다를 뿐 같은 결과를 만들고, 모두 T×T Score를 전부 만든 뒤 미래를 처리한다.
3. FlashAttention은 마스킹 방식이 아니라 커널 최적화다. Mask 규칙은 그대로 두고 계산 순서를 바꿔, **지울 계산과 메모리 이동을 처음부터 줄인다.**
4. 대신 Attention Weight를 직접 볼 수 없으므로, **Weight 기반 검증을 출력 기반 검증으로 바꿔야 하는 trade-off**가 생긴다.

---

## 6. 검증 결과

| 검증 | 결과 |
| --- | --- |
| 전체 테스트 | ✅ 84 passed |
| Day 4 `scaled_dot_product_attention` | ✅ `tests/test_attention_practice.py` 10 passed |
| Day 5 `MultiHeadAttention` | ✅ `tests/test_attention.py` 12 passed |
| 미래 차단 | ✅ `test_future_weights_are_zero` · `test_changing_future_does_not_change_past` |
| Additive Masking과 출력 비교 | ⬜ 미실험 |
| FlashAttention(`is_causal=True`)과 출력 비교 | ⬜ 미실험 |
| 속도·메모리 | ⬜ 미실험 (GPU 필요) |

### 6.1 실험한다면 주의할 점

- 실행 환경이 CPU 버전 PyTorch라 GPU용 FlashAttention 커널의 효과는 측정할 수 없다.
- `scaled_dot_product_attention`을 불렀다고 FlashAttention이 쓰였다고 가정하면 안 된다. 하드웨어·dtype·입력 크기에 따라 다른 커널이 선택된다.
- 부동소수점 특성상 출력값에 미세한 차이가 생길 수 있으므로 `torch.allclose`로 비교한다.
- 성능 수치를 인용할 때는 논문의 값임을 밝힌다.

---

## 7. 문서

- [REPORT.md](REPORT.md) : 판단 근거 · 검증 · 오류와 해결
- [docs/learning-log/](docs/learning-log/) : 사람별 하루 학습 기록
- [HINTS.md](HINTS.md) : 구현 힌트

---

## 8. 빠른 시작

```bash
pip install -r requirements.txt
python download_data.py

pytest tests/ -v
python tools/selfcheck.py --day 1
```

모든 명령은 프로젝트 루트(`README.md`가 있는 폴더)에서 실행합니다.
Windows에서 `selfcheck.py`가 한글 출력으로 종료되면 `PYTHONUTF8=1`을 설정하고 실행합니다.

```powershell
$env:PYTHONUTF8 = 1
python tools/selfcheck.py --day 4
```

`python download_data.py`가 NSMC 데이터를 `data/`에 저장합니다.

---

## 9. 과제 안내

NumPy가 아니라 PyTorch로 작은 GPT를 처음부터 직접 만드는 과제입니다. 이 발표는 그중 Day 4~5(Attention)를 출발점으로 합니다.

```text
byte-level BPE -> Dataset/Embedding -> Attention -> TransformerBlock -> GPTModel -> 감성 분류
```

### 9.1 직접 구현하는 범위

| Day | 파일 | 구현 대상 |
| ---: | --- | --- |
| 1 | - | 구현 없음 (개념, 환경, 데이터 준비) |
| 2 | `src/bpe.py` | `get_pair_counts`, `merge_pair`, `BPETokenizer.train` 병합 루프 |
| 3 | `src/dataset.py` | `GPTDatasetV1.__init__` 슬라이딩 윈도 |
| 4 | `src/attention_practice.py` | `scaled_dot_product_attention` |
| 5 | `src/attention.py` | `MultiHeadAttention.forward` |
| 6 | `src/model.py` | `LayerNorm.forward`, `FeedForward.layers`, `TransformerBlock.forward` |
| 7 | `src/model.py`, `src/train.py` | `GPTModel.forward`, `generate_text_simple`, `calc_loss_batch` |
| 8 | `src/finetune.py` | `prepare_for_classification`, `last_token_logits` |

### 9.2 완료 기준

```bash
python tools/selfcheck.py --all
```

- 전체 테스트 통과
- 핵심 계산을 코드 없이 수식과 shape으로 설명
- 감성 분류 정확도 임계값은 없음

---

## 10. 참고 자료

- [Attention Is All You Need](https://arxiv.org/abs/1706.03762)
- [FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness](https://arxiv.org/abs/2205.14135)
- [FlashAttention-2](https://arxiv.org/abs/2307.08691)
- [PyTorch Scaled Dot Product Attention](https://pytorch.org/docs/stable/generated/torch.nn.functional.scaled_dot_product_attention.html)

---

## 11. 발표 구성 (4분)

| 시간 | 길이 | 내용 | 핵심 |
|---|---|---|---|
| 0:00~0:25 | `██` | 도입 | Day 4~5에서 알게 됨, 구현은 못 했지만 공부 자체가 차별점 |
| 0:25~1:00 | `███` | 1장 우리가 만든 Causal Attention | -∞ Mask 세 줄, "절반을 계산하고 버린다" |
| 1:00~1:45 | `████` | 2~3장 마스킹 방식 비교 | 세 방식은 표현·적용만 다름, -∞를 쓰는 이유 (nan·True 함정은 질문 대응) |
| 1:45~2:50 | `██████` | 4장 FlashAttention | 메모리 이동이 병목, 블록 계산, 대각선 위 블록 건너뛰기 |
| 2:50~3:30 | `████` | 5장 우리 코드에 적용했다면 | Weight 직접 검증 vs 출력 기반 검증, 속도·메모리 Trade-off |
| 3:30~4:00 | `███` | 결론 | 지우는 Mask에서 건너뛰는 계산으로 |
