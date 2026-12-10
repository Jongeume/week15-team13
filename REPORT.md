# REPORT — mini GPT LLM 구현

코드를 길게 복사하지 말고, 구현할 때 판단한 내용과 검증 근거를 작성합니다.

## 0. 반·팀원

| 반   | 팀명  | 팀원               |
| --- | --- | ---------------- |
| 301 | 13팀 | 조은아 (`EUNAH`)    |
| 301 | 13팀 | 윤종휘 (`jongeume`) |

**구현·리뷰 방식**

- 두 사람이 각자 브랜치에서 Day 2~8 TODO 를 모두 따로 구현하고 테스트했다.
- 제출 코드는 조은아 브랜치이다.
- `EUNAH → dev → main` 순서로 PR 을 거쳐 합쳤다 (#10, #11).
- 학습 로그는 사람별 파일로 남겼다 (`docs/learning-log/`).

---

## 1. 전체 흐름

text -> token -> Dataset -> attention -> GPT -> loss·classification이 어떻게 연결되는지 설명합니다.
대표 tensor 상태는 `python tools/selfcheck.py --day 7 --trace`로 확인할 수 있습니다.

```text
text
-> UTF-8 bytes / BPE token IDs
-> next-token Dataset (input, target)        (B, T) / (B, T)
-> tok_emb + pos_emb                         (B, T, C)
-> causal multi-head self-attention          (B, H, T, T) -> (B, T, C)
-> TransformerBlock x N                      (B, T, C)
-> final_norm -> out_head                    (B, T, V)
-> cross entropy loss / 다음 token 생성
-> out_head 교체 -> 마지막 non-pad 위치 logits (B, 2)
```

### ① text → token

- 문장을 UTF-8 byte 로 바꾼다. byte 값 + 4 가 ID 4~259 이다.
- 자주 붙는 쌍을 병합한 token (ID 260~) 으로 길이를 줄인다.
- byte 단위라 모르는 글자 (UNK) 가 없다.

### ② token → Dataset

- token ID 열을 길이 T 윈도로 자른다.
- 한 칸 민 열을 target 으로 쓴다. 위치 t 의 정답은 t+1 번째 token 이다.
- 레이블 없이 원문만으로 정답이 생긴다.

### ③ Dataset → 벡터

- `tok_emb` 가 token ID 로 (V, C) 표의 행을 조회한다.
- `pos_emb` 가 위치 0~T−1 의 벡터를 브로드캐스팅으로 더한다.
- attention 은 순서를 모르므로 위치 벡터가 필요하다.

### ④ attention

- token 마다 Q · K 내적으로 다른 token 을 얼마나 참고할지 점수를 낸다.
- causal mask 로 미래를 가린 뒤 softmax 가중합을 한다.
- head H 개가 C = H × D 를 나눠 서로 다른 관계를 본다.

### ⑤ TransformerBlock × N

- `x + att(norm1(x))` → `x + ff(norm2(x))` 순서로 계산한다.
- attention 은 token 사이 정보를 섞고, FFN 은 token 마다 따로 가공한다.
- shape (B, T, C) 가 그대로라 N 번 쌓을 수 있다.

### ⑥ GPT → loss · 생성

- `final_norm` 뒤 `out_head` 가 위치마다 vocab V 개 점수 (logits) 를 낸다.
- 학습 : (B·T, V) 와 (B·T,) 로 펼쳐 cross entropy 를 계산한다.
- 생성 : 마지막 위치의 argmax 를 이어 붙인다.

### ⑦ classification

- 같은 backbone 에서 `out_head` 만 `Linear(C, 2)` 로 바꾼다.
- causal 이라 문장 전체를 본 유일한 위치는 **마지막 non-pad token** 이다.
- 그 위치의 (B, 2) 로 리뷰 감성을 고른다.

---

## 2. 핵심 구현

판단한 지점과 틀리기 쉬운 부분을 씁니다.

### 2.1 BPE (`get_pair_counts`, `merge_pair`, `train`)

**`get_pair_counts`**

- `zip(ids, ids[1:])` 로 인접 쌍을 만든다.
- `counts[pair] = counts.get(pair, 0) + 1` 로 **dict 에 저장**한다.
- 계산만 하고 대입하지 않으면 `{}` 가 나온다.

**`merge_pair`**

- 왼쪽부터 쌍을 찾으면 new_id 를 넣고 2칸 건너뛴다.
- 겹쳐서 병합하지 않는다. `[5, 5, 5]` 의 (5, 5) 빈도는 2 지만 병합은 1번 → `[99, 5]`

**`train` 병합 루프**

- 최다 빈도 쌍을 고르고, 동률이면 ID 가 작은 쌍을 고른다 (`key=(빈도, -p[0], -p[1])`). 테스트가 기대하는 merge 순서를 맞추기 위해서이다.
- 멈추는 조건 : 쌍이 없음 · 최다 빈도 < 2 · vocab 목표 크기 도달. 빈도 2 는 병합한다.
- `merge_pair` 는 새 리스트를 **반환**하므로 `ids` 에 다시 대입한다.
- 새 token 의 bytes 는 두 token 의 bytes 를 이어 붙인 것이다.
- decode 때 bytes 를 모두 이어 붙인 뒤 마지막에 한 번 UTF-8 로 풀기 때문에 3 byte 한글도 복원된다.

### 2.2 Dataset (`GPTDatasetV1`)·Embedding

**슬라이딩 윈도**

- 시작 위치는 `range(0, len(token_ids) - max_length, stride)` 이다. 마지막 target 한 칸이 남는 데까지만 돈다.
- input = `[i : i+max_length]`, target = `[i+1 : i+max_length+1]`
- `stride < max_length` 면 샘플이 늘고 윈도끼리 겹친다. 노트북은 `stride = context_length` 로 겹치지 않게 썼다.

**학습과 생성의 차이**

- 학습은 원본의 실제 다음 token 을 정답으로 쓴다 (teacher forcing).
- 예측한 token 을 입력에 붙이는 것은 생성 때뿐이다.

**Embedding (`GPTModel.forward` 에서)**

- 위치 인덱스는 `torch.arange(T, device=in_idx.device)` 로 만든다.
- T 는 입력 길이이다. context_length 가 아니다.
- device 는 입력과 같아야 한다.

### 2.3 Attention (single-head, causal multi-head)

**`scaled_dot_product_attention`**

- `keys.transpose(-2, -1)` 로 마지막 두 축만 전치한다. `keys.T` 는 다차원에서 모든 축을 뒤집는다.
- 뒤에서부터 축을 지정해야 (B, H, T, D) 입력에도 그대로 쓸 수 있다.
- `masked_fill(mask, -inf)` 는 새 텐서를 **반환**한다 → `attn_scores` 에 다시 대입한다.
- 0 으로 채우면 `exp(0) = 1` 이라 미래 정보가 샌다.
- `sqrt(D)` 의 D 는 head 하나의 차원 (`queries.shape[-1]`) 이다. 임베딩 차원이 아니다.
- dropout 은 가중합에 쓰는 weight 에만 적용한다. 반환하는 `attn_weights` 는 dropout 전 값이다.
- 조건부 표현식은 괄호로 묶는다. `a if c else b @ v` 는 `@` 가 `b` 에만 붙는다.

**`MultiHeadAttention.forward`**

- `view(B, T, H, D).transpose(1, 2)` 로 (B, H, T, D) 로 나눈다.
- `@` 가 앞 축 (B, H) 을 배치로 보기 때문에 Day 4 함수를 head 반복 없이 한 번에 쓴다.
- mask 버퍼는 `self.mask.bool()[:T, :T]` 를 **지역 변수**에 담는다. 버퍼 자체를 바꾸지 않는다.
- 결합은 `transpose(1, 2).contiguous().view(B, T, d_out)` → `out_proj` 이다.
- transpose 뒤에는 메모리가 연속이 아니라서 `view` 전에 `contiguous()` 가 필요하다.

### 2.4 Block·GPT (LayerNorm, FeedForward, TransformerBlock, GPTModel, `calc_loss_batch`, generation)

**`LayerNorm`**

- 마지막 축 (token 하나의 C 개 값) 의 평균과 **편향 분산** (`unbiased=False`) 으로 정규화한다.
- 그 뒤 `scale`, `shift` 를 적용한다.
- batch 가 아니라 token 마다 값 크기를 맞춘다.

**`FeedForward`**

- `Linear(C, 4C) → GELU → Linear(4C, C)` 이다.
- `nn.Sequential` 이 등록된 모듈을 순서대로 호출한다.

**`TransformerBlock`**

- pre-LN 구조이다. `shortcut = x` 를 보관하고 `norm → att/ff → drop_shortcut` 뒤에 더한다.
- 실행 때는 모듈에 **앞 결과 텐서를 넘겨야** 한다. `self.att()` 처럼 입력 없이 부르면 오류가 난다.
- 원소끼리 더하기라 입력과 출력의 shape 가 같아야 한다.

**`GPTModel.forward`**

- `tok_emb + pos_emb → drop_emb → trf_blocks → final_norm → out_head` 순서로 부른다.
- 부품은 `__init__` 에 이미 있으니 다시 만들지 않는다.
- 출력 logits 는 softmax 전 점수이다.

**`calc_loss_batch`**

- `logits.flatten(0, 1)` → (B·T, V), `target.flatten()` → (B·T,) 로 펼친 뒤 `cross_entropy` 를 계산한다.
- 학습 전 loss 가 ln V 근처인지로 펼치는 순서를 확인한다.

**`generate_text_simple`**

- 반복마다 `idx[:, -context_size:]` → `no_grad` forward → `logits[:, -1, :]` → `argmax(keepdim=True)` (B, 1) → `cat(dim=1)` 순서로 한다.
- 순전파부터 cat 까지 전부 반복문 안에 있어야 한다.
- `return idx` 는 반복이 끝난 뒤에 한다.

### 2.5 분류 (`prepare_for_classification`, `last_token_logits`)

**`prepare_for_classification`**

1. 모든 parameter 를 `requires_grad = False` 로 얼린다.
2. `out_head = Linear(out_head.in_features, num_classes)` 로 교체한다.
3. 마지막 블록과 `final_norm` 을 다시 `True` 로 푼다.

- **얼리기를 교체보다 먼저** 해야 새 head 가 학습된다.
- 학습 parameter : Smoke 50,050 / 121,090, Light 198,402 / 532,482

**`last_token_logits`**

- padding 이 오른쪽에 붙으므로 샘플마다 pad 가 아닌 마지막 위치를 구한다.
- 제출 코드 : `torch.where(pad 아님, 위치 번호, 0).max(dim=1)`. 모두 pad 면 0 이 된다.
- 다른 팀원 구현 : `(pad 아님).sum(1) − 1` 을 `clamp(min=0)`. 같은 테스트를 통과했다.
- 고를 때는 `logits[arange(B), last]` 로 샘플 번호와 위치를 **짝지어** 인덱싱한다.
- `logits[:, last]` 로 쓰면 짝짓기가 아니라 (B, B, C) 가 나온다.

**교재와 다른 점**

- 교재의 `[:, -1, :]` 는 pad 위치를 읽는다.
- 그래서 pad 개수만 달라도 결과가 바뀐다. 4장 실행에서 확인했다 (False).

---

## 3. 검증 결과

### 전체 테스트 (`python tools/selfcheck.py --all`)

- **84 passed in 10.71s**
- 환경 : main `8374fbe`, 로컬 CPU, 12-10
- Day 8 `pytest tests/test_finetune.py -v` : 11 passed

### 초기 loss와 `ln(vocab_size)` 비교

- Smoke : **5.879 vs 5.704** (vocab 300, 무작위 (4, 16) 입력)
- Light 사전 학습 step 0 : **7.058 vs 6.908** (vocab 1000)

### causal mask 확인

- 설정 : `MultiHeadAttention(d_in=8, d_out=8, heads=2)`, T = 5
- mask 적용 : 대각선 위 최댓값 **0.0**, 각 행 합 1
	- 예 : 2행 `[0.447, 0.553, 0, 0, 0]`
- mask 해제 : 대각선 위 최댓값 0.422 → 미래 위치도 본다
- 미래 token 변경 실험 : 위치 5~7 만 바꾸면 과거 (0~4) 출력은 **동일 (True)**, 미래 위치 출력은 달라진다

### tiny-batch overfit

- 초기 loss **5.718** -> 최종 loss **0.0030** (200 step)
- 설정 : (2, 8) batch 하나, AdamW lr 3e-3
- 중간값 : step 50 → 0.0134, step 100 → 0.0063, step 150 → 0.0041
- 확인하는 것 : forward → loss → backward → step 의 계산 그래프가 끝까지 이어져 있다
- 확인하지 못하는 것 : 학습하지 않은 데이터에 대한 예측 능력 (일반화)

---

## 4. 규모별 실행

완료하지 못한 규모는 중단한 위치, 실행 환경, 확인한 결과를 기록합니다.

| 규모 | vocab | context | parameter 수 | step | train loss | validation loss |
|---|---:|---:|---:|---:|---|---|
| Smoke | 300 | 32 | 140,160 | 67 (1 epoch) | 5.750 → 4.556 | 5.802 → 4.434 |
| Light | 1000 | 64 | 660,224 | 800 (5 epoch × 160) | 7.058 → 5.440 | 7.064 → 5.633 |
| Basic | 3000 | 128 | — | — | — | — |

**실행 범위**

- Smoke : 5,000 자 · train 270 / val 55 sample, 생성 · 분류까지
- Light : 100,000 자 · train 1,282 / val 128 sample, 58초, 생성 · 분류까지
- Basic : 실행하지 않음 (`RUN_BASIC = False`). 15주차 일정 안에서 Light 까지 진행했다

**실행 환경**

- 로컬 Windows CPU, torch 2.15.0+cpu

### loss curve

**Smoke**

![loss smoke](docs/images/loss_smoke.png)

**Light**

![loss light](docs/images/loss_light.png)

### 생성 예시 (완료한 가장 큰 규모)

- 규모 · 방식 : Light, prompt `이 영화는`, greedy (학습 중 epoch 마다 출력)
- Ep 1 : `이 영화는이는이는이이는이는…`
	- 같은 token 반복
- Ep 4 : `이 영화는 ㅋㅋ 정말. 99. 99999999. 99999. OO 정말…`
	- 리뷰 말투 · 평점 숫자 · 가린 이름 OO 가 나온다
- Ep 5 : `이 영화는건가 있는 이영화가 있는 이야기이 없는건는건…`
	- 단어 조합은 나오지만 문장은 아니다
- 일부 위치의 `�` : 한글 한 글자의 3 byte 가 다 생성되기 전에 끊긴 경우이다

### 감성 분류 실행 조건

| | backbone | train / val 리뷰 | max_length | epoch | lr | 학습 parameter |
|---|---|---|---:|---:|---|---|
| Smoke | `data/smoke_ckpt.pth` | 2,000 / 500 | 32 | 2 | 5e-4 | 50,050 / 121,090 |
| Light | `data/light_ckpt.pth` | 4,000 / 800 | 64 | 3 | 5e-4 | 198,402 / 532,482 |

### 감성 분류 loss · 정확도

**Smoke**

- train loss 0.700 → 0.691, val loss 0.732 → 0.699 (ln 2 = 0.693 근처)
- 정확도 : train 55.00% / val 49.69% → 찍기 수준
- 분류 loop 가 끝까지 도는 것만 확인했다

**Light**

- train loss 0.797 → 0.480, val loss 0.848 → 0.712
- val 정확도 (epoch 별) : 53.75% → 56.56% → 56.25%, train 67.50%
- train loss 만 계속 내려가고 val loss 는 0.69~0.73 에 머문다 → 일반화는 약하다

**주의**

- 정확도는 `eval_iter = 5` 배치만 센 값이다 (train 80 개, val 320 개). 전체 val 정확도가 아니다.

**padding 검증**

- 같은 문장에 pad 2개 / 8개를 붙여 비교했다.
- 마지막 non-pad 위치 : **True** (결과 같음)
- `[:, -1, :]` : **False** (결과 다름)

### 예측 예시 (Light, val 앞 5개 중 4개 정답)

| 정답 | 예측 | 리뷰 |
|---|---|---|
| 부정 | 긍정 | 개재미없다. 감독의 연출력의 한계 |
| 긍정 | 긍정 | 이제서야 보게된 대 명작 연출미가 정말 훌륭하다!!!!!!!! |
| 부정 | 부정 | 소주미라클을 만들어라 |
| 긍정 | 긍정 | 귀여운 캐릭터들도 많이 나와서 보러 가야 겠어요.. |
| 부정 | 부정 | 블랙 코미디가 싫어요. |

---

## 5. 오류와 해결

> 표 항목 (증상 · 최소 입력 · 실제 상태 · 원인 · 수정 후 검증) 을 오류마다 나눠 적었다.

### 5.1 `selfcheck.py` 가 `UnicodeEncodeError` (cp949) 로 종료

- **최소 입력** : Windows 터미널에서 `python tools/selfcheck.py --day 1`
- **실제 상태** : 한글 출력이 cp949 로 인코딩되지 못함
- **원인** : Windows 기본 콘솔 인코딩
- **수정 후 검증** : `PYTHONUTF8=1` (또는 `PYTHONIOENCODING=utf-8`) 설정 후 정상 출력

### 5.2 `get_pair_counts` 가 `{}` 반환

- **최소 입력** : `[1, 2, 1, 2, 3]`
- **실제 상태** : 기대값 `{(1,2):2, (2,1):1, (2,3):1}` 대신 `{}`
- **원인** : `counts.get(pair, 0) + 1` 을 계산만 하고 dict 에 대입하지 않음
- **수정 후 검증** : `counts[pair] = …` 로 대입 → `test_bpe.py` 통과

### 5.3 attention 출력 shape 오류

- **최소 입력** : (B, T, D) 입력
- **실제 상태** : `keys.T` 가 모든 축을 뒤집어 (D, T, B) 가 됨
- **원인** : 다차원 텐서에 `.T` 를 씀
- **수정 후 검증** : `keys.transpose(-2, -1)` → `test_attention_practice.py` 통과

### 5.4 mask 를 줘도 미래를 봄

- **최소 입력** : T = 3, causal mask
- **실제 상태** : 대각선 위 weight 가 0 이 아님
- **원인** : `masked_fill` 반환값을 다른 변수에 담아 softmax 에 들어가지 않음
- **수정 후 검증** : `attn_scores = attn_scores.masked_fill(…)` → mask 테스트 통과

### 5.5 dropout 이 있을 때 (B, T, T) 반환

- **최소 입력** : `dropout=nn.Dropout(0.5)`
- **실제 상태** : context 대신 weight 를 반환
- **원인** : `a if c else b @ values` 에서 `@` 가 `b` 에만 붙음
- **수정 후 검증** : 조건부 표현식을 괄호로 묶음 → `test_attention_practice.py` 통과

### 5.6 `TransformerBlock` 실행 오류

- **최소 입력** : `TransformerBlock(cfg)(x)`
- **실제 상태** : `self.att()` · `self.drop_shortcut()` 에 입력이 없음
- **원인** : 객체 생성 (`__init__`) 과 실행 (`forward`) 을 혼동
- **수정 후 검증** : 앞 결과 텐서를 넘김 → Day 6 테스트 통과

### 5.7 `NameError: name 'F' is not defined`

- **최소 입력** : `calc_loss_batch` 호출
- **원인** : `torch.nn.functional` 을 `F` 로 import 하지 않음
- **수정 후 검증** : 전체 경로 `torch.nn.functional.cross_entropy` 로 호출 → 통과

### 5.8 `test_temperature_zero_is_greedy` 실패 (1 failed, 6 passed)

- **최소 입력** : `generate(…, temperature=0)`
- **실제 상태** : 제공된 `generate` 가 아직 만들지 않은 `generate_text_simple` 과 결과를 비교
- **원인** : 실패 원인이 지금 함수가 아니라 아직 구현하지 않은 함수
- **수정 후 검증** : `generate_text_simple` 구현 후 28 passed

### 5.9 생성 루프 구조 오류 (실행 전 코드 리뷰에서 발견)

- **최소 입력** : `generate_text_simple` 초안
- **실제 상태** : 매 반복마다 새 token 하나를 만들어 붙여야 하는데 그렇지 않은 구조
- **원인** : 반복문 안에 자르기만 있고, 순전파 ~ `return torch.cat` 이 반복문 밖에 있음
- **수정 후 검증** : 순전파 ~ cat 을 반복문 안으로, `return idx` 는 반복 뒤로 → Day 7 28 passed

### 5.10 `NameError: name 'load_checkpoint' is not defined`

- **최소 입력** : 노트북 Light 분류 셀
- **원인** : Day 8 준비 셀 (`from train import load_checkpoint` 포함) 을 건너뜀
- **수정 후 검증** : 준비 셀부터 순서대로 실행

---

## 6. 참고와 AI 사용

AI 사용 자체는 감점 사유가 아닙니다. 사용 사실과 검증 과정을 기록합니다.

### 교재 1~6장 (조은아)

- **참고 내용** : 소단원별 개념, 구현 전 읽기
- **먼저 시도한 것** : 교재 기준 소단원 문제 풀이
- **검증** : Day 별 `tests/` 와 `selfcheck.py --day N`

### HINTS.md 2단계 (조은아)

- **참고 내용** : Day 2 BPE
- **먼저 시도한 것** : 직접 구현을 시도한 뒤 막힌 곳에서 열람
- **검증** : `test_bpe.py` 17 passed

### ChatGPT (두 사람)

- **참고 내용**
	- 조은아 : 소단원 문제 풀이, Causal Mask 시각화
	- jongeume : 개념 질문, 꼬리질문, selfcheck 답 점검
- **먼저 시도한 것** : 답을 먼저 내 말로 작성
- **검증** : selfcheck 문항을 코드 없이 다시 설명, 틀린 부분은 로그에 정정

### Claude (조은아)

- **참고 내용** : 환경 설정, 구현 오류 찾기 · 테스트
- **먼저 시도한 것** : 직접 구현한 뒤 실패한 테스트를 가져감
- **검증** : Day 별 테스트 통과 수 확인

### Claude Code (jongeume)

- **참고 내용** : Day 개념 노트, shape · 손계산 확인, 오류 분석, 로그 정리
- **Day 8 TODO 2개** 는 요청으로 Claude Code 가 작성했다
- **먼저 시도한 것** : Day 2~7 은 직접 구현한 뒤 질문
- **검증** : 실제 출력값 (테스트, Smoke · Light 실행) 으로 확인. Day 8 은 11 passed 와 padding 실험

### 팀원 비교

- **참고 내용** : 같은 TODO 를 각자 구현한 뒤 제출본 선택
- **검증** : 두 브랜치 모두 테스트 통과 확인, main 에서 `--all` 84 passed

---

## 7. 심화 주제 — Causal Attention 마스킹 방식 비교와 FlashAttention

> 13팀의 최종 발표 주제이자 차별점이다. 자세한 그림과 설명은 `README.md` 에 있다.
> FlashAttention 은 **구현하지 않았다.** 직접 구현한 Day 4~5 Attention 을 기준으로 "이 방향으로 바꿨다면 무엇이 달라지는가" 를 분석했다.

### 7.1 출발 질문 — 버려지는 계산

**핵심 질문**

- 우리 구현은 T×T Score 를 모두 계산한 뒤 미래 위치를 −∞ 로 지운다.
- 처음부터 계산하지 않을 수는 없을까?

**우리 코드의 마스킹 (`src/attention_practice.py`, `src/attention.py`)**

```python
mask = self.mask.bool()[:T, :T]                               # context_length² 버퍼를 잘라 씀
attn_scores = attn_scores.masked_fill(mask, float("-inf"))    # True(미래 위치)를 -∞로
attn_weights = torch.softmax(attn_scores / D ** 0.5, dim=-1)  # exp(-∞) = 0
```

**버려지는 칸의 비율**

- 버려지는 칸 = `T(T−1)/2`, 비율 = `(T−1) / (2T)`
- T 가 커질수록 버리는 비율이 50% 에 가까워진다.

| T | 전체 칸 | 버려지는 칸 | 비율 |
|---:|---:|---:|---:|
| 4 | 16 | 6 | 37.5% |
| 64 | 4,096 | 2,016 | 49.2% |
| 1,024 | 1,048,576 | 523,776 | 49.95% |

### 7.2 마스킹 방식 비교 — 무엇을 가릴지

| 방식 | 표현 (무엇을 저장) | 적용 (언제 · 어떻게) | 계산하는 Score |
|---|---|---|---|
| 곱셈 후 재정규화 | 0/1 행렬 | Softmax 뒤에 곱하고 행 합으로 다시 나눔 | T×T 전체 |
| Boolean (**우리 구현**) | True/False 버퍼 | True 위치를 −∞ 로 채운 뒤 Softmax | T×T 전체 |
| Additive | 0/−∞ 행렬 | Score 에 더한 뒤 Softmax | T×T 전체 |
| FlashAttention | Mask 행렬을 저장하지 않음 (위치로 판단) | 블록 단위 계산, 미래 블록은 건너뜀 | 필요한 블록만 |

- 세 마스킹 방식의 결과는 같다 : 미래 Weight = 0
- 차이는 **무엇으로 표현하고 (True/False, 0/−∞) 언제 적용하느냐 (Softmax 전 · 후)** 뿐이다.
- 우리 구현도 Boolean 으로 표현하고 −∞ 로 적용한다. Boolean 과 Additive 는 다른 알고리즘이 아니다.
- 세 방식 모두 T×T Score 를 **전부 만든 뒤** 미래를 처리한다.

### 7.3 마스킹에서 짚은 것 세 가지

**① −∞ 를 쓰는 이유**

- 차단할 Score 를 −∞ 로 만들면 Softmax 뒤 Weight 가 정확히 0 이 된다.
- 0 으로 채우면 `exp(0) = 1` 이라 Weight 가 남는다.
- 예 : Score `[2.0, 1.5, 3.0, 2.5]` 에서 뒤 두 칸이 미래일 때
	- −∞ 로 차단 → `[0.62, 0.38, 0.00, 0.00]`
	- 0 으로 차단 → `[0.53, 0.32, 0.07, 0.07]` — 미래로 정보가 샌다

**② True 의 의미는 API 마다 반대다**

- 우리 구현 (`masked_fill`) : True = **가린다**
- PyTorch `F.scaled_dot_product_attention` 의 `attn_mask` : True = **참고한다**
- 같은 mask 를 넘기면 shape 가 맞아 오류 없이 정반대로 동작한다.
- 그래서 shape 가 아니라 **Weight 값으로** 검증해야 한다.

**③ 행 전체가 가려지면 `nan`**

- 한 행이 전부 −∞ 이면 Softmax 분모가 0 이 되어 `nan` 이 나온다.
- Causal Mask 만 쓰면 대각선 (자기 자신) 이 남아서 생기지 않는다.
- Padding Mask 를 더하는 경우 (예 : 왼쪽 padding) 에는 생길 수 있다.

### 7.4 FlashAttention — 어떻게 계산할지

> 마스킹 방식은 **무엇을 가릴지**를 정하고, FlashAttention 은 **어떻게 계산할지**를 정한다.

**병목은 연산이 아니라 메모리 이동**

- 기존 Attention 은 T×T Score 와 Weight 를 GPU 메모리 (HBM) 에 썼다가 다시 읽는다.
- T 가 4배가 되면 Score 저장 메모리는 16배가 된다 (fp16, 헤드 1개, 배치 1개 기준 계산값).

| T | Score 저장 메모리 | 1,024 대비 |
|---:|---:|---:|
| 1,024 | 2 MiB | 1배 |
| 4,096 | 32 MiB | 16배 |
| 16,384 | 512 MiB | 256배 |

**블록 단위 계산과 Online Softmax**

- 입력을 블록으로 나눠 빠른 메모리 (SRAM) 에서 계산하고, T×T 전체를 중간 결과로 저장하지 않는다.
- Online Softmax : 블록을 하나씩 볼 때마다 최댓값과 합을 갱신한다. 그래서 행 전체를 한 번에 펼치지 않아도 같은 결과가 나온다.
- 근사가 아닌 **Exact Attention** 이다. 다만 부동소수점 연산 순서 차이로 미세한 오차는 생길 수 있다.

**Causal 과 만나면 — 지우지 않고 건너뛴다** (4×4 블록 개념도, 실제 처리는 커널 구현마다 다름)

- 우리 구현 : 16 블록을 모두 계산한 뒤 위쪽 6 블록을 −∞ 로 지운다.
- Causal FlashAttention
	- 미래에 해당하는 블록은 **계산하지 않고 건너뛴다.**
	- 대각선에 걸친 블록만 블록 안에서 Causal Mask 를 적용한다.
- Mask 가 "값을 지우는 연산" 에서 **"계산을 생략하는 규칙"** 이 된다.

| 비교 | 명시적 마스킹 (우리 구현) | FlashAttention |
|---|---|---|
| 계산 | T×T Score 전체 | 블록 단위 |
| 미래 위치 | Mask 로 제거 | 블록을 건너뜀 |
| T×T Score · Weight 저장 | 중간 결과로 HBM 에 저장 | 저장하지 않음 |
| 전체 Attention Weight 출력 | 가능 | 기본 API 는 출력하지 않음 |

### 7.5 우리 코드에 적용했다면 — Trade-off

**바꾸는 방법**

```python
context_vec = F.scaled_dot_product_attention(queries, keys, values, is_causal=True)
```

- 이 줄은 FlashAttention 을 **직접 호출하는 것이 아니다.**
- GPU · dtype · 입력 크기 조건이 맞을 때 PyTorch 가 FlashAttention 커널을 선택할 수 있을 뿐이다.
- 조건에 따라 Memory-Efficient Attention 이나 일반 구현이 선택될 수도 있다.

**그대로 바꿀 수 없는 이유**

- 우리 테스트는 `return_attention_weights=True` 로 Weight 를 받아 직접 확인한다.
	- 행 합 = 1, 미래 Weight = 0, 대각선은 가리지 않음
- FlashAttention 은 전체 Weight 행렬을 출력하지 않으므로 이 **Weight 기반 테스트**를 쓰기 어렵다.

**대신 쓸 수 있는 출력 기반 검증**

- 미래 token 을 바꿔도 과거 출력이 같은지 (`test_changing_future_does_not_change_past`)
- 명시적 Mask 구현의 출력과 `torch.allclose` 로 허용 오차 안에서 같은지

**제안하는 방향**

1. Weight 가 필요한 학습 · 디버깅 단계는 명시적 Mask 를 쓴다.
2. 같은 입력에서 두 방식의 출력이 같은지 비교한다.
3. 그 뒤 긴 입력의 속도 · 메모리가 중요할 때 FlashAttention 으로 교체한다.

### 7.6 검증 상태

| 검증 | 결과 |
|---|---|
| 전체 테스트 | ✅ 84 passed |
| Day 4 `scaled_dot_product_attention` | ✅ `tests/test_attention_practice.py` 10 passed |
| Day 5 `MultiHeadAttention` | ✅ `tests/test_attention.py` 12 passed |
| 미래 차단 | ✅ `test_future_weights_are_zero` · `test_changing_future_does_not_change_past` |
| Additive Masking 과 출력 비교 | ⬜ 미실험 |
| FlashAttention (`is_causal=True`) 과 출력 비교 | ⬜ 미실험 |
| 속도 · 메모리 | ⬜ 미실험 (GPU 필요) |

**실험한다면 주의할 점**

- 실행 환경이 CPU 버전 PyTorch 라 GPU 용 FlashAttention 커널의 효과는 측정할 수 없다.
- `scaled_dot_product_attention` 을 불렀다고 FlashAttention 이 쓰였다고 가정하지 않는다.
- 출력값은 미세하게 다를 수 있으므로 `torch.allclose` 로 비교한다.
- 성능 수치를 인용할 때는 논문의 값임을 밝힌다.

### 7.7 결론

1. Causal Attention 은 미래 token 의 정보가 현재 token 에 들어오는 것을 막는다.
2. 곱셈 · Boolean · Additive 방식은 표현과 적용 시점만 다르고 결과는 같다. 모두 T×T Score 를 전부 만든 뒤 미래를 처리한다.
3. FlashAttention 은 마스킹 방식이 아니라 커널 최적화이다. Mask 규칙은 그대로 두고 계산 순서를 바꿔, **지울 계산과 메모리 이동을 처음부터 줄인다.**
4. 대신 Attention Weight 를 직접 볼 수 없으므로, **Weight 기반 검증을 출력 기반 검증으로 바꿔야 하는 trade-off** 가 생긴다.

---

## 8. 회고

### 이해한 개념

- GPT 는 "다음 token 맞히기" 하나로 학습한다.
	- 생성과 분류는 모두 그 위에서 출력 위치와 head 만 바꿔 쓴다.
- shape 를 축의 **의미** (B 배치 · T 위치 · C feature · H head · V 어휘) 로 읽으면 연산 순서가 보인다.
	- 새 차원이 나타나면 생성자의 `.weight.shape` 부터 본다.
- causal mask 는 score 를 다 계산한 뒤 미래를 −∞ 로 지운다.
	- 이 관찰이 7절 심화 주제로 이어졌다 : FlashAttention 은 지울 블록을 처음부터 건너뛴다.
- 분류는 causal 구조 때문에 마지막 non-pad token 하나만 문장 전체를 본다.

### 다시 구현할 때 확인할 것

1. 새 텐서를 **반환**하는 연산 (`masked_fill`, `merge_pair`, `.bool()`) 은 결과를 대입했는가
2. `__init__` 에서 만든 모듈을 `forward` 에서 입력과 함께 호출했는가
3. 축 지정은 `-1`, `-2` 처럼 뒤에서부터 한다 (Day 4 함수를 (B, H, T, D) 에 그대로 쓰기 위해)
4. 큰 학습 전에 학습 전 loss ≈ ln V 와 tiny-batch overfit 을 먼저 본다
5. 실패한 테스트가 지금 함수 탓인지, 아직 안 만든 함수 탓인지 먼저 구분한다
6. 노트북은 위 셀부터 순서대로 실행한다 (import · 함수 정의가 앞 셀에 있다)
