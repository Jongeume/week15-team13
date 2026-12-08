# 학습 로그

매일 종료 전에 짧게 기록합니다. 동료 코드나 AI의 구현 제안을 보기 전에는 내가 시도한 내용을 먼저 남기세요.

## Day 1 - 2026-12-02

### 오늘 구현한 것
- 구현 과제 없음 (LLM과 GPT 기본 개념)
- 읽은 범위: 교재 1장 전체 (1.1~1.8)
- 교재를 기준으로 ChatGPT를 사용해 소단원별 문제를 풀었다
- 환경 설정(`requirements.txt` 설치, torch CPU 버전)과 NSMC 데이터 준비

### 오늘 확인한 shape와 수식
- 구현이 없어 shape는 없음
- 흐름: 구현 → 사전 학습 → 미세 튜닝
- 사전 학습: 레이블 없는 텍스트에서 다음 token을 예측 (정답은 원문의 다음 token)

### 막힌 지점과 해결 과정
- `selfcheck.py`가 Windows에서 `UnicodeEncodeError`(cp949)로 종료 → `PYTHONUTF8=1` 설정
- `torch`가 없어 `ModuleNotFoundError` → `pip install -r requirements.txt`

### 참고 기록
| 출처(교재·동료·AI) | 무엇을 참고했는가 | 내 코드에서 검증한 방법 |
| --- | --- | --- |
| 교재 1장 | 1.1~1.8 개념 | 코드 없음 |
| ChatGPT | 소단원별 문제 풀이 | 코드 없음 |
| Claude | 환경 설정 | `day 1` 테스트 실행, `data/` 파일 확인 |

### 코드 없이 답할 질문 3개
1. 사전 학습과 미세 튜닝은 각각 어떤 데이터로 무엇을 학습하는가?
2. 레이블 없는 텍스트만으로 사전 학습할 수 있는 이유는 무엇인가?
3. 인코더 기반 모델(BERT)과 디코더 기반 모델(GPT)은 무엇이 다른가?

## Day 2 - 2026-12-03

### 오늘 구현한 것
- 읽은 범위: 교재 2.1~2.5 (byte-level BPE)
- 교재를 기준으로 ChatGPT를 사용해 소단원별 문제를 풀었다
- `src/bpe.py`: `get_pair_counts`, `merge_pair`, `BPETokenizer.train` 병합 루프 (힌트 2단계 사용, 코드 옆에 주석 작성)
- 읽은 범위: 교재 2.6~2.8 (Next-token Dataset과 Embedding)
- `src/dataset.py`: `GPTDatasetV1.__init__` 슬라이딩 윈도 루프 (코드 옆에 주석 작성)

### 오늘 확인한 shape와 수식
- `get_pair_counts([1, 2, 1, 2, 3])` → `{(1, 2): 2, (2, 1): 1, (2, 3): 1}`
- `merge_pair([5, 5, 5], (5, 5), 99)` → `[99, 5]` (겹쳐서 치환하지 않음)
- token ID: 0~3 특수 token, 4~259 byte, 260 이상 merge token
- 한글 한 글자는 UTF-8에서 보통 3 byte
- `[10, 11, 12, 13, 14]`, `max_length=3`, `stride=1` → input `[10, 11, 12]`, target `[11, 12, 13]`
- 시작 위치: `range(0, len(token_ids) - max_length, stride)`
- input IDs `(B, T)` → token embedding `(B, T, C)` + position vector `(T, C)` → output `(B, T, C)`

### 막힌 지점과 해결 과정


### 참고 기록
| 출처(교재·동료·AI) | 무엇을 참고했는가 | 내 코드에서 검증한 방법 |
| --- | --- | --- |
| 교재 2.1~2.5 | 토큰화, BPE | `tests/test_bpe.py` |
| 교재 2.6~2.8 | 슬라이딩 윈도, embedding | `tests/test_dataset.py` |
| ChatGPT | 소단원별 문제 풀이 |  |
| Claude | 구현 오류 찾기 및 테스트 | `tests/test_bpe.py` 17개 통과, `selfcheck.py --day 2` |
| Claude | 구현 오류 찾기 및 테스트 | `tests/test_dataset.py` 6개 통과, `selfcheck.py --day 3` |

### 코드 없이 답할 질문 3개
1. byte token과 BPE merge token의 차이는 무엇인가?
2. input과 target이 한 칸 차이인 이유는 무엇인가?

## Day 3 - 2026-12-04

### 오늘 구현한 것
- 읽은 범위: 교재 3.1~ 3.6.2 (Single-head scaled dot-product attention, )
- 교재를 기준으로 ChatGPT를 사용해 소단원별 문제를 풀었다
- `src/attention_practice.py`: `scaled_dot_product_attention` (코드 옆에 주석 작성)
- 읽은 범위: 교재 3.5.2~3.5.3, 3.6.1~3.6.2 (Causal Multi-Head Attention)
- `src/attention.py`: `MultiHeadAttention.forward` (코드 옆에 주석 작성)
- 읽은 범위: 교재 4.1~4.5 (LayerNorm, FeedForward, TransformerBlock)
- `src/model.py`: `LayerNorm.forward`, `FeedForward.__init__`의 `self.layers`, `TransformerBlock.forward` (코드 옆에 주석 작성)

### 오늘 확인한 shape와 수식
- `queries`, `keys`, `values`: `(B, T, D)`
- `attn_scores = queries @ keys.transpose(-2, -1)` → `(B, T, T)`
- `attn_weights = softmax(mask(attn_scores) / sqrt(D), dim=-1)` → `(B, T, T)`, 각 행의 합은 1
- `context_vec = attn_weights @ values` → `(B, T, D)`
- causal mask: `torch.triu(..., diagonal=1)`, `True`인 칸(미래 위치)을 가림
- dropout은 가중합에 쓰는 weight에만 적용하고, 반환하는 `attn_weights`는 dropout 전 값
- `x`: `(B, T, d_in)` → `queries`, `keys`, `values`: `(B, T, d_out)`
- head 분리: `view(B, T, H, D).transpose(1, 2)` → `(B, H, T, D)`, `d_out = H * D`
- mask: `self.mask.bool()[:T, :T]`
- `context_vec`: `(B, H, T, D)`, `attn_weights`: `(B, H, T, T)`
- head 결합: `transpose(1, 2).contiguous().view(B, T, d_out)` → `out_proj` → `(B, T, d_out)`
- LayerNorm: `scale * (x - mean) / sqrt(var + eps) + shift`, 마지막 차원 기준, `unbiased=False`
- FeedForward: `emb_dim` → `4 * emb_dim` → GELU → `emb_dim`
- TransformerBlock: `x = x + drop(att(norm1(x)))`, `x = x + drop(ff(norm2(x)))`
- 입력과 출력 shape는 모두 `(B, T, emb_dim)`

### 막힌 지점과 해결 과정
- 가릴 위치를 음의 무한대로 처리하는지 확인 → `float("-inf")`로 채움. `exp(-inf) = 0`이라 softmax 후 weight가 0이 되고, 0으로 채우면 `exp(0) = 1`이라 미래 정보가 샘

### 참고 기록
| 출처(교재·동료·AI) | 무엇을 참고했는가 | 내 코드에서 검증한 방법 |
| --- | --- | --- |
| 교재 3.1~3.4, 3.5.1 | attention score, weight, context vector, causal mask | `tests/test_attention_practice.py` |
| 교재 3.5.2~3.5.3, 3.6.1~3.6.2 | dropout, multi-head attention | `tests/test_attention.py` |
| 교재 4.1~4.5 | LayerNorm, GELU, FeedForward, shortcut 연결 | `tests/test_model.py` |
| ChatGPT | 소단원별 문제 풀이, Causal Mask 시각화 |  |
| Claude | 구현 오류 찾기 및 테스트 | `tests/test_attention_practice.py` 10개 통과, `selfcheck.py --day 4` |
| Claude | 구현 오류 찾기 및 테스트 | `tests/test_attention.py` 12개 통과, `selfcheck.py --day 5` |
| Claude | 구현 오류 찾기 및 테스트 | `tests/test_model.py` Day 6 대상 13개 통과, `selfcheck.py --day 6` |

### 코드 없이 답할 질문 3개
1. attention score의 (i, j)는 무엇을 뜻하는가?
2. Day 4의 attention 함수를 head마다 반복 호출하지 않고 한 번에 쓸 수 있는 이유는 무엇인가?
3. LayerNorm은 어떤 값들을 묶어 평균과 분산을 계산하며, 그 이유는 무엇인가?


## Day 4 - 2026-12-05

### 오늘 구현한 것
- 과제 Day 7 개념 공부 (구현 없음)
- 읽은 범위: 교재 4.6~4.7, 5.1(5.1.1~5.1.3), 5.2, 5.4 (GPTModel, language modeling loss, greedy generation)
- 교재를 기준으로 ChatGPT를 사용해 소단원별 문제를 풀었다

### 오늘 확인한 shape와 수식
- `in_idx (B, T)` → `tok_emb (B, T, C)` + `pos_emb (T, C)` → `drop_emb` → `trf_blocks` → `final_norm` → `out_head` → logits `(B, T, V)`
- logits는 softmax 전의 점수이며 확률이 아님
- 학습 전 loss는 `ln(vocab_size)` 근처 (vocab 300이면 약 5.7)
- 학습 순서: `optimizer.zero_grad()` → `loss = calc_loss_batch(...)` → `loss.backward()` → `optimizer.step()`

### 막힌 지점과 해결 과정


### 참고 기록
| 출처(교재·동료·AI) | 무엇을 참고했는가 | 내 코드에서 검증한 방법 |
| --- | --- | --- |
| 교재 4.6~4.7, 5.1, 5.2, 5.4 | GPTModel, 텍스트 생성, loss 계산 | 코드 없음 |
| ChatGPT | 소단원별 문제 풀이 | 코드 없음 |

### 코드 없이 답할 질문 3개
1. final_norm 출력과 out_head의 logits는 각각 무엇을 표현하는가?
2. 학습 전 loss가 ln(vocab_size) 근처인 이유는 무엇인가?
3. tiny-batch overfit이 확인하는 것과 확인하지 못하는 것은 무엇인가?

## Day 5 - 2026-12-07

### 오늘 구현한 것
- 과제 Day 7 구현
- `src/model.py`: `GPTModel.forward`, `generate_text_simple` (코드 옆에 주석 작성)
- `src/train.py`: `calc_loss_batch` (코드 옆에 주석 작성)

### 오늘 확인한 shape와 수식
- position index: `torch.arange(T, device=in_idx.device)`
- loss: logits `flatten(0, 1)` → `(B*T, V)`, target `flatten()` → `(B*T)`, `F.cross_entropy`
- greedy 생성: 뒤쪽 `context_size`개만 입력 → 마지막 위치 logits → `argmax` → 이어 붙임
- shape trace (SMOKE_CONFIG, batch=2, seq_len=8): input `(2, 8)` → logits `(2, 8, 300)`, 파라미터 140,160개

### 막힌 지점과 해결 과정


### 참고 기록
| 출처(교재·동료·AI) | 무엇을 참고했는가 | 내 코드에서 검증한 방법 |
| --- | --- | --- |
| 교재 4.6~4.7, 5.1, 5.2, 5.4 | GPTModel, 텍스트 생성, loss 계산 | `tests/test_model.py`, `tests/test_train.py` |
| Claude | 구현 오류 찾기 및 테스트 | 테스트 28개 통과, `selfcheck.py --day 7 --trace` |

### 코드 없이 답할 질문 3개
1. position index가 input과 같은 device에 있어야 하는 이유는 무엇인가?
2. cross entropy를 계산할 때 logits와 target을 왜 펼치는가?
3. greedy 생성에서 뒤쪽 context_size개만 잘라 넣는 이유는 무엇인가?

## Day 6 - 2026-12-08

### 오늘 구현한 것
- 과제 Day 8 개념 공부 및 구현
- 읽은 범위: 교재 6.1~6.3, 6.5~6.7 (감성 분류 head)
- 교재를 기준으로 ChatGPT를 사용해 소단원별 문제를 풀었다
- `src/finetune.py`: `prepare_for_classification`, `last_token_logits` (코드 옆에 주석 작성)

### 오늘 확인한 shape와 수식
- 분류 모델: 모든 parameter 동결 → `out_head`를 `Linear(emb_dim, 2)`로 교체 → 마지막 TransformerBlock과 `final_norm`만 학습
- review IDs `(B, T)` → logits `(B, T, 2)` → 마지막 non-pad 위치 → logits `(B, 2)`
- 마지막 non-pad 위치: pad가 아닌 위치 번호 중 최댓값, 모두 pad면 0

### 막힌 지점과 해결 과정


### 참고 기록
| 출처(교재·동료·AI) | 무엇을 참고했는가 | 내 코드에서 검증한 방법 |
| --- | --- | --- |
| 교재 6.1~6.3, 6.5~6.7 | 분류 미세 튜닝, out_head 교체, 마지막 token 출력 | `tests/test_finetune.py` |
| ChatGPT | 소단원별 문제 풀이 | 코드 없음 |
| Claude | 구현 오류 찾기 및 테스트 | `tests/test_finetune.py` 11개 통과, `selfcheck.py --day 8` |

### 코드 없이 답할 질문 3개
1. 문장 분류에서 마지막 non-pad token을 사용하는 이유는 무엇인가?
2. out_head를 분류용 Linear로 바꾼 뒤 일부 층만 학습하는 이유는 무엇인가?
3. 사전 학습 loss와 감성 분류 loss의 목적은 어떻게 다른가?
