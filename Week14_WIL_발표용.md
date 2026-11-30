# **이번 주 목표**

### 🖌️ NumPy만으로 MNIST 손글씨 숫자 분류기를 단계별로 구현

Forward(Day 1) → Backward(Day 2) → Update · 학습 루프(Day 3) 순서로, 단계마다 "교재 읽기 → 직접 구현 → 작은 입력으로 검증"을 반복

### 📘 Forward → Loss → Backward → Update를 수식과 shape로 설명하기

정확도 경쟁이 아니라, gradient가 각 층을 거꾸로 지나고 optimizer가 파라미터를 바꾸는 과정을 코드 없이 설명하는 것이 목표

# 📘 공부 내용

## 진행 과정

---

| Day | 먼저 공부한 것 | 구현 | 검증한 방법 |
| --- | --- | --- | --- |
| 1 | 교재 1~3장, 4.1~4.2 | Affine · ReLU · SoftmaxWithLoss의 forward | 작은 배열 손계산, 모든 logits가 0이면 loss = ln(10) |
| 2 | 과제 문서의 식, 교재 4.3~4.4 | 세 계층의 backward | gradient와 대상의 shape 일치, dlogits 합 0, gradient check |
| 3 | 교재 4.4.1, 4.5, 6.1 | `SGD.update`, `train()` | 제자리 갱신 테스트 → 인공 데이터 Smoke → MNIST baseline 1회 |

→ 구현은 **직접 작성 → 코드 리뷰로 틀린 곳 확인 → 직접 수정 → 테스트** 순서로 진행. `SoftmaxWithLoss.forward`의 loss 계산 부분은 막혀서 완성 코드를 받았고, 예시 배열로 줄마다 값을 따라가며 다시 공부함

## 전체 학습 흐름

---

```
x_batch (128, 784)
-> Affine 1 (128, 128) -> ReLU (128, 128) -> Affine 2 / logits (128, 10)
-> SoftmaxWithLoss -> loss (scalar)

loss -> dlogits (128, 10)
-> Affine 2 backward : dW2 (128,10) / db2 (10,)
-> ReLU backward     : mask 위치의 gradient를 0으로
-> Affine 1 backward : dW1 (784,128) / db1 (128,)
-> optimizer update  : W1, b1, W2, b2 -= lr × 각 gradient
```

→ 각 단계가 앞 단계가 만든 값(저장한 입력 · mask · 확률, gradient)을 재료로 쓰기 때문에 순서를 바꿀 수 없음

## 구현하며 헷갈렸던 질문

---

| 헷갈렸던 질문 | 정리한 답 |
| --- | --- |
| logits와 확률은 무엇이 다른가 | logits는 각 클래스에 매긴 점수(음수 가능), 확률은 softmax를 거쳐 행마다 합이 1 |
| 왜 행별 최댓값을 빼는가 | `exp`의 overflow 방지. 분자 · 분모에서 약분되어 결과는 같음. 행마다 계산하려면 `axis=1, keepdims=True` |
| 왜 정답 칸에서만 1을 빼는가 | gradient = 지금 확률 - 목표 확률. 정답 칸의 목표가 1, 나머지는 0 |
| `y = self.y_prob`은 복사가 아닌가 | 같은 배열에 이름표를 하나 더 붙일 뿐. 칸을 바꾸려면 `.copy()` |
| 왜 SGD는 제자리에서 갱신하는가 | `model.params`와 Affine 계층이 같은 배열을 공유. 새 배열을 대입하면 계층은 예전 가중치로 계산 |

## 검증 과정: 작은 것에서 큰 것으로

---

| 순서 | 검증 | 확인한 것 |
| --- | --- | --- |
| 1 | 작은 배열 손계산 | 함수 하나의 값과 shape |
| 2 | 초기 loss가 ln(10) 근처인지 | 출력층 forward |
| 3 | gradient check (수치 미분과 비교) | backward가 수학적으로 맞는지 |
| 4 | 인공 데이터 Smoke | 네 단계 연결과 파라미터 변화 |
| 5 | MNIST baseline 1회 | 실제 데이터에서 loss 감소 |

→ 중간에 테스트가 conda 환경이 아닌 Python 3.14로 실행되고 있던 것을 발견해, 3.12 환경을 다시 만들고 전체를 재검증함. 최종 관찰값: 테스트 36개 통과, loss 0.4561 → 0.0903, 시험 정확도 9.87% → 97.05%

# 😱 Trouble Shooting

## softmax를 배치 전체에서 한 번만 계산 (Day 1)

---

<aside>
💬 최댓값과 합을 배치 전체에서 하나만 구해, 행마다 확률 합이 1이 되지 않음

</aside>

**처음 생각**: softmax 식을 그대로 옮기면 배치에서도 동작하고, overflow 방지는 전체 최댓값을 한 번 빼면 된다

```
tmp = logits - np.max(logits)                                # 잘못된 코드
exp_logits = np.exp(logits - tmp)                            # 최댓값을 두 번 뺌

shifted = logits - np.max(logits, axis=1, keepdims=True)     # 최종
exp_logits = np.exp(shifted)
```

→ 알게 된 것: 이미지(행)마다 따로 계산해야 함. logits `(2, 3)` 예시로 줄마다 값을 따라가며 확인

## 숫자 레이블을 원-핫처럼 뺌 (Day 2)

---

<aside>
💬 `y_prob - y_true`가 `(B, 10) - (B,)`라 broadcasting 에러. B가 10이면 에러 없이 틀린 값

</aside>

**처음 생각**: `self.y_true`가 정답이니 `y_prob`에서 바로 빼면 `y_prob - one_hot`이 된다

```
p = y_prob - y_true                                   # 1차
p = y_prob[np.arange(batch_size - 1), self.y_true]    # 2차: 꺼내기만 함, 마지막 샘플 누락

y_prob = self.y_prob.copy()                           # 최종
y_prob[np.arange(batch_size), self.y_true] -= 1
dx = y_prob / batch_size
```

→ 알게 된 것: `y_true`는 숫자 레이블 `(B,)`. 원-핫은 정답 칸만 1이므로 정답 칸에서만 1을 빼면 됨. 결과의 합이 0인지로 확인

## `optimizer.update` 인자 개수 (Day 3)

---

<aside>
💬 Smoke 테스트 6개 실패. `missing 2 required positional arguments` → `takes 3 positional arguments but 4 were given`

</aside>

**처음 생각**: optimizer가 갱신 대상을 이미 알고 있다 → 그다음에는 모델 전체를 넘겨야 한다

```
optimizer.update()                                   # 1차
optimizer.update(model, model.params, model.grads)   # 2차
optimizer.update(model.params, model.grads)          # 최종
```

→ 알게 된 것: `self`는 Python이 자동으로 넣으므로 직접 넘길 인자는 두 개뿐. 에러 메시지와 함수 정의를 나란히 놓고 확인

# 👀 이번 주 새롭게 느낀 점

- **shape를 먼저 확인하는 습관이 필요했다.** `dW = x.T @ dout` 같은 식도 "결과가 W와 같은 shape가 되는 순서"로 다시 만들 수 있었고, 세 번의 오류 중 두 번은 shape를 먼저 봤으면 바로 보였을 문제였다.
- **작은 입력으로 먼저 확인하니 원인을 좁히기 쉬웠다.** `(2, 3)`짜리 배열로 줄마다 값을 따라가면 어느 줄에서 틀어지는지가 보였다. 큰 데이터로 한 번에 돌렸다면 찾기 어려웠을 것이다.
- **복사할지, 제자리에서 바꿀지를 먼저 정해야 한다.** backward에서는 원본을 지키려고 `.copy()`를 쓰고, SGD에서는 계층이 공유하는 배열을 바꿔야 해서 `-=`를 써야 했다.
- **테스트 통과와 설명할 수 있는 것은 달랐다.** 테스트가 모두 통과한 뒤에도 "loss가 왜 ln(10)인가", "loss 감소가 왜 일반화를 보장하지 않는가"에는 바로 답하지 못했다. 구현한 뒤 코드를 다시 한 줄씩 복습한 시간이 가장 도움이 됐다.

# 🙏 다음 주 계획

1. mini GPT LLM 구현 과제도 "교재 읽기 → 작은 입력 손계산 → 직접 구현 → 테스트 → 코드 없이 설명" 순서로 진행
2. 교재 5장으로 backward 식이 나오는 과정(연쇄법칙) 복습
3. 코드를 쓰기 전에 docstring의 입력 · 출력 shape와 인자부터 확인하기
