# REPORT - NumPy 신경망으로 손글씨 숫자 인식

<p align="center">
  <img src="https://img.shields.io/badge/시험_정확도-97.05%25-2ea44f?style=flat-square" alt="시험 정확도 97.05%">
  <img src="https://img.shields.io/badge/pytest-36_passed-2ea44f?style=flat-square" alt="pytest 36 passed">
  <img src="https://img.shields.io/badge/gradient_check-통과-2ea44f?style=flat-square" alt="gradient check 통과">
  <img src="https://img.shields.io/badge/학습_시간-14.0초_(CPU,_10_epochs)-6366f1?style=flat-square" alt="학습 시간 14.0초">
  <img src="https://img.shields.io/badge/파라미터-101,770개-6366f1?style=flat-square" alt="파라미터 101,770개">
</p>

> [!NOTE]
> 코드를 길게 복사하지 말고, 구현할 때 판단한 내용과 검증 근거를 작성하세요.

### 한눈에 보기

| | 내용 |
| :--- | :--- |
| 🎯 **결과** | 2층 신경망(784 → 128 → 10)을 NumPy로 직접 구현해 MNIST 시험 정확도 **9.87% → 97.05%** |
| 🧪 **검증** | 단위 테스트 · 초기 loss · gradient check · Smoke 테스트까지 **전체 36개 통과** |
| 🐞 **주요 오류** | softmax 행별 계산 누락, 레이블 shape 착각(`(B,)` vs `(B,10)`), `update()` 인자 개수 |
| 📚 **남은 과제** | 연쇄법칙으로 backward 식 직접 유도, softmax + 교차 엔트로피 미분 증명, 오버피팅 |

### 구현 진행

```mermaid
timeline
    title 구현 진행 (Day 1 ~ 3)
    Day 1 : Affine · ReLU forward
          : SoftmaxWithLoss forward 오류 수정
          : Forward 테스트 13 passed
    Day 2 : Affine · ReLU · Softmax backward
          : backward 브로드캐스트 오류 수정
          : 26 passed · gradient check 통과
    Day 3 : SGD · train() 구현
          : update() 인자 오류 수정
          : SGD 4 · Smoke 6 passed → 전체 36
```

---

## 0. 팀 정보

| 반 | 팀명 | 팀원 | 구현·리뷰 방식 |
| :---: | :---: | :---: | :--- |
| 302 | 4팀 | 류선우 | 📘 교재 읽기 → ✍️ 직접 구현 → 🔍 리뷰 후 직접 수정 → 🧪 테스트 → 🔁 예시 배열로 복습 |
| 302 | 4팀 | 이서연 | --- |
| 302 | 4팀 | 조성준 | --- |

## 1. 전체 학습 흐름

실제 실행한 batch의 shape를 채우세요. (baseline: B = 128, H = 128)

```mermaid
flowchart LR
    X["x_batch<br/>(128, 784)"] -->|"@ W1 + b1"| A1["a1<br/>(128, 128)"]
    A1 -->|"ReLU"| H["h<br/>(128, 128)"]
    H -->|"@ W2 + b2"| Z["logits<br/>(128, 10)"]
    Z -->|"Softmax + CE"| L(("loss<br/>scalar"))
    L -.->|"dlogits (128, 10)"| Z
    Z -.->|"dh (128, 128)"| H
    H -.->|"da1 (128, 128)"| A1
    A1 -.->|"dx (128, 784)"| X
```

<sub>실선은 순전파, 점선은 역전파. 같은 노드로 들어오는 역전파 값은 그 노드의 순전파 값과 shape가 같다.</sub>

```text
x_batch                       (128, 784)
-> Affine 1                   (128, 128)      x @ W1 (784,128) + b1 (128,)
-> ReLU                       (128, 128)      mask (128,128) 저장
-> Affine 2 / logits          (128, 10)       h @ W2 (128,10) + b2 (10,)
-> SoftmaxWithLoss            scalar          y_prob (128,10), y_true (128,) 저장

loss
-> dlogits                    (128, 10)       (y_prob - one_hot) / 128
-> Affine 2 backward          dW2 (128,10) / db2 (10,) / dx (128,128)
-> ReLU backward              (128, 128)      mask 위치의 gradient를 0으로
-> Affine 1 backward          dW1 (784,128) / db1 (128,) / dx (128,784)
-> optimizer update           W1, b1, W2, b2 -= lr × 각 gradient
```

- 순전파 값과 역전파 값은 같은 위치끼리 shape가 같다: `a1`↔`da1`, `h`↔`dh`, `logits`↔`dlogits`

> [!IMPORTANT]
> 마지막 미니배치는 60,000 % 128 = **96장**이라 B = 96으로 들어온다. 그래서 batch 크기는 고정값 128이 아니라 `logits.shape[0]`에서 읽는다.

### `Forward → Loss → Backward → Update`가 이 순서여야 하는 이유

각 단계가 앞 단계가 만든 값을 재료로 쓰기 때문이다.

| 단계 | 필요한 것 | 만드는 앞 단계 |
| :--- | :--- | :--- |
| 2️⃣ Loss | logits | 1️⃣ Forward |
| 3️⃣ Backward | `self.x`, `self.mask`, `self.y_prob`, `self.y_true` | 1️⃣ Forward와 2️⃣ Loss가 저장 |
| 4️⃣ Update | `model.grads` (dW1, db1, dW2, db2) | 3️⃣ Backward |

순서를 바꾸면 저장된 값이 없거나, 이전 미니배치의 낡은 gradient로 갱신하게 된다.

## 2. 핵심 구현

### 2.1 Affine

| 질문 | 판단과 근거 |
| :--- | :--- |
| `x @ W + b`의 shape | `x (B, in) @ W (in, out) → (B, out)`, 여기에 `b (out,)`가 broadcasting으로 모든 행에 더해진다. Affine 1은 `in=784, out=128`, Affine 2는 `in=128, out=10`. |
| `dW = x.T @ dout`인 이유 | `W[i, j]`는 입력 i번 칸에 곱해져 출력 j번 칸으로 간다. 그래서 그 gradient는 "입력값 × 출력 쪽 gradient"를 배치 전체에서 더한 값이다. `x.T (in, B) @ dout (B, out) → (in, out)`으로 W와 shape가 같아지는 순서는 이것 하나이고, 가운데 B 축을 맞물리는 행렬 곱이 배치 합산을 자동으로 해 준다. |
| `db`를 batch 방향으로 합산하는 이유 | forward에서 같은 b가 배치의 모든 샘플에 더해졌으므로, 샘플별 gradient를 `np.sum(dout, axis=0)`으로 합쳐야 b 하나의 gradient `(out,)`가 된다. |
| forward 입력을 저장하는 이유 | backward의 `dW = x.T @ dout`에 forward 입력 x가 필요하다. backward 시점에는 입력이 이미 지나가 있으므로 forward에서 `self.x`에 저장한다. |
| `dx = dout @ W.T` | `(B, out) @ (out, in) → (B, in)`으로 x와 shape가 같고, 앞 층의 `dout`이 된다. |

### 2.2 ReLU

| 질문 | 판단과 근거 |
| :--- | :--- |
| forward에서 저장한 mask | `self.mask = (x <= 0)`. 입력이 0 이하였던 위치를 True로 표시한 bool 배열이다. 출력은 입력을 복사한 뒤 mask 위치를 0으로 만들어 반환한다(입력 원본 보호). |
| backward에서 gradient가 0이 되는 위치 | forward 때 입력이 0 이하였던 위치(`self.mask`가 True인 칸). 그 칸은 출력이 0으로 고정되어 입력을 조금 바꿔도 출력과 loss가 변하지 않으므로 gradient가 0이다. 나머지 칸은 기울기가 1이라 `dout`을 그대로 통과시킨다. |

> [!TIP]
> 기준은 gradient의 부호가 아니라 **forward 때 입력의 부호**이므로, mask를 새로 만들지 않고 forward의 것을 재사용한다.

### 2.3 SoftmaxWithLoss

| 질문 | 판단과 근거 |
| :--- | :--- |
| logits와 확률의 차이 | logits `(B, 10)`는 마지막 Affine이 각 클래스에 매긴 점수로, 음수도 가능하고 행 합이 정해져 있지 않다. 확률 `y_prob (B, 10)`는 logits에 softmax를 적용한 값으로, 0~1이고 행마다 합이 1이다. 크기 순서는 같아서 argmax 결과는 같다. |
| max-shift를 적용한 이유 | `exp`는 값이 커지면 overflow로 `inf`가 되고 `inf / inf = nan`이 된다. 행별 최댓값을 빼면 각 행의 최댓값이 0, 나머지는 음수가 되어 `exp` 결과가 최대 1로 안전해진다. 분자와 분모에 같은 `exp(-c)`가 곱해져 약분되므로 softmax 결과는 수학적으로 같다. 행마다 크기가 다르므로 `np.max(..., axis=1, keepdims=True)`로 행별로 빼야 한다. |
| 모든 logits가 같을 때 loss가 `ln(10)`인 이유 | softmax 결과가 10칸 모두 1/10이라 정답 칸 확률도 0.1이고, `loss = -ln(0.1) = ln(10) ≈ 2.3026`이다. |
| gradient `(확률 - 정답 one-hot) / batch_size`의 의미 | 칸마다 "지금 확률 - 목표 확률"이다. 정답 칸은 목표가 1이라 음수(점수를 올려라), 나머지 칸은 목표가 0이라 양수(점수를 내려라)가 되고, 틀린 정도가 클수록 값이 크다. 행마다 합이 0이라 올리는 양과 내리는 양이 균형을 이룬다. forward에서 loss를 배치 평균으로 냈으므로 batch_size로 나눈다. 구현은 원-핫을 따로 만들지 않고 `y_prob`을 복사한 뒤 정답 칸에서만 1을 빼고 batch_size로 나눴다. |
| `log(0)` 방지 | `np.clip(p, 1e-7, 1.0)`으로 했다. `log(p + 1e-7)`은 모든 값을 조금씩 바꿔 backward 식과 어긋나 gradient check에서 실패할 수 있다. |

### 2.4 SGD와 학습 루프

- **gradient 반대 방향으로 이동하는 이유**: gradient는 loss가 가장 크게 늘어나는 방향을 가리키므로, 반대 방향으로 조금 이동하면 loss가 줄어든다. `W -= lr × dW`, baseline 학습률은 0.1.
- **파라미터를 제자리에서 갱신해야 하는 이유**: `model.params`의 배열과 Affine 계층의 `self.W`, `self.b`는 같은 배열 객체를 공유한다. `params[key] = params[key] - ...`처럼 새 배열을 대입하면 딕셔너리만 새 배열을 가리키고 계층은 예전 가중치로 계속 계산해 loss가 줄지 않는다. 그래서 `params[key] -= self.lr * grads[key]`로 배열 내용을 직접 바꿨다. (`test_update_is_in_place` 통과)

```diff
- params[key] = params[key] - self.lr * grads[key]   # 새 배열 → 계층은 옛 가중치를 계속 사용
+ params[key] -= self.lr * grads[key]                # 같은 배열을 제자리에서 갱신
```

**한 미니배치에서 실행한 네 단계**

| 단계 | 호출 | 결과 |
| :---: | :--- | :--- |
| 1️⃣ Forward | `model.forward(x_batch, train=True)` | logits `(B, 10)`, 각 계층이 backward용 값 저장 |
| 2️⃣ Loss | `criterion.forward(logits, y_batch)` | loss 스칼라, `y_prob`, `y_true` 저장 |
| 3️⃣ Backward | `model.backward(criterion.backward())` | `model.grads` (dW1, db1, dW2, db2) 채움 |
| 4️⃣ Update | `optimizer.update(model.params, model.grads)` | 파라미터 4개 제자리 갱신 |

- 가중치는 미니배치마다(1 에폭에 약 469번) 갱신되고, loss는 에폭마다 배치 loss 평균 하나를 기록한다.

## 3. 검증 결과

실행 환경: Windows, conda `mnist-nn` 환경, Python 3.12.16, NumPy 2.5.5

| 검증 | 실행 조건 | 결과 | 무엇을 확인했는가 |
| :--- | :--- | :--- | :--- |
| ✅ 작은 배열 단위 테스트 | 각 함수 | Day 1 Forward 13 passed, Day 1~2 26 passed, SGD 4 passed. 노트북 1-1에서 `x (2,2) @ W (2,3) + b`가 기대값 `[[10,12,14],[20,26,32]]`와 일치 | 값과 shape |
| ✅ 초기 loss | `ln(10)`과 비교 | 학습 전 모델, 128장: **2.4359** (ln10 = 2.3026, 정상 범위 2.0~2.8), 첫 샘플 확률 합 1.0 | 출력층 forward |
| ✅ gradient check | 최대 상대 오차 | 통과, **0.00e+00** (허용 1e-6) | backward 수학적 일치 |
| ✅ 학습 Smoke | 인공 데이터, Adam lr 0.001, 5 epochs | loss 1.650 → 0.007, 모든 파라미터 변화 True. Smoke 테스트 6개 통과 | 네 단계 연결과 parameter 변화 |
| ✅ 전체 테스트 | `pytest tests/ -v` | **36 passed** | 전체 불변조건 |

- gradient check의 상대 오차가 정확히 0으로 나온 이유: 제공 코드 `gradient_check`는 수치 미분과 역전파 gradient의 절대 차이가 `atol = 1e-8` 이하이면 상대 오차를 0으로 처리한다. 검사한 위치가 모두 이 기준 안에 들어왔다는 뜻이다.
- 노트북 2-1에서 `dx (4,784) == x`, `dW (784,128) == W`, `db (128,) == b`의 shape를 확인했다.

> [!WARNING]
> 인공 데이터 정확도 검사는 학습 연결을 확인하는 테스트일 뿐 MNIST 성능 목표가 아닙니다.

## 4. MNIST 실행 관찰

| 항목 | 값 |
| :--- | ---: |
| hidden size | 128 |
| optimizer / learning rate | SGD / 0.1 |
| epochs / batch size | 10 / 128 |
| 파라미터 수 | 101,770 |
| 첫 epoch loss | 0.4561 |
| 마지막 epoch loss | **0.0903** |
| 관찰한 정확도 | **시험 데이터 97.05%** (학습 전 9.87%) |
| 실행 시간 | 14.0초 (CPU, 10 epochs) |

```mermaid
xychart-beta
    title "시험 데이터 정확도 (%)"
    x-axis ["학습 전", "학습 후 (10 epochs)"]
    y-axis "정확도 (%)" 0 --> 100
    bar [9.87, 97.05]
```

```mermaid
pie showData title 파라미터 101,770개 구성
    "W1 (784×128)" : 100352
    "W2 (128×10)" : 1280
    "b1 (128,)" : 128
    "b2 (10,)" : 10
```

<sub>파라미터의 약 98.6%가 입력층 가중치 W1에 몰려 있다.</sub>

![baseline loss curve](images/baseline_loss.png)

- loss는 1→2 에폭에서 0.4561 → 0.2478로 크게 줄고, 이후 완만하게 줄어 0.0903에서 끝났다. 최솟값에 가까울수록 gradient가 작아져 갱신 폭이 줄어드는 경사 하강법의 모양과 같다.
- 첫 epoch loss(0.4561)는 학습 전 loss가 아니라 첫 에폭 동안 469개 미니배치 loss의 평균이다. 첫 에폭 안에서 이미 가중치가 469번 갱신되었으므로 초기 loss(약 2.4)보다 훨씬 작다.

### 학습 전후 예측 변화

학습 전 모델은 시험 데이터 정확도 9.87%로 10개 클래스 중 무작위로 고르는 수준이었고, 학습 후 97.05%가 되었다. 시험 이미지 10장으로 비교하면 다음과 같다.

| 이미지 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 맞힌 수 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **정답** | 7 | 2 | 1 | 0 | 4 | 1 | 4 | 9 | 5 | 9 | |
| 학습 전 | 🟥 3 | 🟩 2 | 🟥 2 | 🟥 3 | 🟥 2 | 🟥 2 | 🟥 2 | 🟥 2 | 🟥 1 | 🟥 0 | **1 / 10** |
| 학습 후 | 🟩 7 | 🟩 2 | 🟩 1 | 🟩 0 | 🟩 4 | 🟩 1 | 🟩 4 | 🟩 9 | 🟥 6 | 🟩 9 | **9 / 10** |

<sub>🟩 정답 · 🟥 오답. 학습 후에는 5를 6으로 예측한 1장만 틀렸다.</sub>

## 5. 오류와 해결 과정

| # | 시점 | 발견 경로 | 한 줄 요약 |
| :---: | :---: | :---: | :--- |
| 1 | Day 1 | 🔍 코드 리뷰 | softmax를 행별이 아니라 배치 전체로 계산, loss 대신 확률 반환 |
| 2 | Day 2 | 🔍 코드 리뷰 | 숫자 레이블 `(B,)`을 원-핫 `(B,10)`처럼 빼서 브로드캐스트 에러 |
| 3 | Day 3 | 🧪 테스트 실패 | `optimizer.update()` 인자 개수 착각으로 Smoke 테스트 6개 실패 |

### 5.1 🐞 `SoftmaxWithLoss.forward`가 loss 대신 확률 배열을 반환 (Day 1, 코드 리뷰)

| 항목 | 내용 |
| :--- | :--- |
| **증상** | `SoftmaxWithLoss.forward`가 loss 대신 확률 배열을 반환. 최댓값과 합을 배치 전체에서 하나만 구함 |
| **처음 세운 가설** | softmax 식 `exp(a) / Σexp(a)`를 그대로 옮기면 배치 입력에서도 동작하고, overflow 방지는 배열 전체의 최댓값을 한 번 빼면 된다 |
| **확인한 최소 입력** | logits `(2,3)` = `[[2.0,1.0,0.1],[0.5,2.5,1.0]]`, y_true `[0,2]` |
| **실제 원인** | ① `np.max`, `np.sum`에 `axis=1, keepdims=True`가 없어 행별 계산이 안 됨<br>② `tmp = logits - max` 후 `exp(logits - tmp)`로 최댓값을 두 번 뺌(결과가 max가 됨)<br>③ 3~4단계(저장, 정답 칸 선택, clip, 평균)가 빠져 확률을 반환 |
| **수정 후 검증** | ✅ logits가 모두 0이면 loss 2.302585(= ln10), logits 1000에서도 nan 없이 행 합 1, Forward 테스트 통과 |

### 5.2 🐞 `SoftmaxWithLoss.backward`의 브로드캐스트 에러 (Day 2, 코드 리뷰)

| 항목 | 내용 |
| :--- | :--- |
| **증상** | `y_prob - y_true`가 `(B,10) - (B,)`라 브로드캐스트 에러, B가 10이면 에러 없이 틀린 값 |
| **처음 세운 가설** | `self.y_true`가 정답이니 `y_prob`에서 바로 빼면 `y_prob - one_hot`이 된다 |
| **확인한 최소 입력** | y_prob `(2,3)`, y_true `[0,2]` |
| **실제 원인** | `y_true`는 원-핫 `(B,10)`이 아니라 숫자 레이블 `(B,)`. 두 번째 시도에서는 `np.arange(batch_size - 1)`로 마지막 샘플이 빠지고, 정답 칸을 빼지 않고 꺼내서 반환 shape가 `(B,)`가 됨 |
| **수정 후 검증** | ✅ 복사 → `y_prob[np.arange(B), y_true] -= 1` → `/ B`. dx 합이 0에 가까움, Backward 테스트와 gradient check 통과 |

> [!CAUTION]
> B가 우연히 10이면 `(10,10) - (10,)`이 에러 없이 계산되어 **틀린 값이 조용히 나온다.** shape 에러가 나지 않는다고 맞는 코드는 아니다.

### 5.3 🐞 Smoke 테스트 6개 실패: `update()` 인자 개수 (Day 3, 테스트 실패)

| 항목 | 내용 |
| :--- | :--- |
| **증상** | 1차 `TypeError: SGD.update() missing 2 required positional arguments: 'params' and 'grads'`<br>2차 `takes 3 positional arguments but 4 were given` |
| **처음 세운 가설** | 1차: optimizer가 갱신할 대상을 이미 알고 있어 인자 없이 부르면 된다.<br>2차: 모델 전체를 함께 넘겨야 갱신할 수 있다 |
| **확인한 최소 입력** | traceback이 가리킨 `training.py:83`의 호출 줄과 `def update(self, params, grads)` 정의 |
| **실제 원인** | `update`는 `params`, `grads` 두 개를 받는다. 메서드 호출 시 `self`는 Python이 자동으로 넣으므로 직접 넘길 인자는 두 개뿐 |
| **수정 후 검증** | ✅ `optimizer.update(model.params, model.grads)`로 수정, Smoke 테스트 6개 통과 |

## 6. 참고와 AI 사용 기록

> [!IMPORTANT]
> **AI에게 완성 코드를 받은 부분은 `SoftmaxWithLoss.forward` 3~4단계(저장, 정답 칸 선택, clip, 평균) 한 곳뿐이다.** 나머지 코드는 직접 작성한 뒤 리뷰를 받아 직접 수정했다.

| 출처 | 질문·참고 내용 | 내가 먼저 시도한 것 | 직접 검증한 방법 |
| :--- | :--- | :--- | :--- |
| 📘 교재 1~3장 | NumPy 브로드캐스트, 퍼셉트론, 활성화 함수, 행렬 곱 순전파, softmax overflow 대책, 배치 처리 | 교재 읽고 개념 정리 | `Affine.forward`, `ReLU.forward` 직접 구현, Forward 테스트 |
| 📘 교재 4.1~4.5 | 교차 엔트로피, 미니배치, 배치용 교차 엔트로피(`y[np.arange(B), t]`), 수치 미분, 기울기, 경사 하강법, 학습 알고리즘 | 교재 읽고 개념 정리 | loss·gradient check·학습 루프 결과로 확인 |
| 📘 교재 6.1 | SGD 클래스와 갱신 식 | 교재 코드와 docstring 비교 | `test_sgd.py`의 in-place 테스트 |
| 🤖 AI (Claude) | 개념 질문: 편향, 활성화 함수, softmax, logits, axis/keepdims, gradient, 역전파 흐름, 대입과 복사의 차이 | 교재를 먼저 읽고 이해가 안 된 부분을 질문 | 작은 배열로 직접 실행해 shape와 값 확인 |
| 🤖 AI (Claude) | `ReLU.forward`, `ReLU.backward`, `Affine.forward` 코드 리뷰 | 직접 작성 후 리뷰 요청. 입력 x 직접 수정, `self.w` 이름, `.copt()` 오타를 지적받음 | 직접 수정 후 Forward·Backward 테스트 |
| 🤖 AI (Claude) ⚠️ | **`SoftmaxWithLoss.forward` 3~4단계(저장, 정답 칸 선택, clip, 평균)는 완성 코드를 받음.** 1~2단계는 직접 작성 후 오류를 지적받아 수정 | 1~2단계 직접 작성 ([5.1](#51--softmaxwithlossforward가-loss-대신-확률-배열을-반환-day-1-코드-리뷰)) | logits가 모두 0일 때 ln10, 줄마다 예시 배열로 값 추적, Forward 테스트 |
| 🤖 AI (Claude) | `SoftmaxWithLoss.backward`, `Affine.backward`: 식의 의미와 shape 설명, 작성한 코드 리뷰 | 직접 작성 ([5.2](#52--softmaxwithlossbackward의-브로드캐스트-에러-day-2-코드-리뷰)), 리뷰 후 직접 수정 | Backward 테스트, gradient check |
| 🤖 AI (Claude) | `SGD.update`, `train()`: 제자리 갱신의 이유와 네 단계 설명 | 직접 작성 | SGD 테스트, Smoke 테스트([5.3](#53--smoke-테스트-6개-실패-update-인자-개수-day-3-테스트-실패)) |
| 🤖 AI (Claude) | conda 환경 설정, VS Code 노트북 커널 연결 | 에러 메시지 공유 | `python --version` 3.12.16, 전체 테스트 36 passed |

## 7. 회고

### ✅ 이제 코드와 shape로 설명할 수 있는 개념

- 순전파부터 역전파, 갱신까지 전체 shape 흐름과, 순전파 값과 역전파 값의 shape가 짝을 이루는 이유
- softmax의 max-shift와 `axis=1, keepdims=True`가 필요한 이유
- `(y_prob - one_hot) / B`의 의미(지금 확률 - 목표 확률)
- 대입과 복사의 차이: backward에서는 원본을 지키려고 복사하고, SGD에서는 원본을 바꾸려고 제자리 연산을 쓴다

### 🤔 아직 설명하기 어려운 개념

- 연쇄법칙으로 Affine·ReLU의 backward 식을 직접 유도하는 과정 (교재 5장을 건너뛰고 과제 문서의 식과 shape로 이해함)
- softmax와 교차 엔트로피를 묶어 미분하면 `y - t`가 되는 증명
- 자연로그와 `-ln(1/10) = ln(10)` 같은 로그의 성질 (처음에 ln이 무엇인지 몰랐음)
- loss 감소가 일반화 성능을 보장하지 않는 이유와 오버피팅 (훈련 loss와 시험 정확도를 따로 봐야 함)

### 🔁 다시 구현한다면 먼저 확인할 것

- [ ] docstring의 입력·출력 shape와 인자 (특히 레이블이 원-핫인지 숫자인지, 메서드 인자 개수)
- [ ] 배열을 복사할지 제자리에서 바꿀지
- [ ] 인덱싱 범위 (`np.arange(n)`은 0 ~ n-1)
- [ ] 행별 계산에는 `axis=1, keepdims=True`를 짝으로 쓰기
