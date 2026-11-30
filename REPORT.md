# REPORT - NumPy 신경망으로 손글씨 숫자 인식

코드를 길게 복사하지 말고, 구현할 때 판단한 내용과 검증 근거를 작성하세요.

## 0. 팀 정보

| 반 | 팀명 | 팀원 | 구현·리뷰 방식 |
| --- | --- | --- | --- |
| 302 | 4 | 조성준 | 개인 브랜치에서 전체 구현. 함수 하나 통과할 때마다 커밋하고 Day마다 PR로 병합 |

## 1. 전체 학습 흐름

실제 실행한 batch의 shape를 채우세요.

```text
x_batch                       (128, 784)
-> Affine 1                   (128, 128)
-> ReLU                       (128, 128)
-> Affine 2 / logits          (128, 10)
-> SoftmaxWithLoss            scalar

loss
-> dlogits                    (128, 10)
-> Affine 2 backward          dW2 (128, 10) / db2 (10,) / dx (128, 128)
-> ReLU backward              (128, 128)
-> Affine 1 backward          dW1 (784, 128) / db1 (128,) / dx (128, 784)
-> optimizer update           W1, b1, W2, b2 제자리 갱신
```

`Forward -> Loss -> Backward -> Update`가 이 순서여야 하는 이유를 설명하세요.

뒤 단계가 앞 단계 결과를 받아서 쓰기 때문.

- Loss는 Forward가 만든 logits가 있어야 계산됨
- Backward는 Forward와 Loss 때 저장해 둔 값을 씀 (Affine의 x, ReLU의 mask, SoftmaxWithLoss의 확률과 정답)
- Update는 Backward가 채운 grads를 씀

Backward 안에서는 층을 forward 반대 순서로 부름. 각 층은 자기 출력의 gradient(dout)를 받아야 입력의 gradient(dx)를 구할 수 있고, 그 dx가 앞 층의 dout이 됨. 층 내부 코드가 역순인 건 아니고 network.py가 층을 부르는 순서만 뒤집음.

Backward와 Update 순서를 바꾸면 에러가 날 줄 알았는데 에러는 안 남. grads가 0으로 초기화돼 있어서 첫 배치는 변화가 없고, 그 뒤로는 한 배치 전 gradient로 갱신됨.

## 2. 핵심 구현

### 2.1 Affine

- `x @ W + b`에서 각 배열의 shape:
  x `(B, 784)`, W `(784, 128)`, b `(128,)`, 출력 `(B, 128)`. `(a, b) @ (b, c) = (a, c)`라서 x의 열 수와 W의 행 수(784)가 같아야 함. b는 뉴런마다 하나라 B 차원이 없고 broadcasting으로 모든 행에 더해짐. 처음엔 b도 `(B, 128)`인 줄 알았음.
- `dW = x.T @ dout`이 되는 이유:
  gradient는 원래 값과 shape가 같아야 해서 dW는 `(784, 128)`. 가진 건 x `(B, 784)`와 dout `(B, 128)`인데 곱해서 `(784, 128)`이 나오는 건 `x.T @ dout`뿐임. `dout.T @ x`는 `(128, 784)`가 나와서 안 맞음. dx도 같은 식으로 `dout @ W.T` = `(B, 784)`.
- `db`를 batch 방향으로 합산하는 이유:
  b 하나가 forward에서 B개 샘플 전부에 더해졌으니까, 그 B개에서 돌아온 gradient를 다 더해야 b 하나의 gradient가 됨. `np.sum(dout, axis=0)`을 하면 B축이 사라져서 `(128,)`, b와 shape가 같아짐.
- forward 입력을 저장해야 하는 이유:
  backward에서 `dW = x.T @ dout` 계산할 때 써야 해서. forward의 지역 변수는 함수가 끝나면 없어지니까 `self.x`에 넣어 둠.

### 2.2 ReLU

- forward에서 저장한 mask:
  `self.mask = x <= 0`. x와 같은 shape의 bool 배열이고 0 이하인 칸이 True. mask는 표시만 한 거고 실제로 0을 넣는 줄은 `out[self.mask] = 0`. x 원본이 안 바뀌게 `x.copy()`에다 씀.
- backward에서 gradient가 0이 되는 위치와 이유:
  forward 때 x가 0 이하였던 칸(mask가 True인 칸). 그 칸은 x를 조금 움직여도 출력이 계속 0이라 변화량이 0임. 양수였던 칸은 출력이 입력 그대로라 기울기 1, dout이 그대로 지나감. 어느 칸이 0인지 forward의 mask에 이미 있어서 그걸 다시 씀.

### 2.3 SoftmaxWithLoss

- logits와 확률의 차이:
  logits는 softmax 적용 전 값, 확률은 적용 후 값. logits는 음수도 되고 합도 제각각인데 확률은 0~1이고 한 행의 합이 1. 크기 순서는 안 바뀌어서 argmax는 logits에 바로 써도 됨.
- max-shift를 적용한 이유:
  `exp(1000)`은 inf가 됨. 행마다 최댓값을 빼면 `[1000, 1001, 1002]`가 `[-2, -1, 0]`이 돼서 괜찮음. `exp(z - c) = exp(z) / exp(c)`라 분자 분모에서 약분돼서 확률은 그대로.
- 모든 logits가 같을 때 loss가 `ln(10)`인 이유:
  logits가 같으면 확률이 전부 1/10이고 `-log(1/10) = ln(10) ≈ 2.3026`. 찍는 모델의 loss라서 학습 시작 직후 loss가 이 근처면 forward는 정상. 처음엔 "학습이 안 돼서"라고 답했는데 그건 이유가 아니라 이 값이 뜻하는 것이었음.
- gradient가 `(확률 - 정답 one-hot) / batch_size`가 되는 의미:
  정답 칸은 `확률 - 1`이라 음수, 오답 칸은 양수. 음수면 그 logit을 올릴 때 loss가 줄어듦(처음엔 반대로 알았음). 그래서 정답 점수는 올리고 오답 점수는 내리는 방향. 한 행의 합은 0. `/ batch_size`는 forward에서 평균을 냈기 때문. 코드는 확률을 `.copy()`한 다음 `dx[np.arange(B), y_true] -= 1`로 샘플마다 정답 칸 하나만 1을 뺌. `self.y_prob`를 직접 고치면 forward 기록이 망가져서 복사함.

### 2.4 SGD와 학습 루프

- gradient 반대 방향으로 이동하는 이유:
  gradient가 양수면 올릴 때 loss가 커지니까 내려야 하고, 음수면 올려야 함. 둘 다 gradient 반대 방향이라 `param -= lr * grad`. lr은 한 걸음 크기인데 너무 크면 최저점을 건너뛰어 발산하고 너무 작으면 거의 안 움직임.
- 파라미터를 제자리에서 갱신해야 하는 이유:
  Affine이 `params` dict 안의 배열을 그대로 `self.W`, `self.b`로 들고 있음. `params[key] = params[key] - ...`로 쓰면 새 배열이 만들어지고 레이어는 옛 배열을 계속 봐서 loss가 안 줄어듦. `-=`는 그 배열에 직접 쓰는 거라 레이어 쪽도 같이 바뀜.
- 한 미니배치에서 실행한 네 단계:
  1. Forward: `model.forward(x_batch, train=True)` → logits `(B, 10)`
  2. Loss: `criterion.forward(logits, y_batch)` → loss. 이때 확률과 정답이 criterion 안에 저장됨
  3. Backward: `model.backward(criterion.backward())` → `model.grads`가 채워짐. `criterion.backward()`는 저장된 확률과 정답만 쓰니까 인자가 없음
  4. Update: `optimizer.update(model.params, model.grads)`

## 3. 검증 결과

| 검증 | 실행 조건 | 결과 | 무엇을 확인했는가 |
| --- | --- | --- | --- |
| 작은 배열 단위 테스트 | 각 함수 | Affine 8, ReLU 5, SoftmaxWithLoss 11, SGD 4 통과 | 값과 shape |
| 초기 loss | `ln(10)`과 비교 | logits 전부 0일 때 2.302585 (= ln(10)). 학습 전 실제 MNIST 128장은 2.4359 | 출력층 forward |
| gradient check | 최대 상대 오차 | 통과, 0.00e+00 (hidden 16, MNIST 8장, 파라미터별 6칸. 차이가 전부 1e-8 미만) | backward 수학적 일치 |
| 학습 Smoke | 인공 데이터 | 1.650 -> 0.007 (1000장, Adam lr 0.001, 5 epoch), 테스트 6개 통과 | 네 단계 연결과 parameter 변화 |
| 전체 테스트 | `pytest tests/ -v` | 36 passed | 전체 불변조건 |

인공 데이터 정확도 검사는 학습 연결을 확인하는 테스트일 뿐 MNIST 성능 목표가 아닙니다.

gradient check는 hidden 128 모델에 128장을 넣고 따로 재 봄. 파라미터마다 gradient가 가장 큰 칸을 골라 수치 미분 `(loss(param + eps) - loss(param - eps)) / (2 * eps)` 값과 backward 값을 비교했고 차이는 1e-11 정도였음 (`python tools/plot_report.py`).

| 파라미터 | 위치 | 수치 미분 | backward | 차이 |
| --- | --- | --- | --- | --- |
| W1 | [406, 8] | +0.0539792953 | +0.0539792952 | 1.1e-11 |
| b1 | [16] | +0.0489493341 | +0.0489493341 | 6.8e-12 |
| W2 | [46, 0] | -0.0969235269 | -0.0969235269 | 6.9e-12 |
| b2 | [2] | +0.1047362759 | +0.1047362759 | 1.6e-11 |

## 4. MNIST 실행 관찰

| 항목 | 값 |
| --- | --- |
| hidden size | 128 |
| optimizer / learning rate | SGD / 0.1 |
| epochs / batch size | 10 / 128 |
| 파라미터 수 | 101,770 |
| 첫 epoch loss | 0.4561 |
| 마지막 epoch loss | 0.0903 |
| 관찰한 정확도 | 97.05% (test 10,000장) |
| 실행 시간 | 약 191초 |

정확도는 실행 상태를 관찰하기 위한 값이며 제출 통과 기준이 아닙니다. 학습 전후 예측이 어떻게 달라졌는지 한두 문장으로 적으세요.

학습 전 테스트 정확도는 9.87%로 찍는 수준이었고 10 epoch 뒤 97.05%. loss는 처음에 빨리 줄고(epoch 1에서 2 사이 0.21) 갈수록 느려짐(epoch 9에서 10 사이 0.008). 잘 맞힐수록 `확률 - 정답`이 작아져서 gradient도 작아지기 때문.

![MNIST baseline 학습 loss](figures/loss_curve.png)

연한 선은 배치 하나의 loss, 진한 선은 epoch 평균. 첫 배치의 loss는 2.38로 ln(10) 근처에서 시작하고 첫 epoch 안에서 대부분 내려감. 표의 "첫 epoch loss 0.4561"은 그 epoch의 평균이라 출발점보다 훨씬 낮음.

97.05%는 돌릴 때마다 똑같이 나옴. 가중치 초기화(`TwoLayerNet(seed=0)`)와 배치를 섞는 순서(`train(seed=0)`)가 둘 다 seed 0으로 고정돼 있어서, 같은 식으로 구현하면 같은 값에 도착함. seed를 하나씩 바꿔서 다시 학습해 보니 소수점 아래가 달라졌음.

| 모델 seed | 학습 seed | 첫 epoch loss | 마지막 epoch loss | 관찰한 정확도 |
| --- | --- | --- | --- | --- |
| 0 | 0 (baseline) | 0.4561 | 0.0903 | 97.05% |
| 1 | 0 | 0.4541 | 0.0902 | 97.20% |
| 0 | 1 | 0.4560 | 0.0907 | 96.95% |

## 5. 오류와 해결 과정

| 증상 | 처음 세운 가설 | 확인한 최소 입력 | 실제 원인 | 수정 후 검증 |
| --- | --- | --- | --- | --- |
| Affine.forward에서 `ValueError` (shape (2,2)와 (2,3)) | 곱하기니까 `x * self.W` | x `(2,2)`, W `(2,3)` 손계산 | `*`는 같은 자리끼리 곱. 행렬 곱은 `@` | Affine forward 테스트 4개 통과 |
| SoftmaxWithLoss.backward 값 불일치 | 정답 칸은 확률이 가장 큰 칸이라 `max(...) - 1` | y_prob `[[.7,.2,.1],[.3,.6,.1]]`, y_true `[0,1]` | 정답 칸은 y_true로 찾아야 함. `a = b`는 복사가 안 됨. `y_prob[0]`은 첫 행이고 행 수는 `.shape[0]` | 기대값 `[[-0.15,0.1,0.05],[0.15,-0.2,0.05]]`, 합 0, 테스트 11개 통과 |
| gradient check 중 ReLU 줄(`activations.py:59`)에서 shape 에러, Affine 테스트는 `assert (4, 784) == (128,)` | db와 dx 식을 서로 바꿔 씀 | x `(2,2)`, W `(2,3)`, dout `[[1,0,0],[0,1,0]]` | Affine.backward에서 db와 dx 자리가 바뀜. 에러는 ReLU에서 났는데 원인은 Affine이었음 | dW `[[1,3,0],[2,4,0]]`, db `[1,1,0]`, dx `[[1,4],[2,5]]`, Affine 8개와 gradient check 2개 통과 |
| train()에서 `SyntaxError: cannot assign to function call` | 값을 넘기려고 `model.backward() = criterion.backward()` | 해당 줄 | 넘길 값은 괄호 안에 써야 함. `criterion(...)`, `optimizer(...)`처럼 메서드 이름도 빠뜨림 | 다음 오류로 진행 |
| train()에서 `TypeError: backward() takes 1 positional argument but 2 were given` | loss를 미분하니까 `criterion.backward(loss)` | 해당 줄 | 1개는 self. backward는 forward가 저장한 확률과 정답을 쓰니까 인자가 없음 | Smoke 6개, 전체 36개 통과 |

## 6. 참고와 AI 사용 기록

| 출처 | 질문·참고 내용 | 내가 먼저 시도한 것 | 직접 검증한 방법 |
| --- | --- | --- | --- |
| 교재 『밑바닥부터 시작하는 딥러닝 1』 3장, 4.2~4.4절, 5장, 6.1절 | 행렬 곱, softmax와 cross entropy, 수치 미분, 각 계층의 역전파, SGD | 읽은 뒤 예측 질문에 먼저 답함 | 손계산 값을 단위 테스트 기대값과 비교 |

## 7. 회고

- 이제 코드와 shape으로 설명할 수 있는 개념: Affine forward와 backward를 `(a, b) @ (b, c) = (a, c)`로 맞추는 법, ReLU가 mask를 backward에서 다시 쓰는 이유, softmax gradient가 `확률 - 정답`인 것, 파라미터를 제자리에서 갱신해야 하는 이유.
- 아직 설명하기 어려운 개념: `dW = x.T @ dout`은 shape로는 맞추겠는데 chain rule로 유도는 못 함. `dx[np.arange(B), y_true]` 같은 인덱싱은 아직 표를 그려 봐야 읽힘. loss가 줄어도 일반화는 별개라는 부분은 책 6.4절을 더 봐야 함.
- 다시 구현한다면 먼저 확인할 것: 코드 쓰기 전에 작은 배열로 shape와 기대값부터 적기. `a = b`가 복사인지 확인하기. 에러가 나면 그 줄보다 그 줄에 값을 넘긴 앞 단계부터 보기. 테스트 돌리기 전에 저장했는지 보기.
