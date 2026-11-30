# 학습 로그

매일 종료 전에 짧게 기록합니다. 동료 코드나 AI의 구현 제안을 보기 전에는 내가 시도한 내용을 먼저 남기세요.

## Day 1 - 2026-11-28

### 오늘 직접 구현한 것

- `Affine.forward`, `ReLU.forward`, `SoftmaxWithLoss.forward`

### 오늘 확인한 shape와 수식

- 입력/출력 shape: x `(B, 784)` → Affine1 `(B, 128)` → ReLU `(B, 128)` → Affine2 `(B, 10)` → loss(숫자 하나). b는 `(128,)`이고 broadcasting으로 모든 행에 더해짐.
- 손으로 확인한 계산: x=`[[1,2],[3,4]]`, W=`[[1,2,3],[4,5,6]]`, b=`[1,0,-1]` → `[[10,12,14],[20,26,32]]`. y_prob=`[[.7,.2,.1],[.3,.6,.1]]`, y_true=`[0,1]` → 정답 확률 `[0.7, 0.6]`, loss 0.434.
- 반드시 성립해야 하는 조건: 확률의 행 합은 1. logits가 전부 같으면 loss = ln(10) ≈ 2.3026. 실제 MNIST 128장의 초기 loss는 2.4359.

### 막힌 지점과 해결 과정

- 증상: `Affine.forward`에서 ValueError. `ReLU.forward`에서 AttributeError. softmax 결과의 행 합이 1이 아님.
- 내가 세운 가설: 곱하기니까 `*`. b의 shape는 `(B, 128)`. mask는 `bool(x <= 0)`.
- 시도 1: `x * self.W + self.b` → shape (2,2)와 (2,3)이 안 맞아 실패. `@`로 바꿔 통과.
- 시도 2: ReLU에서 `self.x`를 썼는데 ReLU에는 `self.x`가 없었음. 매개변수 `x`로 고치고 `bool()`을 뺌. softmax는 분모를 logits의 합으로 써서 틀렸고 exp 값의 합으로 고침. `~log`는 `-log`로, `/B`는 `np.mean`으로.
- 해결 또는 다음 확인 항목: `selfcheck --day 1` 13 passed. `y_prob[np.arange(B), y_true]`가 어떻게 정답 칸만 뽑는지는 Day 2에서 또 막힘.

### 참고 기록

| 출처(교재·동료·AI) | 무엇을 참고했는가 | 내 코드에서 검증한 방법 |
| --- | --- | --- |
| 교재 3장, 4.2절 | 행렬 곱, softmax, cross entropy | 손계산 값과 단위 테스트 비교 |
| AI (Claude) | 예측 질문에 내가 먼저 답하고 피드백 받음. `*`와 `@` 차이, broadcasting, bool 인덱싱, `keepdims`, clip 쓰는 이유. 내 코드 오류 메시지 해석 | 작은 배열로 직접 계산, 단위 테스트 13개 |

### 코드 없이 답할 질문 3개

1. Affine.forward가 입력 x를 저장해야 하는 이유는?
   backward에서 `dW = x.T @ dout`을 계산할 때 forward 때의 x가 필요해서.
2. logits와 확률은 어떻게 다른가?
   logits는 softmax 적용 전 값(음수 가능, 합 제한 없음), 확률은 적용 후 값(0~1, 행 합 1).
3. 모든 logits가 같을 때 loss가 ln(10)인 이유는?
   확률이 전부 1/10이 돼서 `-log(1/10) = ln(10)`. 처음엔 "학습이 안 돼서"라고 답했는데 그건 이유가 아니라 이 값이 뜻하는 것이었음.

## Day 2 - 2026-11-30

### 오늘 직접 구현한 것

- `SoftmaxWithLoss.backward`, `ReLU.backward`, `Affine.backward`

### 오늘 확인한 shape와 수식

- 입력/출력 shape: gradient는 원래 값과 shape가 같음. dlogits `(B, 10)`, dW `(784, 128)`, db `(128,)`, dx `(B, 784)`.
- 손으로 확인한 계산: y_prob=`[[.7,.2,.1],[.3,.6,.1]]`, y_true=`[0,1]` → dx=`[[-0.15,0.1,0.05],[0.15,-0.2,0.05]]`. x=`[[1,2],[3,4]]`, W=`[[1,2,3],[4,5,6]]`, dout=`[[1,0,0],[0,1,0]]` → dW=`[[1,3,0],[2,4,0]]`, db=`[1,1,0]`, dx=`[[1,4],[2,5]]`.
- 반드시 성립해야 하는 조건: softmax gradient의 합은 0. ReLU는 forward 입력이 0 이하였던 칸의 gradient가 0. 수치 미분과 backward가 일치(차이 1e-11 수준).

### 막힌 지점과 해결 과정

- 증상: `SoftmaxWithLoss.backward` 값 불일치. `Affine.backward`에서 `assert (4, 784) == (128,)`, gradient check는 ReLU 줄에서 에러.
- 내가 세운 가설: 정답 칸은 확률이 가장 큰 칸. 정답 칸 gradient가 음수면 logit을 올릴 때 loss가 커짐(반대였음). `np.arange(2)`는 배열의 값 `10, 11, 12`를 꺼냄(배열과 상관없이 `[0 1]`이었음).
- 시도 1: `y_prob_copy = self.y_prob`, `max(y_prob_copy) - 1` → `=`로는 복사가 안 되고, 정답 칸은 y_true로 찾아야 함.
- 시도 2: `batch_size = self.y_prob[0]` → 첫 행이 나옴. 행 수는 `.shape[0]`. 세 번째에 통과. Affine은 db와 dx 식 자리를 바꿔 써서 고침.
- 해결 또는 다음 확인 항목: `dx[np.arange(B), y_true] -= 1`이 계속 이해가 안 돼서 연습 파일을 따로 만들어 예측하고 실행해 봄(24줄 중 20줄 맞음). 그 뒤 `ReLU.backward`는 한 번에 통과. `selfcheck --day 2` 26 passed. 에러는 ReLU 줄에서 났는데 원인은 Affine이었음.

### 참고 기록

| 출처(교재·동료·AI) | 무엇을 참고했는가 | 내 코드에서 검증한 방법 |
| --- | --- | --- |
| 교재 4.3절, 5장 | 수치 미분, 계산 그래프, 각 계층의 역전파 | 손계산 값과 단위 테스트 비교 |
| AI (Claude) | 예측 질문에 내가 먼저 답하고 피드백 받음. `a = b`와 `.copy()`, `[0]`과 `.shape[0]`, `np.arange`, 짝짓기 인덱싱, axis, db를 더하는 이유. 내 코드 오류 해석 | 인덱싱 연습 파일을 예측하고 실행, 단위 테스트, gradient check |

### 코드 없이 답할 질문 3개

1. dW, db, dx의 shape는 각각 무엇과 같아야 하는가?
   W, b, x와 각각 같아야 함. 전치는 그 shape가 나오게 곱하려고 하는 것.
2. ReLU backward에서 gradient가 0이 되는 위치는?
   forward 때 x가 0 이하였던 칸(mask가 True인 칸). 조금 움직여도 출력이 계속 0이라 변화량이 0.
3. gradient check는 어떤 두 gradient를 비교하는가?
   수치 미분과 backward. 서로 다른 방법으로 구한 두 값이 같으면 backward 식이 맞다고 볼 수 있음.

## Day 3 - 2026-11-30

### 오늘 직접 구현한 것

- `SGD.update`, `train()`의 Forward, Loss, Backward, Update 연결

### 오늘 확인한 shape와 수식

- 입력/출력 shape: x_batch `(128, 784)` → logits `(128, 10)` → loss(숫자 하나) → dlogits `(128, 10)` → grads는 params와 같은 key, 같은 shape.
- 손으로 확인한 계산: `param -= lr * grad`. f(x)=x², x=3에서 20걸음: lr 0.1 → 0.035, lr 1.1 → 115(발산), lr 0.0001 → 2.988(거의 제자리).
- 반드시 성립해야 하는 조건: update 뒤에도 레이어와 params가 같은 배열이어야 함. 첫 loss는 ln(10) 근처. 학습하면 loss가 줄고 파라미터가 실제로 바뀌어야 함.

### 막힌 지점과 해결 과정

- 증상: `train()`에서 SyntaxError, 고친 뒤 TypeError.
- 내가 세운 가설: 값을 넘길 때 `model.backward() = criterion.backward()`로 쓰면 됨. loss를 미분하니까 `criterion.backward(loss)`. Backward와 Update 순서를 바꾸면 에러가 남(실제로는 에러 없이 한 배치 전 gradient로 갱신됨).
- 시도 1: `criterion(logits, y_batch)`, `optimizer(...)`, `model.backward() = ...` → 메서드 이름이 빠졌고 넘길 값은 괄호 안에 써야 함.
- 시도 2: `model.backward(criterion.backward(loss))` → `takes 1 positional argument but 2 were given`. 1개는 self. backward는 forward가 저장한 확률과 정답을 쓰니까 인자가 없음.
- 해결 또는 다음 확인 항목: 세 번째에 통과. Smoke 6개, 전체 36 passed. MNIST baseline 1회: loss 0.4561에서 0.0903, 테스트 정확도 9.87%에서 97.05%.

### 참고 기록

| 출처(교재·동료·AI) | 무엇을 참고했는가 | 내 코드에서 검증한 방법 |
| --- | --- | --- |
| 교재 4.4절, 6.1절 | 경사 하강법, SGD | 단위 테스트 4개 |
| AI (Claude) | 예측 질문에 내가 먼저 답하고 피드백 받음. 제자리 갱신과 새 배열 대입의 차이, lr 크기의 영향, 내 코드 오류 해석. REPORT.md와 이 로그는 내 문답 기록으로 AI가 초안을 정리 | 작은 배열 실행 결과 비교, Smoke 테스트, MNIST baseline |

### 코드 없이 답할 질문 3개

1. SGD가 파라미터 배열을 제자리에서 갱신해야 하는 이유는?
   레이어가 params와 같은 배열을 들고 있어서. 새 배열을 대입하면 레이어는 옛 배열을 계속 봐서 loss가 안 줄어듦.
2. Forward, Loss, Backward, Update가 이 순서인 이유는?
   backward는 forward가 저장해 둔 값(x, mask, 확률과 정답)을 쓰고 update는 backward가 채운 grads를 써서.
3. loss 감소가 일반화 성능까지 보장하지 않는 이유는?
   loss는 학습에 쓴 데이터로 잰 값이라, 훈련 데이터를 외우기만 해도 줄어듦(과적합). 처음 보는 데이터도 맞히는지는 테스트 데이터로 따로 봐야 함. 이번엔 테스트 정확도 97.05%로 확인.
