# REPORT - NumPy 신경망으로 손글씨 숫자 인식

코드를 길게 복사하지 말고, 구현할 때 판단한 내용과 검증 근거를 작성하세요.

## 0. 팀 정보

| 반 | 팀명 | 팀원 | 구현·리뷰 방식 |
| --- | --- | --- | --- |
| 302 | 4 | 이서연 | 구현은 책 위주로 확인, AI 에게 리뷰 및 이해도 확인 |

## 1. 전체 학습 흐름

실제 실행한 batch의 shape를 채우세요.

```text
x_batch                       (B, 784)
-> Affine 1                   (B, H)
-> ReLU                       (B, H)
-> Affine 2 / logits          (B, 10)
-> SoftmaxWithLoss            scalar

loss
-> dlogits                    (B, 10)
-> Affine 2 backward          dW2 / db2 / dx
-> ReLU backward              (B, H)
-> Affine 1 backward          dW1 / db1 / dx
-> optimizer update
```

`Forward -> Loss -> Backward -> Update`가 이 순서여야 하는 이유를 설명하세요.
 > backward 할 때 첫 번째 인자 값이 forward 이후의 출력 값을 사용하기 때문이다. update 는 backward 로 나온 dW 값을 사용해서 개선하기 때문

## 2. 핵심 구현

### 2.1 Affine

- `x @ W + b`에서 각 배열의 shape:
> x : (N, D) <br/> 
> W : (D, M) <br/> 
> b : (M,)
- `dW = x.T @ dout`이 되는 이유: @
> chain rule 에 따라 dW 의 값은 x * dout 가 된다. x.T인 이유는 W는 모든 샘플이 같이 쓰기 때문에, 각 샘플이 주는 기울기를 다 더해야 한다.
- `db`를 batch 방향으로 합산하는 이유:
> batch 는 샘플 축 방향인데,b도 모든 샘플이 같이 써서 모든 샘플에 더해야한다
- forward 입력을 저장해야 하는 이유:
> backward 에서 기울기를 계산하는 곳에 필요하기 때문에. backward 는 인자로 dout 만 받기 때문에.

### 2.2 ReLU

- forward에서 저장한 mask:
> 0 이하인 위치를 True 값으로 가지고 있다.
- backward에서 gradient가 0이 되는 위치와 이유:
> 음수일 때 0이 된다. Relu 곡선은 음수 구간에서 평평하기 때문에 음수는 0이 된다.

### 2.3 SoftmaxWithLoss

- logits와 확률의 차이:
- max-shift를 적용한 이유:
- 모든 logits가 같을 때 loss가 `ln(10)`인 이유:
- gradient가 `(확률 - 정답 one-hot) / batch_size`가 되는 의미:

### 2.4 SGD와 학습 루프

- gradient 반대 방향으로 이동하는 이유:
- 파라미터를 제자리에서 갱신해야 하는 이유:
- 한 미니배치에서 실행한 네 단계:

## 3. 검증 결과

| 검증 | 실행 조건 | 결과 | 무엇을 확인했는가 |
| --- | --- | --- | --- |
| 작은 배열 단위 테스트 | 각 함수 |  | 값과 shape |
| 초기 loss | `ln(10)`과 비교 |  | 출력층 forward |
| gradient check | 최대 상대 오차 |  | backward 수학적 일치 |
| 학습 Smoke | 인공 데이터 |  ->  | 네 단계 연결과 parameter 변화 |
| 전체 테스트 | `pytest tests/ -v` |  | 전체 불변조건 |

인공 데이터 정확도 검사는 학습 연결을 확인하는 테스트일 뿐 MNIST 성능 목표가 아닙니다.


## 4. MNIST 실행 관찰

| 항목 | 값 |
| --- | --- |
| hidden size | 128 |
| optimizer / learning rate | SGD / 0.1 |
| epochs / batch size | 10 / 128 |
| 파라미터 수 | 101,770 |
| 첫 epoch loss | 0.4561 |
| 마지막 epoch loss | 2.4359 → 0.4561 → 0.0903 |
| 관찰한 정확도 | 97.05% (test 10,000장) |
| 실행 시간 | 약 2.1s (10 epoch 누적) |

정확도는 실행 상태를 관찰하기 위한 값이며 제출 통과 기준이 아닙니다. 학습 전후 예측이 어떻게 달라졌는지 한두 문장으로 적으세요.

## 5. 오류와 해결 과정

| 증상 | 처음 세운 가설 | 확인한 최소 입력 | 실제 원인 | 수정 후 검증 |
| --- | --- | --- | --- | --- |
| shape mismatch (128,) (1000,) | 파라미터 값 오류 | (128, 10) (1000,) | iterate_minibatches 로 정제된 값이 아닌 원본 값을 넘기고 있었음 | `pytest tests/ -q` 전체 36 passed |
| `SoftmaxWithLoss.backward`에서 `self.y_prob - self.y_true`가 shape 불일치 | dx = 예측 - 정답이므로 `y_prob`에서 `y_true`를 바로 빼면 된다고 생각함 | `y_prob=[[0.1,0.7,0.2],[0.6,0.3,0.1]]`, `y_true=[1,2]`로 손계산 | `y_prob`는 (N, 10), `y_true`는 one-hot이 아닌 레이블 번호 (N,)라서 바로 뺄 수 없음. N=10이면 broadcasting으로 에러 없이 틀린 값이 나옴 | 복사본의 `[np.arange(N), y_true]` 위치에서 1을 뺀 뒤 N으로 나누도록 수정. 손계산 결과 `[[0.05,-0.15,0.10],[0.30,0.15,-0.45]]`, 행 합 0 확인, `pytest tests/ -q` 36 passed |
| `pytest` 수집 단계에서 ERROR 3개, `SyntaxError: invalid decimal literal` (`losses.py` 65줄) | 원인을 몰라 에러 로그 전체를 공유함 | 에러 3개의 import 경로 비교 → 모두 `from losses import SoftmaxWithLoss`에서 실패 | `np.clip(..., 1e - 7, 1.0)`처럼 띄어 쓴 `1e - 7`을 Python이 숫자 하나로 읽지 못함. 원인 하나가 import하는 테스트 파일 3개에서 동시에 드러남 | `1e-7`로 붙여 쓰도록 수정 후 테스트 수집 정상, `pytest tests/ -q` 36 passed |
| `SoftmaxWithLoss.backward` 두 번째 시도에서 `y[self.y_prob[np.arange(batch_size), self.y_true]] -= 1` 실패 | 정답 위치를 고르려면 `y_prob`의 정답 값이 필요하다고 생각함 | 같은 예시 `y_prob=[[0.1,0.7,0.2],[0.6,0.3,0.1]]`, `y_true=[1,2]`에서 안쪽 식 값 확인 → `[0.7, 0.1]` | 위치로 꺼낸 확률 값(실수)을 다시 인덱스로 사용해 IndexError. 같은 코드에서 `batch_size`를 정의하기 전에 사용함 | `batch_size` 정의를 위로 옮기고 `y[np.arange(batch_size), self.y_true] -= 1`로 위치를 직접 지정. `pytest tests/ -q` 36 passed |


## 6. 참고와 AI 사용 기록

| 출처 | 질문·참고 내용 | 내가 먼저 시도한 것 | 직접 검증한 방법 |
| --- | --- | --- | --- |
| 교재 / 동료 / AI |  |  |  |

## 7. 회고

- 이제 코드와 shape으로 설명할 수 있는 개념:
- 아직 설명하기 어려운 개념:
- 다시 구현한다면 먼저 확인할 것:
