# 학습 로그

매일 종료 전에 짧게 기록합니다. 동료 코드나 AI의 구현 제안을 보기 전에는 내가 시도한 내용을 먼저 남기세요.

## Day 1 - 2026-11-28 (교재 학습 2026-11-26 ~ 27 포함)

### 오늘 직접 구현한 것

- 교재 1~3장, 4.1~4.2 학습 (NumPy·브로드캐스트, 퍼셉트론·편향, 활성화 함수, 행렬 곱 순전파, softmax, 배치 처리, 교차 엔트로피, 미니배치)
- conda 환경 설정, MNIST 데이터 다운로드
- `Affine.forward`: 입력을 `self.x`에 저장하고 `x @ W + b` 반환
- `ReLU.forward`: `self.mask = (x <= 0)` 저장, 입력을 복사한 뒤 mask 위치를 0으로
- `SoftmaxWithLoss.forward`: 1~2단계(행별 max-shift, softmax)는 직접 작성 후 수정, 3~4단계(저장, 정답 칸 선택, clip, 평균)는 AI에게 완성 코드를 받음

### 오늘 확인한 shape와 수식

- 입력/출력 shape: `x (B,784) → Affine1 (B,128) → ReLU (B,128) → Affine2 logits (B,10) → loss scalar`
- 손으로 확인한 계산:
  - `x (2,2) @ W (2,3) + b (3,)` → `[[10,12,14],[20,26,32]]` (노트북 1-1과 일치)
  - logits `[[2.0,1.0,0.1],[0.5,2.5,1.0]]`, 정답 `[0,2]` → 행별 max-shift `[[0,-1,-1.9],[-2,0,-1.5]]` → 확률 `[[0.659,0.242,0.099],[0.100,0.736,0.164]]` → 정답 칸 확률 `[0.659,0.164]` → `-log` `[0.417,1.806]` → loss 평균 1.112
  - 모든 logits가 0이면 loss = `-ln(0.1)` = `ln(10)` ≈ 2.3026
- 반드시 성립해야 하는 조건:
  - softmax 확률은 행마다 합이 1 (`axis=1, keepdims=True`)
  - 큰 logits에서도 nan이 나오지 않음 (행별 최댓값을 빼고 exp)
  - ReLU 출력 shape = 입력 shape, 입력 배열은 수정하지 않음
  - 학습 전 초기 loss는 2.3 근처 (실측 2.4359)

### 막힌 지점과 해결 과정

- 증상: `SoftmaxWithLoss.forward`가 loss 대신 확률 배열을 반환하고, 최댓값과 합을 배치 전체에서 하나만 구함 (코드 리뷰에서 발견)
- 내가 세운 가설: softmax 식 `exp(a) / Σexp(a)`를 그대로 옮기면 배치에서도 동작하고, overflow 방지는 배열 전체 최댓값을 한 번 빼면 된다
- 시도 1: `tmp = logits - np.max(logits)`, `np.exp(logits - tmp)`, `np.sum(exp_logits)`로 확률을 만들어 반환 → `logits - tmp`가 max가 되어 최댓값을 두 번 뺀 꼴이 됨, 행별 계산도 안 됨
- 시도 2: `np.max`, `np.sum`에 `axis=1, keepdims=True`를 넣고 `np.exp(shifted)`로 수정. 3~4단계는 막혀서 AI에게 완성 코드를 받음
- 해결 또는 다음 확인 항목: logits가 모두 0이면 2.302585, logits 1000에서도 nan 없음, Forward 테스트 통과. 받은 코드는 예시 배열로 줄마다 값을 따라가며 다시 공부함

### 참고 기록

| 출처(교재·동료·AI) | 무엇을 참고했는가 | 내 코드에서 검증한 방법 |
| --- | --- | --- |
| 교재 3.5.2 | softmax overflow 대책 (최댓값 빼기) | logits 1000을 넣어 nan이 없는지 확인 |
| 교재 4.2.4 | 배치용 교차 엔트로피, `y[np.arange(B), t]`로 정답 칸 고르기 | 예시 배열로 정답 칸 확률 `[0.659,0.164]`를 직접 확인 |
| AI (Claude) | `ReLU.forward` 리뷰 (입력 x 직접 수정 → `.copy()`), `Affine.forward`의 가중치 이름 확인, `SoftmaxWithLoss.forward` 3~4단계 완성 코드 | Forward 테스트 13 passed, 초기 loss 2.4359 |

### 코드 없이 답할 질문 3개

1. `Affine.forward`가 입력 x를 저장해야 하는 이유: 역전파에서 재사용하기 위해서다. backward의 `dW = x.T @ dout`에 forward 입력 x가 필요하다.
2. logits와 확률의 차이: logits는 각 이미지에 대해 0~9 각 클래스에 매긴 점수(음수 가능)이고, 확률은 logits에 softmax를 적용해 0~1, 행마다 합이 1이 되도록 바꾼 값이다.
3. 모든 logits가 같을 때 loss가 ln(10)인 이유: softmax 결과가 10칸 모두 1/10이라 정답 칸 확률이 0.1이고, loss = `-ln(0.1)` = `ln(10)`이다. ln은 밑이 e인 자연로그다. (처음에는 ln을 몰라 답하지 못함 → 검토 후 정리)

## Day 2 - 2026-11-29 ~ 2026-11-30

### 오늘 직접 구현한 것

- `SoftmaxWithLoss.backward`: `y_prob` 복사 → 정답 칸에서 1 빼기 → batch_size로 나누기
- `ReLU.backward`: `dout` 복사 → forward의 `self.mask` 위치를 0으로
- `Affine.backward`: `dW = x.T @ dout`, `db = np.sum(dout, axis=0)`, `dx = dout @ W.T`
- `SoftmaxWithLoss.forward` 코드를 예시 배열로 줄마다 다시 공부함
- gradient check 통과 확인

### 오늘 확인한 shape와 수식

- 입력/출력 shape:
  - `dlogits (B,10)` → Affine2 backward: `dW2 (128,10)`, `db2 (10,)`, `dx (B,128)`
  - → ReLU backward `(B,128)` → Affine1 backward: `dW1 (784,128)`, `db1 (128,)`, `dx (B,784)`
- 손으로 확인한 계산:
  - `y_prob [[0.659,0.242,0.099],[0.100,0.736,0.164]]`, 정답 `[0,2]` → 정답 칸에서 1 빼기 `[[-0.341,0.242,0.099],[0.100,0.736,-0.836]]` → 2로 나누기 `[[-0.171,0.121,0.050],[0.050,0.368,-0.418]]`, 행 합 0
  - `x [[1,2,3],[4,5,6]]`, `dout [[0.1,-0.2],[0.3,0.4]]` → `dW = x.T @ dout = [[1.3,1.4],[1.7,1.6],[2.1,1.8]]`, `db = [0.4,0.2]`
  - ReLU: mask `[[F,T],[T,F]]`, `dout [[0.3,0.2],[0.1,-0.4]]` → `[[0.3,0],[0,-0.4]]`
- 반드시 성립해야 하는 조건:
  - `dW.shape == W.shape`, `db.shape == b.shape`, `dx.shape == x.shape`
  - `SoftmaxWithLoss.backward` 결과의 전체 합 ≈ 0
  - ReLU backward는 gradient 부호가 아니라 forward 때 입력의 부호로 막음
  - 저장된 값(`self.y_prob`)과 넘겨받은 배열(`dout`)은 복사한 뒤 수정

### 막힌 지점과 해결 과정

- 증상: `SoftmaxWithLoss.backward`에서 `y_prob - y_true`가 `(B,10) - (B,)`라 브로드캐스트 에러, B가 10이면 에러 없이 틀린 값 (코드 리뷰에서 발견)
- 내가 세운 가설: `self.y_true`가 정답이니 `y_prob`에서 바로 빼면 `y_prob - one_hot`이 된다
- 시도 1: `p = y_prob - y_true` → `y_true`는 원-핫이 아니라 숫자 레이블 `(B,)`라서 틀림
- 시도 2: `y_prob = self.y_prob.copy()` 후 `p = y_prob[np.arange(batch_size - 1), self.y_true]` → `np.arange`가 이미 끝 숫자를 빼므로 마지막 샘플이 빠지고, 정답 칸을 빼지 않고 꺼내서 반환 shape가 `(B,)`가 됨
- 해결 또는 다음 확인 항목: `y_prob[np.arange(batch_size), self.y_true] -= 1` 후 `/ batch_size`. Backward 테스트 통과, gradient check 통과(최대 상대 오차 0.00e+00, 제공 코드가 절대 차이 1e-8 이하를 0으로 처리)

### 참고 기록

| 출처(교재·동료·AI) | 무엇을 참고했는가 | 내 코드에서 검증한 방법 |
| --- | --- | --- |
| 과제 문서 Day 2 | `dlogits`, `dW`, `db`, `dx` 식 (교재 5장은 건너뜀) | shape 확인, Backward 테스트 |
| 교재 4.3~4.4 (요약) | 중심 차분, 편미분, 기울기 | gradient check 원리 이해, `test_gradient_check.py -v -s` |
| AI (Claude) | 역전파 흐름(dout, dx), gradient의 의미, 복사와 대입의 차이, 세 backward 코드 리뷰 (`.copt()` 오타 지적 포함) | 예시 배열로 값 추적, Backward 테스트와 gradient check 통과 |

### 코드 없이 답할 질문 3개

1. dW, db, dx의 shape: 각각 W, b, x와 같아야 한다. dW, db는 SGD가 `W -= lr * dW`처럼 칸끼리 빼야 하므로 같은 shape여야 하고, dx는 입력 x의 각 칸에 대한 gradient라 x와 같은 shape이며 앞 층의 dout이 된다.
2. ReLU backward에서 gradient가 0이 되는 위치: `self.mask`가 True인 위치, 즉 forward 때 입력이 0 이하였던 위치다.
3. gradient check가 비교하는 두 gradient: 수치 미분으로 구한 기울기와 역전파로 구한 기울기다.

## Day 3 - 2026-11-30

### 오늘 직접 구현한 것

- Day 2 세 backward 함수 복습 (교재 코드와 비교: 교재 `Relu.backward`는 dout을 제자리에서 수정, 과제는 복사)
- 교재 4.4.1(경사 하강법), 4.5(학습 알고리즘), 6.1.2(SGD) 학습
- `SGD.update`: `for key in params: params[key] -= self.lr * grads[key]`
- `train()`: Forward → Loss → Backward → Update 네 단계 연결
- conda `mnist-nn`(Python 3.12.16) 환경을 다시 만들고 노트북에서 Smoke와 MNIST baseline 실행

### 오늘 확인한 shape와 수식

- 입력/출력 shape: `params`와 `grads`는 같은 key(`W1, b1, W2, b2`)와 같은 shape `(784,128), (128,), (128,10), (10,)`
- 손으로 확인한 계산:
  - 경사 하강법: `f = x0² + x1²`, 시작 `(-3, 4)`, 학습률 0.1 → 1회 `(-2.4, 3.2)`, 2회 `(-1.92, 2.56)`, f는 25 → 16 → 10.24
  - 제자리 갱신: `W [[1,2]]`, `dW [[0.5,-1]]`, lr 0.1 → `-=`면 계층의 W도 `[[0.95,2.1]]`, 새 배열 대입이면 계층의 W는 `[[1,2]]` 그대로
- 반드시 성립해야 하는 조건:
  - SGD는 제자리 갱신 (`test_update_is_in_place`)
  - 네 단계 순서 고정, 학습률 0이면 loss가 초기값 근처에 머묾
  - 결과: Smoke(Adam) loss 1.650 → 0.007, baseline loss 0.4561 → 0.0903, 시험 정확도 9.87% → 97.05%, 14.0초, 전체 테스트 36 passed

### 막힌 지점과 해결 과정

- 증상: Smoke 테스트 6개 실패. 1차 `SGD.update() missing 2 required positional arguments: 'params' and 'grads'`, 2차 `takes 3 positional arguments but 4 were given`
- 내가 세운 가설: 1차는 optimizer가 갱신 대상을 이미 알고 있어 인자 없이 부르면 된다고 생각함. 2차는 모델 전체를 넘겨야 한다고 생각함
- 시도 1: `optimizer.update()` → 인자 2개 누락
- 시도 2: `optimizer.update(model, model.params, model.grads)` → `self`가 자동으로 들어가 인자가 4개가 됨
- 해결 또는 다음 확인 항목:
  - `optimizer.update(model.params, model.grads)`로 수정, Smoke 6개 통과
  - 지금까지 테스트가 conda가 아닌 Python 3.14로 실행되고 있었음 → `mnist-nn` 환경을 새로 만들어 3.12.16에서 36 passed 확인
  - (미해결) 노트북의 `selfcheck(3)`이 `UnicodeDecodeError: 'cp949' codec can't decode...`로 출력 없이 끝남. 테스트는 모두 통과했으므로 구현 문제가 아니라 노트북 도우미 함수가 Windows 기본 인코딩으로 한글 출력을 읽다가 실패한 것으로 보임. 터미널에서 `python tools/selfcheck.py --day 3`로 다시 확인할 것

### 참고 기록

| 출처(교재·동료·AI) | 무엇을 참고했는가 | 내 코드에서 검증한 방법 |
| --- | --- | --- |
| 교재 4.4.1, 4.5, 6.1.2 | 경사 하강법, 학습률, 미니배치 학습, 에폭, 오버피팅, SGD 클래스 | SGD 테스트, Smoke 테스트, baseline 실행 |
| AI (Claude) | 제자리 갱신의 이유, `params` 구조, 네 단계 순서, `self`가 포함되는 인자 개수, conda·노트북 커널 설정 | `test_sgd.py` 4 passed, Smoke 6 passed, 전체 36 passed |

### 코드 없이 답할 질문 3개

1. SGD가 파라미터 배열을 제자리에서 갱신해야 하는 이유: `model.params`의 배열과 Affine 계층의 `self.W`, `self.b`가 같은 배열 객체를 공유하기 때문이다. 새 배열을 대입하면 딕셔너리만 새 배열을 가리키고 계층은 예전 가중치로 계산해 loss가 줄지 않는다. (처음에는 SGD의 정의를 답함 → 검토 후 정리)
2. Forward, Loss, Backward, Update가 이 순서인 이유: 각 단계가 앞 단계가 만든 값을 재료로 쓰기 때문이다. Forward가 값을 저장하고 Loss를 구해야 Backward가 gradient를 만들 수 있고, 그 gradient가 있어야 Update가 파라미터를 갱신할 수 있다.
3. loss 감소가 일반화 성능까지 보장하지 않는 이유: 학습 loss는 훈련 데이터에서만 잰 값이라, 훈련 데이터를 외우듯이 맞춰도 줄어든다(오버피팅). 처음 보는 데이터에서의 성능은 시험 데이터 정확도로 따로 확인해야 한다. (처음에는 답하지 못함 → 검토 후 정리)
