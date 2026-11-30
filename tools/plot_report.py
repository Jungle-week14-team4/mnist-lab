# -*- coding: utf-8 -*-
"""
REPORT.md에 넣을 검증 자료를 만듭니다.

1. MNIST baseline을 다시 학습하면서 배치마다 loss를 기록해 figures/loss_curve.png로 저장
2. 파라미터 몇 칸의 수치 미분 값과 backward 값을 나란히 출력

train()은 epoch 평균만 돌려주기 때문에, 같은 seed로 같은 네 단계를 여기서 한 번 더 돕니다.

실행: python tools/plot_report.py
"""

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from data import load_mnist  # noqa: E402
from losses import SoftmaxWithLoss  # noqa: E402
from network import TwoLayerNet  # noqa: E402
from optimizers import SGD  # noqa: E402
from training import iterate_minibatches  # noqa: E402

EPOCHS = 10
BATCH_SIZE = 128
LEARNING_RATE = 0.1

BLUE_LIGHT = "#84b9f3"
BLUE_DARK = "#0f4a96"
INK = "#191919"
INK_SECONDARY = "#666666"


def run_baseline(x_train, y_train):
    """train()과 같은 seed, 같은 순서로 학습하면서 배치별 loss를 모읍니다."""
    model = TwoLayerNet(hidden_size=128, seed=0)
    criterion = SoftmaxWithLoss()
    optimizer = SGD(lr=LEARNING_RATE)
    rng = np.random.default_rng(0)

    batch_losses = []
    epoch_means = []
    for epoch in range(EPOCHS):
        start = len(batch_losses)
        for x_batch, y_batch in iterate_minibatches(x_train, y_train, BATCH_SIZE, rng=rng):
            logits = model.forward(x_batch, train=True)
            loss = criterion.forward(logits, y_batch)
            model.backward(criterion.backward())
            optimizer.update(model.params, model.grads)
            batch_losses.append(float(loss))
        epoch_means.append(float(np.mean(batch_losses[start:])))
        print(f"epoch {epoch + 1:2d}/{EPOCHS}  loss {epoch_means[-1]:.4f}")
    return batch_losses, epoch_means


def plot_loss_curve(batch_losses, epoch_means, path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams["font.family"] = ["Malgun Gothic", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False

    per_epoch = len(batch_losses) // len(epoch_means)
    iterations = np.arange(1, len(batch_losses) + 1)
    epoch_x = (np.arange(len(epoch_means)) + 0.5) * per_epoch

    fig, ax = plt.subplots(figsize=(9, 4.8), dpi=150)

    ax.axhline(np.log(10), color=INK_SECONDARY, linewidth=1, linestyle=(0, (4, 3)))
    ax.text(len(batch_losses), np.log(10) + 0.04, "ln(10) = 2.3026, 찍는 모델의 loss",
            ha="right", va="bottom", fontsize=9, color=INK_SECONDARY)

    ax.plot(iterations, batch_losses, color=BLUE_LIGHT, linewidth=0.8, label="배치별 loss")
    ax.plot(epoch_x, epoch_means, color=BLUE_DARK, linewidth=2, marker="o", markersize=6,
            markeredgecolor="white", markeredgewidth=1.5, label="epoch 평균 loss")

    ax.annotate(f"첫 배치 {batch_losses[0]:.2f}", xy=(1, batch_losses[0]),
                xytext=(per_epoch * 0.45, batch_losses[0] - 0.22), fontsize=9, color=INK,
                arrowprops={"arrowstyle": "-", "color": INK_SECONDARY, "linewidth": 0.8})
    ax.annotate(f"{epoch_means[0]:.4f}", xy=(epoch_x[0], epoch_means[0]),
                xytext=(8, 10), textcoords="offset points", fontsize=9, color=INK)
    ax.annotate(f"{epoch_means[-1]:.4f}", xy=(epoch_x[-1], epoch_means[-1]),
                xytext=(0, 12), textcoords="offset points", ha="center", fontsize=9, color=INK)

    ax.set_title("MNIST baseline 학습 loss (SGD, lr 0.1, batch 128)", loc="left",
                 fontsize=12, color=INK, pad=12)
    ax.set_xlabel("epoch", color=INK_SECONDARY)
    ax.set_ylabel("loss", color=INK_SECONDARY)
    ax.set_xlim(0, len(batch_losses))
    ax.set_ylim(0, 2.6)
    ax.set_xticks(np.arange(0, len(epoch_means) + 1) * per_epoch)
    ax.set_xticklabels(range(len(epoch_means) + 1))
    ax.tick_params(colors=INK_SECONDARY, length=0)
    ax.grid(axis="y", color="#e6e6e6", linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color("#cccccc")
    ax.legend(frameon=False, loc="upper right", bbox_to_anchor=(1.0, 0.86),
              fontsize=9, labelcolor=INK_SECONDARY)

    fig.tight_layout()
    path.parent.mkdir(exist_ok=True)
    fig.savefig(path, facecolor="white")
    plt.close(fig)
    print(f"저장: {path}")


def print_gradient_table(x, y, eps=1e-5):
    """hidden 128 모델에 128장을 넣고, 파라미터마다 gradient가 가장 큰 칸을 비교합니다."""
    model = TwoLayerNet(hidden_size=128, seed=0)
    criterion = SoftmaxWithLoss()

    criterion.forward(model.forward(x, train=True), y)
    model.backward(criterion.backward())
    analytic = {key: value.copy() for key, value in model.grads.items()}

    print("\n| 파라미터 | 위치 | 수치 미분 | backward | 차이 |")
    print("| --- | --- | --- | --- | --- |")
    for key, param in model.params.items():
        index = np.unravel_index(np.argmax(np.abs(analytic[key])), param.shape)
        original = param[index]

        param[index] = original + eps
        loss_plus = criterion.forward(model.forward(x, train=True), y)
        param[index] = original - eps
        loss_minus = criterion.forward(model.forward(x, train=True), y)
        param[index] = original

        numeric = (loss_plus - loss_minus) / (2 * eps)
        value = analytic[key][index]
        position = ", ".join(str(int(i)) for i in index)
        print(f"| {key} | [{position}] | {numeric:+.10f} | {value:+.10f} | {abs(numeric - value):.1e} |")


def main():
    (x_train, y_train), _ = load_mnist(str(ROOT / "data"))
    print_gradient_table(x_train[:128], y_train[:128])
    print()
    batch_losses, epoch_means = run_baseline(x_train, y_train)
    plot_loss_curve(batch_losses, epoch_means, ROOT / "figures" / "loss_curve.png")


if __name__ == "__main__":
    main()
