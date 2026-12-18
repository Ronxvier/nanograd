import gzip
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from src.MLP import MLP  # noqa: E402
from src.Tensor import Tensor  # noqa: E402

DATA_DIR = os.path.join(os.path.dirname(__file__), "data")


def load_images(name):
    with gzip.open(os.path.join(DATA_DIR, name), "rb") as f:
        raw = np.frombuffer(f.read(), dtype=np.uint8, offset=16)
    return raw.reshape(-1, 28 * 28).astype(np.float64) / 255.0 # flatten


def load_labels(name):
    with gzip.open(os.path.join(DATA_DIR, name), "rb") as f:
        return np.frombuffer(f.read(), dtype=np.uint8, offset=8).astype(np.int64)


def evaluate(model, X, y, batch=1000):
    correct = 0
    for i in range(0, len(X), batch):
        logits = model(Tensor(X[i:i + batch]))
        correct += (logits.data.argmax(axis=1) == y[i:i + batch]).sum()
    return correct / len(X)


def main(epochs=10, batch_size=64, lr=0.1, seed=0):
    np.random.seed(seed)
    X_train = load_images("train-images-idx3-ubyte.gz")
    y_train = load_labels("train-labels-idx1-ubyte.gz")
    X_test = load_images("t10k-images-idx3-ubyte.gz")
    y_test = load_labels("t10k-labels-idx1-ubyte.gz")
    Y_train = np.eye(10)[y_train]
    print(f"train {X_train.shape}  test {X_test.shape}")

    model = MLP([784, 128, 64, 10])
    params = model.parameters()

    for epoch in range(1, epochs + 1):
        t0 = time.time()
        step_lr = lr * (0.5 ** ((epoch - 1) // 4))  # halve lr every 4 epochs
        perm = np.random.permutation(len(X_train))
        total_loss, steps = 0.0, 0
        for i in range(0, len(X_train), batch_size):
            idx = perm[i:i + batch_size]
            loss = ((model(Tensor(X_train[idx])) - Y_train[idx]) ** 2).mean()  # MSE

            for p in params:
                p.grads = np.zeros_like(p.data)
            loss.backward()
            for p in params:
                p.data -= step_lr * p.grads

            total_loss += loss.data
            steps += 1
        acc = evaluate(model, X_test, y_test)
        print(f"epoch {epoch:2d}  lr {step_lr:.3f}  loss {total_loss / steps:.4f}  "
              f"test acc {acc * 100:.2f}%  ({time.time() - t0:.1f}s)")

    print(f"\nfinal train accuracy: {evaluate(model, X_train, y_train) * 100:.2f}%")
    print(f"final test accuracy:  {evaluate(model, X_test, y_test) * 100:.2f}%")


if __name__ == "__main__":
    main()
