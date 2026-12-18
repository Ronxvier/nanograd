import numpy as np
from .Tensor import Tensor

class Linear:
    def __init__(self, nin, nout):
        # He initialization (works well with ReLU)
        self.w = Tensor(np.random.randn(nin, nout) * np.sqrt(2.0 / nin))
        self.b = Tensor(np.zeros((1, nout)))

    def __call__(self, x):
        return x @ self.w + self.b

    def parameters(self):
        return [self.w, self.b]
