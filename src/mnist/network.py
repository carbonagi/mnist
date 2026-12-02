import numpy as np


def sigmoid(x):
    return 1 / (1 + np.exp(-x))


class Network:
    def __init__(self, sizes):
        self.weights = []
        self.biases = []

        for i in range(len(sizes) - 1):
            n_in = sizes[i]
            n_out = sizes[i + 1]
            self.weights.append(np.random.randn(n_out, n_in))
            self.biases.append(np.random.randn(n_out, 1))

    def forward(self, a):
        for w, b in zip(self.weights, self.biases):
            z = w @ a + b
            a = sigmoid(z)
        return a
