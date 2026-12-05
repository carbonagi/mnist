import numpy as np

from mnist.data import one_hot


def sigmoid(x):
    return 1 / (1 + np.exp(-x))


def mse_loss(output, target):
    return 1 / 2 * np.sum((output - target) ** 2)


class Network:
    def __init__(self, sizes):
        self.weights = []
        self.biases = []
        self.sizes = sizes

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

    def evaluate(self, inputs, labels):
        right_count = 0
        losses = []
        for img, label in zip(inputs, labels):
            x = (img / 255.0).reshape(self.sizes[0], 1)
            output = self.forward(x)
            if np.argmax(output) == label:
                right_count += 1
            losses.append(mse_loss(output, one_hot(label, self.sizes[-1])))
        right_rate = right_count / len(inputs)
        avg_loss = np.mean(losses)
        return right_rate, avg_loss
