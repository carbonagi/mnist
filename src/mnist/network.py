import numpy as np

from mnist.data import one_hot


def sigmoid(x):
    return 1 / (1 + np.exp(-x))


def sigmoid_prime(x):
    s = sigmoid(x)
    return s * (1 - s)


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

    def backprop(self, x, y):
        activation = x
        activations = [x]
        zs = []
        # forward pass
        for w, b in zip(self.weights, self.biases):
            z = w @ activation + b
            activation = sigmoid(z)
            zs.append(z)
            activations.append(activation)

        nabla_w = [np.zeros(w.shape) for w in self.weights]
        nabla_b = [np.zeros(b.shape) for b in self.biases]
        # backward pass
        delta = (activations[-1] - y) * sigmoid_prime(zs[-1])
        nabla_w[-1] = delta @ activations[-2].T
        nabla_b[-1] = delta
        for i in range(len(self.weights) - 2, -1, -1):
            delta = (self.weights[i + 1].T @ delta) * sigmoid_prime(zs[i])
            nabla_w[i] = delta @ activations[i].T
            nabla_b[i] = delta
        return nabla_w, nabla_b


def gradient_check(net: Network, x, y, eps=1e-5):
    nabla_w, nabla_b = net.backprop(x, y)

    max_diff = 0.0

    for params, grads in [(net.weights, nabla_w), (net.biases, nabla_b)]:
        for param, grad in zip(params, grads):
            for idx in np.ndindex(param.shape):
                orig = param[idx]
                param[idx] = orig + eps
                c_plus = mse_loss(net.forward(x), y)
                param[idx] = orig - eps
                c_minus = mse_loss(net.forward(x), y)
                param[idx] = orig
                num_grad = (c_plus - c_minus) / (2 * eps)
                diff = abs(num_grad - grad[idx])
                max_diff = max(max_diff, diff)

    return max_diff


if __name__ == "__main__":
    net = Network([3, 4, 5, 2])
    x = np.random.randn(3, 1)
    y = np.random.randn(2, 1)
    max_diff = gradient_check(net, x, y)
    print(f"解析梯度与数值梯度最大误差为: {max_diff}")
