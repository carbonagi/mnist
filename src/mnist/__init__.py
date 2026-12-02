import numpy as np

from mnist.network import Network


def main() -> None:
    print("Hello from mnist!")
    net = Network([3, 4, 2])
    x = np.random.randn(3, 1)
    y = net.forward(x)
    print("Input:", x)
    print("Output:", y)
    print(f"output shape: {y.shape}")
