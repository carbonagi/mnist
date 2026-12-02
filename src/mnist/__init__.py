import matplotlib.pyplot as plt
import numpy as np

from mnist.data import load_images, load_labels
from mnist.network import Network


def main() -> None:
    print("Hello from mnist!")
    net = Network([784, 16, 16, 10])
    images = load_images("data/train-images-idx3-ubyte.gz")
    image = images[0]
    x = image.reshape(784, 1) / 255.0
    y = net.forward(x)

    label = load_labels("data/train-labels-idx1-ubyte.gz")[0]
    pred = np.argmax(y)
    print("Output:", y)
    print(f"output shape: {y.shape}")
    plt.imshow(image, cmap="gray")
    plt.title(f"Label: {label} Predicted: {pred}")
    plt.show()
