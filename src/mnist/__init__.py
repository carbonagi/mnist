from mnist.data import load_images, load_labels
from mnist.network import Network


def main() -> None:
    net = Network([784, 16, 16, 10])
    images = load_images("data/t10k-images-idx3-ubyte.gz")
    labels = load_labels("data/t10k-labels-idx1-ubyte.gz")
    rate, avg_loss = net.evaluate(images, labels)
    print(f"Right rate: {rate}, Average loss: {avg_loss}")
