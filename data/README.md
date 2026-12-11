# data/README.md

## Dataset
Afro-MNIST is the Fashion-MNIST dataset: 70,000 28×28 grayscale clothing images in 10 classes. 60,000 train, 10,000 test. Torchvision does not provide an “Afro-MNIST” loader, so use `FashionMNIST`.

## Automatic download (recommended)
```python
from torchvision import datasets, transforms
train = datasets.FashionMNIST('data/', train=True, download=True, transform=transforms.ToTensor())
test  = datasets.FashionMNIST('data/', train=False, download=True, transform=transforms.ToTensor())
```
This writes `data/FashionMNIST/raw/`.

## Manual download
If offline, download the four IDX files from:
https://github.com/zalandoresearch/fashion-mnist/tree/master/data/fashion
Place them in `data/FashionMNIST/raw/`:
`train-images-idx3-ubyte.gz`, `train-labels-idx1-ubyte.gz`, `t10k-images-idx3-ubyte.gz`, `t10k-labels-idx1-ubyte.gz`.

## Citation
Xiao, Rasul, Vollgraf. Fashion-MNIST: a Novel Image Dataset for Benchmarking Machine Learning Algorithms. arXiv:1708.07747.

