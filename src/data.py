import torch
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, transforms

MEAN, STD = 0.2860, 0.3530
CLASSES = ['T-shirt/top','Trouser','Pullover','Dress','Coat',
           'Sandal','Shirt','Sneaker','Bag','Ankle boot']

def get_loaders(root='data/', batch_size=128, val_frac=0.1, seed=0, workers=2):
    tf = transforms.Compose([transforms.ToTensor(),
                             transforms.Normalize((MEAN,), (STD,))])
    full = datasets.FashionMNIST(root, train=True, download=True, transform=tf)
    test = datasets.FashionMNIST(root, train=False, download=True, transform=tf)
    n_val = int(len(full) * val_frac)
    train, val = random_split(
        full, [len(full) - n_val, n_val],
        generator=torch.Generator().manual_seed(seed))
    return (DataLoader(train, batch_size, shuffle=True,  num_workers=workers),
            DataLoader(val,   batch_size, shuffle=False, num_workers=workers),
            DataLoader(test,  batch_size, shuffle=False, num_workers=workers))
