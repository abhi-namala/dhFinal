import torch.nn as nn

class LogReg(nn.Module):
    def __init__(self, n_cls=10):
        super().__init__()
        self.fc = nn.Linear(784, n_cls)
    def forward(self, x):
        return self.fc(x.flatten(1))

class MLP(nn.Module):
    def __init__(self, n_cls=10, hidden=256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Flatten(),
            nn.Linear(784, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, n_cls))
    def forward(self, x):
        return self.net(x)

class CNN(nn.Module):
    def __init__(self, n_cls=10, ch=32):
        super().__init__()
        self.last_conv = nn.Conv2d(2 * ch, 2 * ch, 3, padding=1)
        self.features = nn.Sequential(
            nn.Conv2d(1, ch, 3, padding=1),   nn.ReLU(),
            nn.Conv2d(ch, ch, 3, padding=1),  nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(ch, 2*ch, 3, padding=1), nn.ReLU(),
            self.last_conv,                    nn.ReLU(),
            nn.MaxPool2d(2))
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Linear(2 * ch, n_cls)
    def forward(self, x):
        f = self.features(x)
        return self.classifier(self.pool(f).flatten(1))
