import torch
import torch.nn.functional as F
from .attacks import fgsm_attack

def train_epoch(model, loader, opt, device, adv_eps=0.0):
    model.train()
    corr = tot = 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        if adv_eps > 0:
            x = fgsm_attack(model, x, y, adv_eps)
        opt.zero_grad()
        out = model(x)
        F.cross_entropy(out, y).backward()
        opt.step()
        corr += (out.argmax(1) == y).sum().item()
        tot += y.numel()
    return corr / tot

@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    corr = tot = 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        corr += (model(x).argmax(1) == y).sum().item()
        tot += y.numel()
    return corr / tot

def fit(model, train_loader, val_loader, device,
        epochs=10, lr=1e-3, adv_eps=0.0, tag='model'):
    model.to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    for e in range(epochs):
        tr = train_epoch(model, train_loader, opt, device, adv_eps)
        va = evaluate(model, val_loader, device)
        print(f'[{tag}] epoch {e+1:02d}  train {tr:.4f}  val {va:.4f}')
    return model
