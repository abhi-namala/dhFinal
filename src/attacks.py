import torch
import torch.nn.functional as F

def fgsm_attack(model, x, y, eps):
    """Single-step L_inf perturbation on normalized inputs."""
    was_training = model.training
    model.eval()
    x = x.detach().clone().requires_grad_(True)
    loss = F.cross_entropy(model(x), y)
    g, = torch.autograd.grad(loss, x)
    adv = (x + eps * g.sign()).detach()
    if was_training:
        model.train()
    return adv

def robust_curve(model, loader, device, eps_list):
    model.eval()
    out = []
    for eps in eps_list:
        corr = tot = 0
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            xa = fgsm_attack(model, x, y, eps)
            with torch.no_grad():
                corr += (model(xa).argmax(1) == y).sum().item()
            tot += y.numel()
        out.append(corr / tot)
    return out

