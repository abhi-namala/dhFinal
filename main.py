import json, os
import numpy as np
import torch
import matplotlib.pyplot as plt

from src.data import get_loaders, CLASSES, MEAN, STD
from src.models import LogReg, MLP, CNN
from src.train import fit, evaluate
from src.attacks import robust_curve
from src.cam import GradCAM
from src.plots import plot_curves, plot_clean

DEV = 'cuda' if torch.cuda.is_available() else 'cpu'
EPS = [0.0, 0.02, 0.05, 0.10, 0.20, 0.30]

def denorm(t):
    return (t * STD + MEAN).clamp(0, 1).squeeze()

def main():
    torch.manual_seed(0); np.random.seed(0)
    os.makedirs('figures', exist_ok=True)
    tr, va, te = get_loaders()

    specs = [('logreg',  LogReg(), 15, 1e-2, 0.0),
             ('mlp',     MLP(),    10, 1e-3, 0.0),
             ('cnn',     CNN(),    10, 1e-3, 0.0),
             ('cnn_adv', CNN(),    10, 1e-3, 0.15)]

    trained, clean = {}, {}
    for name, m, ep, lr, adv_eps in specs:
        trained[name] = fit(m, tr, va, DEV, epochs=ep, lr=lr,
                            adv_eps=adv_eps, tag=name)
        clean[name] = evaluate(trained[name], te, DEV)
        torch.save(trained[name].state_dict(), f'figures/{name}.pt')
        print(f'{name:8s} clean test acc = {clean[name]:.4f}')

    # Figure 1: robust accuracy vs epsilon
    curves = {n: robust_curve(m, te, DEV, EPS) for n, m in trained.items()}
    for n, ys in curves.items():
        print(n, [round(c, 4) for c in ys])
    plot_curves(EPS, curves)

    # Figure 2: clean accuracy bars
    plot_clean(clean)

    # Figure 3: Grad-CAM grid, standard CNN vs adversarially trained CNN
    cam_std = GradCAM(trained['cnn'],     trained['cnn'].last_conv)
    cam_adv = GradCAM(trained['cnn_adv'], trained['cnn_adv'].last_conv)
    xb, yb = next(iter(te))
    idx = torch.randperm(len(xb))[:6]
    fig, axes = plt.subplots(2, 6, figsize=(12, 4.2))
    for j, i in enumerate(idx):
        x, y = xb[i:i+1].to(DEV), yb[i].item()
        img = denorm(x.cpu())
        for r, (cam, m, tag) in enumerate(
                [(cam_std, trained['cnn'], 'CNN'),
                 (cam_adv, trained['cnn_adv'], 'CNN-adv')]):
            c = cam(x)
            pred = m(x).argmax(1).item()
            axes[r, j].imshow(img, cmap='gray')
            axes[r, j].imshow(c, cmap='jet', alpha=.45)
            axes[r, j].set_title(f'{tag}\ny={CLASSES[y]}\np={CLASSES[pred]}',
                                 fontsize=7)
            axes[r, j].axis('off')
    plt.tight_layout()
    plt.savefig('figures/gradcam.png', dpi=200)
    plt.close()

    json.dump({'clean': clean, 'robust': curves, 'eps': EPS},
              open('figures/results.json', 'w'), indent=2, default=float)
    print('Wrote figures/*.png and figures/results.json')

if __name__ == '__main__':
    main()

