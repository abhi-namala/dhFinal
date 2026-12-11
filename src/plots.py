import matplotlib.pyplot as plt

def plot_curves(eps, curves, path='figures/robust_accuracy.png'):
    plt.figure(figsize=(6, 4))
    for name, ys in curves.items():
        plt.plot(eps, ys, marker='o', label=name)
    plt.xlabel(r'FGSM perturbation size $\epsilon$')
    plt.ylabel('Test accuracy')
    plt.title('Robust accuracy under FGSM')
    plt.grid(alpha=.3); plt.legend(); plt.tight_layout()
    plt.savefig(path, dpi=200); plt.close()

def plot_clean(clean, path='figures/clean_accuracy.png'):
    names = list(clean)
    plt.figure(figsize=(5, 3.5))
    plt.bar(names, [clean[n] for n in names], color='steelblue')
    for i, n in enumerate(names):
        plt.text(i, clean[n] + .005, f'{clean[n]:.3f}', ha='center', fontsize=8)
    plt.ylim(0, 1); plt.ylabel('Clean test accuracy')
    plt.title('Clean accuracy by model'); plt.tight_layout()
    plt.savefig(path, dpi=200); plt.close()

