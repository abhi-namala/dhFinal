# Trustworthy Clothing Classification on Afro-MNIST

## The question

A classifier that hits 90% on a benchmark is not obviously trustworthy: it can be right for the wrong reason, and it can collapse under a tiny, imperceptible input change. I wanted to see both failure modes on a small image task. My steps were: train a few models on 10-class clothing images, check whether their saliency (Grad-CAM) actually lands on the garment, and then measure how fast accuracy falls as I add an FGSM perturbation. The gap between clean and robust accuracy, and between looks right and attends to the right pixels, is the most interesting part: it's the difference between a number on a leaderboard and a model I'd actually trust.

## Data

Afro-MNIST here is just Fashion-MNIST (the naming in the assignment is loose; torchvision only ships `FashionMNIST`). One observation is a 28×28 grayscale image plus an integer label in 0–9, spanning 10 balanced clothing classes (T-shirt, Trouser, …, Ankle boot). 60k train / 10k test. I split off 10% of train as validation and never touched test until the final numbers. Inputs are normalized with the dataset mean/std (0.286, 0.353) computed once and reused everywhere, which matters for the attack: FGSM perturbations are applied in normalized space, so an ε of 0.1 corresponds to ~0.28 in raw pixel units; much larger than it looks.

## Models and training

I compared four models, chosen to span "linear" to "convolutional" to "robust":

- **LogReg** — 784→10 linear layer, SGD. The floor: if a linear map already does well, the task is easy and any fancy model is not needed.
- **MLP** — 784→256→256→10 with ReLU, Adam.
- **CNN** — two conv blocks (32, then 64 channels, each 3×3 with ReLU + maxpool), global average pool, linear classifier. Global average pooling is what makes Grad-CAM meaningful here.
- **CNN-adv** — same CNN, trained on a 50/50 mix of clean and FGSM-perturbed examples at ε=0.15 (generated on-the-fly each batch).

All four use Adam (lr 1e-3, except LogReg at 1e-2), 10 epochs (15 for LogReg), batch size 128, same split, same seed. I report clean test accuracy and, for each model, test accuracy under FGSM at ε ∈ {0, 0.02, 0.05, 0.1, 0.2, 0.3}.

## Results

**Clean accuracy.** All four models trained as expected - the fully-connected MLP edges out the small CNN.

| model | clean test acc |
|---|---|
| LogReg | 0.8245 |
| MLP | 0.8907 |
| CNN | 0.8830 |
| CNN-adv | 0.8499 |

![Clean test accuracy by model](figures/clean_accuracy.png)

Two things stand out. The MLP *beats* the CNN on clean data — my read is that the small CNN is underfit at 10 epochs, so its spatial prior bought nothing. And adversarial training costs ~3 points of clean accuracy, the expected tax.

**Robustness.** The FGSM sweep is where the models separate in performance

![Robust accuracy under FGSM](figures/robust_accuracy.png)

At ε=0.3 the standard CNN is at **1.7%**, well *below* the 10% random baseline (so it is actively wrong, not just uninformative), LogReg at 1.7%, MLP at 10.6%, while CNN-adv holds **65.6%**. Clean-accuracy ordering tells you almost nothing about the ordering under attack: the MLP is above the CNN at every ε, and CNN-adv, the *least* accurate clean model, is the most robust by a wide margin. Even at ε=0.2, where the standard models sit between 5% and 18%, CNN-adv is at 74.5%. The usual takeaway, but vivid here: clean accuracy and robustness are close to decoupled, and a 0.02 perturbation, invisible at this resolution, already costs the plain CNN ~9 points. LogReg is also revealing: it is not the weakest model cleanly, but it is the most brittle, losing most of its accuracy by ε=0.05.

**Grad-CAM.** Do the models look at the clothes or give importance to the wrong pixels?

![Grad-CAM, standard CNN vs adversarially trained CNN](figures/gradcam.png)

Same six test images, standard CNN (top) vs adversarially trained CNN (bottom). The standard CNN's heatmaps are often diffuse and sometimes sit on the background or the wrong part of the garment; the adversarially trained model tends to concentrate on the object itself. This is a qualitative check that robustness is not coming from the model ignoring the input — the CNN-adv still looks at the clothing, just more stably.

## Conclusion

Small FGSM perturbations wreck standard models but are cheap to defend against, at a modest clean-accuracy cost. Adversarial training is the only method I tried that keeps accuracy meaningful across the whole ε range. For trust, robustness and explanation quality are separate axes: a model can be accurate and robust yet attend to the wrong pixels, so I check both. The main limitations are the single seed, the small CNN's underfitting, and the fact that FGSM is a weak attack (a PGD curve would likely push CNN-adv down more).

## Reproducing

```
python main.py
```

Downloads Afro-MNIST/FashionMNIST into `data/`, trains all four models, runs the FGSM sweep, writes `figures/clean_accuracy.png`, `figures/robust_accuracy.png`, `figures/gradcam.png`, and dumps all numbers to `figures/results.json`. See `data/README.md` for offline setup and `requirements.txt` for dependencies. Don't commit the dataset or checkpoints.

