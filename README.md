# Trustworthy Clothing Classification on Afro-MNIST

## Research Question

When a machine learning model hits 90% on a specific benchmark, it can be right for the wrong reasons, and can be truly put to the test under input changes that are not perceived by the human but felt at a greater magnitude by the model. I wanted to see if models were focusing on the right thing and also if a tiny change could create a big difference in producing meaningful results. My steps were: train 4 models on 10-class clothing images, check whether importance is accurately given to the garment's pixels, and then measure how fast accuracy falls as I add an FGSM perturbation adversarial attack.

## Data

I am using Afro-MNIST, which is just Fashion-MNIST in torchvision. In this dataset, each observation is a 28×28 grayscale image plus a label in 0–9. Like every MNIST dataset, there are 10 items, which in Fashion-MNIST are balanced clothing classes (T-shirt, Trouser, …, Ankle boot). I split off 10% of the training set as a validation set, which was 6,000 of the 60,000 and never touched the 10,000 test set until calculating the final numbers. Inputs are normalized with the dataset mean of 0.286 and std 0.353. These are computed once and reused everywhere. Perturbations, which I am defining as ε are always applied in normalized space, so an ε of 0.1 corresponds to a ~0.28 change in either direction of the raw pixel units. This is much larger than it looks when considering that we are using a 0 to 1 range.

## Models and training

I compared four models

- **LogReg** — My baseline: if a linear model gets the job done, the task is easy and any fancy model is not needed.
- **MLP** — Used ReLU
- **CNN** — Global average pooling to preserve the 2D structure of the images, to makes the Grad-CAM heatmaps meaningful.
- **CNN-adv** — same CNN, but the only caveat is I trained it on a 50/50 mix of clean and FGSM-perturbed inputes at ε=0.15

All models have at least 10 epochs and the same seed. In my data I collect clean test accuracy and then also the test accuracy under FGSM at ε ∈ {0, 0.02, 0.05, 0.1, 0.2, 0.3}.

## Results

**Clean accuracy.** 

| model | clean test acc |
|---|---|
| LogReg | 0.8245 |
| MLP | 0.8907 |
| CNN | 0.8830 |
| CNN-adv | 0.8499 |

![Clean test accuracy by model](figures/clean_accuracy.png)

The two key details I observed were that the MLP *beats* the CNN on clean data. However, I beleive this is because the small CNN is underfit and didn't reach it's full capaciy at 10 epochs. And the CNN-adv costed ~3 points of clean accuracy from the CNN since 50% of the images were pertrubed.

**Robustness.** The FGSM at different ε levels is where the models separate in performance

![Robust accuracy under FGSM](figures/robust_accuracy.png)

At ε=0.3 the standard CNN is at **1.7%**, which is even further bellow the 10% random baseline. So it's less informative than just random guessing. It is actively inccorect. LogReg = 1.7%, MLP = 10.6%, while CNN-adv remains the highest at **65.6%**. This flip of results shows how clean-accuracy tells a different story than about the robustness of a model under attack. Even at ε=0.2, where the other 3 models have an accuracy between 5% and 18%, CNN-adv is at 74.5%. Through these results I gleaned how clean accuracy and robustness are unrelated almost. In the case of the 0.02 perturbation step size, which is invisible to the human eye at this resolution, costs the plain CNN ~9 points. And LogReg's progression of results revels how it is not only the weakest clean model, but also the most vunerable to adversarial attacks since it loses most of its accuracy by ε=0.05.

**Grad-CAM.** Do the models look at the clothes or give importance to the wrong pixels?

![Grad-CAM, standard CNN vs adversarially trained CNN](figures/gradcam.png)

I used six test images: with the standard CNN on top vs. the adversarially trained CNN on the bottom. The heatmap identifies which pixels are driving the model's decision. The standard CNN's heatmaps are often focusing on the background or the wrong part of the garment while the the adversarially trained model tends to concentrate on the object itself. This was my way of double checking the CNN-adv wasn't just circvumenting our test and actually doing better than the rest of the models for the right reasons.

## Conclusion

Even small FGSM perturbations can completely shatter the integrity of standard models. But defending against these attacks is possible, even though it may come at a cost of clean accuracy. Adversarial training is the only method I tried that keeps accuracy meaningful across the whole ε range, but in the future it would be interesting to expand the scope of defense possibilities. And to determine trustworthiness, the two criterion robustness and explanation quality need to both be met. A model must be accurate and robust under attack while attending to the correct pixels. The main limitations are the single seed I used, the small CNN's underfitting since it ran for 10 epochs, and the fact that FGSM itself can be considered a weak attack since it's a one time attack.

## Reproducing - this one line is all you need!

```
python main.py
```


