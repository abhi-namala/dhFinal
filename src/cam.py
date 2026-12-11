import numpy as np
import torch
import torch.nn.functional as F

class GradCAM:
    """Grad-CAM for a single conv layer."""
    def __init__(self, model, layer):
        self.model = model
        self.acts = self.grads = None
        layer.register_forward_hook(self._fwd)
        layer.register_full_backward_hook(self._bwd)

    def _fwd(self, m, inp, out):
        self.acts = out.detach()

    def _bwd(self, m, gin, gout):
        self.grads = gout[0].detach()

    def __call__(self, x, cls=None):
        self.model.eval()
        self.model.zero_grad()
        logits = self.model(x)
        cls = logits.argmax(1) if cls is None else \
              torch.as_tensor([cls], device=x.device)
        logits.gather(1, cls[:, None]).sum().backward()
        w = self.grads.mean(dim=(2, 3), keepdim=True)
        cam = F.relu((w * self.acts).sum(1, keepdim=True))
        cam = F.interpolate(cam, size=x.shape[-2:], mode='bilinear',
                            align_corners=False)
        cam = cam - cam.amin(dim=(2, 3), keepdim=True)
        cam = cam / (cam.amax(dim=(2, 3), keepdim=True) + 1e-8)
        return cam[0, 0].cpu().numpy()

