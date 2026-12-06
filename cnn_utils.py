"""
cnn_utils.py - MobileNetV3 model, image transforms and Grad-CAM (PyTorch).
"""
import cv2
import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import Dataset
from torchvision import models, transforms

IMG_SIZE = 224
MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]

# Training augmentation. NOTE: no hue / saturation jitter on purpose -
# the COLOUR of the conjunctiva (pallor) is the signal we want to detect.
train_tf = transforms.Compose([
    transforms.RandomResizedCrop(IMG_SIZE, scale=(0.8, 1.0), ratio=(0.9, 1.1)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomVerticalFlip(),
    transforms.RandomRotation(15),
    transforms.ColorJitter(brightness=0.2, contrast=0.2),
    transforms.ToTensor(),
    transforms.Normalize(MEAN, STD),
])
eval_tf = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(MEAN, STD),
])


def load_cache(paths, size=256):
    """Read all images once (RGB, resized) so each epoch is fast."""
    imgs = []
    for p in paths:
        im = Image.open(p).convert("RGB").resize((size, size))
        imgs.append(im)
    return imgs


class CachedDataset(Dataset):
    def __init__(self, images, labels, tf):
        self.images, self.labels, self.tf = images, labels, tf

    def __len__(self):
        return len(self.images)

    def __getitem__(self, i):
        return self.tf(self.images[i]), int(self.labels[i])


ARCHS = ["mobilenet_v3_large", "mobilenet_v3_small", "resnet18", "resnet50"]
ALIASES = {"large": "mobilenet_v3_large", "small": "mobilenet_v3_small"}


def resolve_arch(arch):
    return ALIASES.get(arch, arch)


def build_model(arch="mobilenet_v3_large", n_classes=2, pretrained=True):
    arch = resolve_arch(arch)
    if arch == "mobilenet_v3_small":
        w = models.MobileNet_V3_Small_Weights.IMAGENET1K_V1 if pretrained else None
        m = models.mobilenet_v3_small(weights=w)
        m.classifier[-1] = nn.Linear(m.classifier[-1].in_features, n_classes)
    elif arch == "mobilenet_v3_large":
        w = models.MobileNet_V3_Large_Weights.IMAGENET1K_V1 if pretrained else None
        m = models.mobilenet_v3_large(weights=w)
        m.classifier[-1] = nn.Linear(m.classifier[-1].in_features, n_classes)
    elif arch == "resnet18":
        w = models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
        m = models.resnet18(weights=w)
        m.fc = nn.Linear(m.fc.in_features, n_classes)
    elif arch == "resnet50":
        w = models.ResNet50_Weights.IMAGENET1K_V1 if pretrained else None
        m = models.resnet50(weights=w)
        m.fc = nn.Linear(m.fc.in_features, n_classes)
    else:
        raise ValueError(f"Unknown architecture: {arch}. Choose from {ARCHS}")
    return m


def head_of(model):
    """The final classification layers (trained first while the backbone is frozen)."""
    return model.fc if hasattr(model, "fc") else model.classifier


class GradCAM:
    """Grad-CAM: shows which image regions pushed the model towards its decision."""

    def __init__(self, model):
        self.model = model
        self.acts = None
        self.grads = None
        layer = model.layer4[-1] if hasattr(model, "layer4") else model.features[-1]
        layer.register_forward_hook(self._forward_hook)

    def _forward_hook(self, module, inp, out):
        self.acts = out.detach()
        if out.requires_grad:
            out.register_hook(lambda g: setattr(self, "grads", g.detach()))

    def __call__(self, x, class_idx=None):
        """x: tensor (1,3,H,W). Returns (cam in [0,1] of size HxW, class index used)."""
        self.model.eval()
        with torch.enable_grad():
            x = x.clone().requires_grad_(True)
            logits = self.model(x)
            idx = int(logits.argmax(1)) if class_idx is None else int(class_idx)
            self.model.zero_grad()
            logits[0, idx].backward()
        w = self.grads.mean(dim=(2, 3), keepdim=True)
        cam = torch.relu((w * self.acts).sum(dim=1))[0].cpu().numpy()
        cam = cv2.resize(cam, (x.shape[3], x.shape[2]))
        cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
        return cam, idx


def overlay_cam(rgb_uint8, cam, alpha=0.45):
    heat = cv2.applyColorMap(np.uint8(255 * cam), cv2.COLORMAP_JET)[:, :, ::-1]
    return np.uint8((1 - alpha) * rgb_uint8 + alpha * heat)


@torch.no_grad()
def predict_probs(model, dataset, batch_size=32):
    model.eval()
    out = []
    for i in range(0, len(dataset), batch_size):
        x = torch.stack([dataset[j][0] for j in range(i, min(i + batch_size, len(dataset)))])
        out.append(torch.softmax(model(x), dim=1).numpy())
    return np.vstack(out)
