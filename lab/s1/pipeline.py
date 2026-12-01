"""Section 1 · the pipeline you optimise.

This file trains ResNet-18 for one epoch on 10k parcel-sized images and then
serves batched predictions. It is correct, and it is slow ON PURPOSE in
several places. Do not guess which: profile first (`python run.py s1 profile`),
name the bottleneck, change ONE thing, re-measure (`python run.py s1 bench --tag ...`).

Contract with the frozen benchmark (lab/s1/bench.py) — keep these names:
    build_model() -> nn.Module
    make_optimizer(model) -> torch.optim.Optimizer
    train_loader() / infer_loader() -> iterable of (x, y)   x: uint8 or float, any layout
    train_one_epoch(model, opt, loader, device) -> list[float]  (per-step losses)
    prepare_for_inference(model, device) -> nn.Module
    infer_step(model, x_on_device) -> logits   (x already moved by the bench)
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
import torchvision

from lab.common import DATA

IMAGE_SIZE = 64          # the camera crop size used at the sorting station
BATCH_SIZE = 64
INFER_BATCH = 256
NUM_WORKERS = 0
MEAN, STD = (0.491, 0.482, 0.447), (0.247, 0.243, 0.262)

_NORM_CACHE: dict[tuple[str, int | None], tuple[torch.Tensor, torch.Tensor]] = {}


def _preprocess_on_device(x: torch.Tensor) -> torch.Tensor:
    key = (x.device.type, x.device.index)
    cached = _NORM_CACHE.get(key)
    if cached is None:
        mean = torch.tensor(MEAN, device=x.device, dtype=torch.float32).view(1, 3, 1, 1)
        std = torch.tensor(STD, device=x.device, dtype=torch.float32).view(1, 3, 1, 1)
        cached = (mean, std)
        _NORM_CACHE[key] = cached
    mean, std = cached
    x = x.permute(0, 3, 1, 2).float().mul_(1.0 / 255.0)
    x = F.interpolate(x, size=(IMAGE_SIZE, IMAGE_SIZE), mode="bilinear", align_corners=False)
    return (x - mean) / std


class ParcelImages(torch.utils.data.Dataset):
    def __init__(self, split: str):
        d = np.load(DATA / "cifar10k.npz")
        self.x = torch.from_numpy(np.ascontiguousarray(d[f"x_{split}"]))
        self.y = torch.from_numpy(d[f"y_{split}"].astype(np.int64))

    def __len__(self):
        return len(self.y)

    def __getitem__(self, i):
        return self.x[i], self.y[i]


def build_model() -> torch.nn.Module:
    return torchvision.models.resnet18(num_classes=10)


def make_optimizer(model):
    return torch.optim.SGD(model.parameters(), lr=0.05, momentum=0.9, weight_decay=5e-4)


def train_loader():
    return torch.utils.data.DataLoader(ParcelImages("train"), batch_size=BATCH_SIZE,
                                       shuffle=True, num_workers=NUM_WORKERS, pin_memory=True)


def infer_loader():
    return torch.utils.data.DataLoader(ParcelImages("test"), batch_size=INFER_BATCH,
                                       shuffle=False, num_workers=NUM_WORKERS, pin_memory=True)


def train_one_epoch(model, opt, loader, device) -> list[float]:
    model.train()
    use_cuda = device.type == "cuda"
    if use_cuda:
        torch.backends.cudnn.benchmark = True
        model.to(memory_format=torch.channels_last)
    scaler = torch.amp.GradScaler("cuda", enabled=use_cuda)
    loss_tensors = []
    for x, y in loader:
        x = _preprocess_on_device(x.to(device, non_blocking=True))
        y = y.to(device, non_blocking=True)
        if use_cuda:
            x = x.to(memory_format=torch.channels_last)
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_cuda):
            loss = F.cross_entropy(model(x), y)
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
        loss_tensors.append(loss.detach())
    losses = torch.stack(loss_tensors).float().cpu().tolist()
    print(f"  steps {len(losses):4d}  final_loss {np.mean(losses[-100:]):.3f}")
    return losses


def prepare_for_inference(model, device):
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
        return model.to(device=device, dtype=torch.float16, memory_format=torch.channels_last).eval()
    return model.to(device).eval()


@torch.no_grad()
def infer_step(model, x):
    x = _preprocess_on_device(x)
    if x.device.type == "cuda":
        x = x.to(dtype=torch.float16, memory_format=torch.channels_last)
    return model(x)
