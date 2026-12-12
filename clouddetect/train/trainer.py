"""Fine-tune MobileNetV3-Small (ImageNet weights) as a Clear/Cloudy classifier and export ONNX.

Images go through the service's own preprocessing (``models.preprocess``: centre
crop, Lanczos to 224 px, scaled to [-1, 1]) so the model trains on what it will
see.  Training-only augmentation (flips, rotation, colour jitter, shifts) is
applied after that.  The exported graph ends in softmax and lands in the models
folder as one self-contained ``.onnx`` with a sidecar of training details.

Needs requirements-training.txt.  Uses CUDA when available; CPU otherwise.
"""

from __future__ import annotations

import logging
import time
from datetime import date
from pathlib import Path
from typing import Callable

import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms

from ..models import ModelRegistry, preprocess
from .common import image_folder, split

log = logging.getLogger(__name__)
SIZE = 224
NORMALISE = transforms.Normalize([0.5] * 3, [0.5] * 3)   # [0,1] -> [-1,1], as models.to_tensor


class Frames(Dataset):
    def __init__(self, samples: list[tuple[Path, int]], augment: bool):
        self.samples = samples
        steps = [transforms.RandomHorizontalFlip(), transforms.RandomVerticalFlip(),
                 transforms.RandomRotation(30),
                 transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.2),
                 transforms.RandomAffine(degrees=0, translate=(0.1, 0.1))] if augment else []
        self.tf = transforms.Compose(steps + [transforms.ToTensor(), NORMALISE])

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, i):
        path, target = self.samples[i]
        with Image.open(path) as im:
            return self.tf(preprocess(im, SIZE)), target


class WithSoftmax(nn.Module):
    def __init__(self, net: nn.Module):
        super().__init__()
        self.net = net

    def forward(self, x):
        return torch.softmax(self.net(x), dim=1)


def train(data: Path, registry: ModelRegistry, name: str, *, boundary_utc: float,
          epochs: int = 15, lr: float = 1e-3, batch_size: int = 32, patience: int = 5,
          unfreeze: bool = False, grouped: bool = True, workers: int = 4,
          work_dir: Path | None = None, say: Callable[[str], None] = print) -> dict:
    """Train on an ImageFolder set and add the model to the registry; returns its metadata."""
    classes, samples = image_folder(data)
    labels = [c.lower() for c in registry.labels()]
    if classes != labels:
        raise ValueError(f"dataset classes {classes} must match the models' labels {labels} "
                         f"(models/labels.txt), in that order")
    if not name.endswith(".onnx"):
        name += ".onnx"
    if (registry.dir / name).exists():
        raise FileExistsError(f"{registry.dir / name} already exists")

    tr, va, how = split(samples, boundary_utc, grouped=grouped)
    targets = [t for _, t in samples]
    say(f"{len(samples)} images: " + ", ".join(
        f"{c} {sum(targets[i] == k for i in tr)} train / {sum(targets[i] == k for i in va)} val"
        for k, c in enumerate(classes)) + f"; {how}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    net = models.mobilenet_v3_small(weights="IMAGENET1K_V1")
    net.classifier[-1] = nn.Linear(net.classifier[-1].in_features, len(classes))
    if not unfreeze:
        for p in net.features.parameters():
            p.requires_grad = False
    net.to(device)
    say(f"Device {device}; {'all layers' if unfreeze else 'classifier only (backbone frozen)'}")

    loader = lambda idx, aug, shuffle: DataLoader(  # noqa: E731
        Frames([samples[i] for i in idx], aug), batch_size=batch_size, shuffle=shuffle,
        num_workers=workers, persistent_workers=workers > 0)
    train_dl, val_dl = loader(tr, True, True), loader(va, False, False)

    # Weight classes inversely to their frequency so the minority class isn't ignored.
    counts = torch.tensor([sum(targets[i] == k for i in tr) for k in range(len(classes))],
                          dtype=torch.float)
    weights = counts.sum() / (len(classes) * counts.clamp(min=1))
    loss_fn = nn.CrossEntropyLoss(weight=weights.to(device))
    opt = torch.optim.Adam([p for p in net.parameters() if p.requires_grad], lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.StepLR(opt, step_size=5, gamma=0.5)

    best_acc, best_state, stale = -1.0, None, 0
    for epoch in range(1, epochs + 1):
        t0 = time.monotonic()
        net.train()
        loss_sum = right = seen = 0
        for x, y in train_dl:
            x, y = x.to(device), y.to(device)
            opt.zero_grad()
            out = net(x)
            loss = loss_fn(out, y)
            loss.backward()
            opt.step()
            loss_sum += loss.item() * len(y)
            right += (out.argmax(1) == y).sum().item()
            seen += len(y)
        sched.step()
        net.eval()
        vright = 0
        with torch.no_grad():
            for x, y in val_dl:
                vright += (net(x.to(device)).argmax(1).cpu() == y).sum().item()
        val_acc = vright / max(1, len(va)) * 100
        better = val_acc > best_acc
        say(f"Epoch {epoch:2d}/{epochs}  loss {loss_sum / seen:.4f}  train {right / seen * 100:5.1f}%  "
            f"val {val_acc:5.1f}%  ({time.monotonic() - t0:.0f} s){'  *best*' if better else ''}")
        if better:
            # Clone: state_dict() returns live references that later epochs would overwrite.
            best_acc, stale = val_acc, 0
            best_state = {k: v.detach().clone() for k, v in net.state_dict().items()}
        else:
            stale += 1
            if stale >= patience:
                say(f"Stopping: no improvement in {patience} epochs")
                break
    net.load_state_dict(best_state)
    net.eval().cpu()

    work = work_dir or registry.dir.parent / "data" / "train"
    work.mkdir(parents=True, exist_ok=True)
    stem = name[:-5]
    torch.save({"state_dict": net.state_dict(), "classes": classes}, work / f"{stem}.pt")
    onnx_tmp = work / f"{stem}.export.onnx"
    torch.onnx.export(WithSoftmax(net).eval(), torch.zeros(1, 3, SIZE, SIZE), str(onnx_tmp),
                      input_names=["input"], output_names=["output"], dynamo=False)
    meta = {"trained": date.today().isoformat(), "val_acc": round(best_acc, 1),
            "images": len(samples), "val_images": len(va),
            "classes": {c: targets.count(k) for k, c in enumerate(classes)},
            "split": how, "epochs": epoch, "unfreeze": unfreeze, "lr": lr,
            "notes": f"trained from {data.name}"}
    registry.import_model(onnx_tmp, name=name, meta=meta)
    onnx_tmp.unlink(missing_ok=True)
    say(f"Best validation accuracy {best_acc:.1f}%. Added {registry.dir / name}")
    return meta
