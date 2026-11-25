"""Train a softmax regression classifier on Fastfood RBF features.

Usage examples:
    python examples/train_softmax.py --dataset mnist --gamma 0.01 --epochs 30
    python examples/train_softmax.py --dataset cifar10 --gamma 0.001 --epochs 50
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Dict, Tuple

import torch
import torch.nn as nn
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import DataLoader, random_split

# Make the project root importable when running from examples/.
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from fastfood import FastfoodSoftmaxClassifier


DATASET_CONFIG: Dict[str, Dict[str, int]] = {
    "mnist": {
        "input_dim": 28 * 28,
        "num_classes": 10,
        "default_gamma": 0.01,
        "default_epochs": 30,
    },
    "cifar10": {
        "input_dim": 3 * 32 * 32,
        "num_classes": 10,
        "default_gamma": 0.001,
        "default_epochs": 50,
    },
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Fastfood-feature softmax regression classifier"
    )
    parser.add_argument(
        "--dataset",
        type=str,
        required=True,
        choices=list(DATASET_CONFIG.keys()),
        help="Dataset to train on",
    )
    parser.add_argument(
        "--data-root",
        type=str,
        default="F:/dataset",
        help="Root directory containing MNIST and cifar folders",
    )
    parser.add_argument("--D", type=int, default=32768, help="Fastfood feature dimension")
    parser.add_argument("--gamma", type=float, default=None, help="RBF gamma (default per dataset)")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--batch-size", type=int, default=256, help="Mini-batch size")
    parser.add_argument("--epochs", type=int, default=None, help="Max training epochs")
    parser.add_argument("--lr", type=float, default=1e-3, help="Adam learning rate")
    parser.add_argument("--weight-decay", type=float, default=0.0, help="Adam weight decay")
    parser.add_argument("--val-ratio", type=float, default=0.1, help="Validation split ratio")
    parser.add_argument("--patience", type=int, default=10, help="Early-stopping patience")
    parser.add_argument("--device", type=str, default="cuda", help="PyTorch device")
    parser.add_argument("--num-workers", type=int, default=0, help="DataLoader workers")
    parser.add_argument(
        "--output-dir",
        type=str,
        default="demo/results",
        help="Directory to save results and best model",
    )
    parser.add_argument("--normalize", action="store_true", help="Normalize images to [-1, 1]")
    return parser.parse_args()


def get_dataloaders(
    dataset: str,
    data_root: str,
    batch_size: int,
    val_ratio: float,
    seed: int,
    num_workers: int,
    normalize: bool,
) -> Tuple[DataLoader, DataLoader, DataLoader, int]:
    transform_list = [transforms.ToTensor()]
    if normalize:
        transform_list.append(transforms.Normalize((0.5,), (0.5,)))
    transform = transforms.Compose(transform_list)

    if dataset == "mnist":
        root = os.path.join(data_root, "MNIST")
        train_full = torchvision.datasets.MNIST(
            root=root, train=True, transform=transform, download=False
        )
        test_set = torchvision.datasets.MNIST(
            root=root, train=False, transform=transform, download=False
        )
    elif dataset == "cifar10":
        root = os.path.join(data_root, "cifar")
        train_full = torchvision.datasets.CIFAR10(
            root=root, train=True, transform=transform, download=False
        )
        test_set = torchvision.datasets.CIFAR10(
            root=root, train=False, transform=transform, download=False
        )
    else:
        raise ValueError(f"Unknown dataset: {dataset}")

    n_val = int(len(train_full) * val_ratio)
    n_train = len(train_full) - n_val
    generator = torch.Generator().manual_seed(seed)
    train_set, val_set = random_split(
        train_full, [n_train, n_val], generator=generator
    )

    train_loader = DataLoader(
        train_set,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True if num_workers > 0 else False,
    )
    val_loader = DataLoader(
        val_set,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True if num_workers > 0 else False,
    )
    test_loader = DataLoader(
        test_set,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True if num_workers > 0 else False,
    )
    return train_loader, val_loader, test_loader, n_train


@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> Tuple[float, float]:
    model.eval()
    total_loss = 0.0
    correct = 0
    total = 0
    for x, y in loader:
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        logits = model(x)
        loss = criterion(logits, y)
        total_loss += loss.item() * x.size(0)
        pred = logits.argmax(dim=1)
        correct += (pred == y).sum().item()
        total += x.size(0)
    return total_loss / total, correct / total


def train_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
) -> Tuple[float, float]:
    model.train()
    total_loss = 0.0
    correct = 0
    total = 0
    for x, y in loader:
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        optimizer.zero_grad()
        logits = model(x)
        loss = criterion(logits, y)
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * x.size(0)
        pred = logits.argmax(dim=1)
        correct += (pred == y).sum().item()
        total += x.size(0)
    return total_loss / total, correct / total


def main() -> None:
    args = parse_args()
    cfg = DATASET_CONFIG[args.dataset]
    d = cfg["input_dim"]
    num_classes = cfg["num_classes"]
    gamma = args.gamma if args.gamma is not None else cfg["default_gamma"]
    epochs = args.epochs if args.epochs is not None else cfg["default_epochs"]

    torch.manual_seed(args.seed)
    if args.device.startswith("cuda"):
        torch.cuda.manual_seed(args.seed)

    output_dir = Path(args.output_dir) / args.dataset / f"D{args.D}_g{gamma}_s{args.seed}"
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"Dataset: {args.dataset}, d={d}, D={args.D}, gamma={gamma}, epochs={epochs}")
    print(f"Output directory: {output_dir}")

    train_loader, val_loader, test_loader, n_train = get_dataloaders(
        dataset=args.dataset,
        data_root=args.data_root,
        batch_size=args.batch_size,
        val_ratio=args.val_ratio,
        seed=args.seed,
        num_workers=args.num_workers,
        normalize=args.normalize,
    )
    print(
        f"Train/Val/Test sizes: {n_train}/{len(val_loader.dataset)}/{len(test_loader.dataset)}"
    )

    device = torch.device(args.device)
    model = FastfoodSoftmaxClassifier(
        d=d,
        D=args.D,
        num_classes=num_classes,
        gamma=gamma,
        seed=args.seed,
        device=device,
    )
    print(model)
    print(f"Classifier parameters: {sum(p.numel() for p in model.classifier.parameters()):,}")

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(
        model.classifier.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay,
    )

    best_val_acc = -1.0
    best_epoch = -1
    patience_counter = 0
    history: list[Dict[str, float]] = []
    start_time = time.time()

    for epoch in range(1, epochs + 1):
        t0 = time.time()
        train_loss, train_acc = train_epoch(model, train_loader, criterion, optimizer, device)
        val_loss, val_acc = evaluate(model, val_loader, criterion, device)
        epoch_time = time.time() - t0

        history.append(
            {
                "epoch": epoch,
                "train_loss": train_loss,
                "train_acc": train_acc,
                "val_loss": val_loss,
                "val_acc": val_acc,
                "epoch_time": epoch_time,
            }
        )
        print(
            f"Epoch {epoch:3d}/{epochs} | "
            f"train_loss={train_loss:.4f} train_acc={train_acc:.4f} | "
            f"val_loss={val_loss:.4f} val_acc={val_acc:.4f} | "
            f"time={epoch_time:.2f}s"
        )

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_epoch = epoch
            patience_counter = 0
            model_path = output_dir / "best_model.pt"
            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "val_acc": val_acc,
                    "args": vars(args),
                },
                model_path,
            )
        else:
            patience_counter += 1
            if patience_counter >= args.patience:
                print(f"Early stopping triggered at epoch {epoch} (best epoch {best_epoch})")
                break

    total_time = time.time() - start_time

    # Load best model and evaluate on test set.
    checkpoint = torch.load(output_dir / "best_model.pt", map_location=device, weights_only=True)
    model.load_state_dict(checkpoint["model_state_dict"])
    test_loss, test_acc = evaluate(model, test_loader, criterion, device)
    print(f"Best val acc: {best_val_acc:.4f} at epoch {best_epoch}")
    print(f"Test loss: {test_loss:.4f}, Test acc: {test_acc:.4f}")
    print(f"Total training time: {total_time:.2f}s")

    results = {
        "args": vars(args),
        "dataset": args.dataset,
        "input_dim": d,
        "num_classes": num_classes,
        "D": args.D,
        "gamma": gamma,
        "best_val_acc": best_val_acc,
        "best_epoch": best_epoch,
        "test_loss": test_loss,
        "test_acc": test_acc,
        "total_time": total_time,
        "history": history,
    }
    with open(output_dir / "results.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"Results saved to {output_dir / 'results.json'}")


if __name__ == "__main__":
    main()
