"""Task 2: CNN capacity, overfitting, dropout, and L2 weight decay on CIFAR-10."""

import argparse
import csv
import json
import multiprocessing
import random
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
from functools import partial
from pathlib import Path
from typing import Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.model_selection import train_test_split
from torch import nn
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms


@dataclass(frozen=True)
class Experiment:
    name: str
    channels: tuple[int, int, int]
    dropout: float = 0.0
    weight_decay: float = 0.0


SMALL = (24, 48, 96)
LARGE = (48, 96, 192)
EXPERIMENTS = (
    Experiment("Small CNN", SMALL),
    Experiment("Large CNN", LARGE),
    Experiment("Large CNN + dropout", LARGE, dropout=0.5),
    Experiment("Large CNN + weight decay", LARGE, weight_decay=1e-3),
)


class CNN(nn.Module):
    def __init__(self, channels: tuple[int, int, int], dropout: float) -> None:
        super().__init__()
        blocks = []
        in_channels = 3
        for out_channels in channels:
            blocks.extend([
                nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False),
                nn.BatchNorm2d(out_channels),
                nn.ReLU(inplace=True),
                nn.MaxPool2d(2),
            ])
            in_channels = out_channels
        self.network = nn.Sequential(
            *blocks,
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(channels[-1] * 4 * 4, 10),
        )

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        return self.network(images)


def get_splits(args: argparse.Namespace) -> tuple[Subset, Subset]:
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(
            (0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616)
        ),
    ])
    dataset = datasets.CIFAR10(args.data_dir, train=True, download=True, transform=transform)
    labels = np.asarray(dataset.targets)
    train_indices, val_indices = train_test_split(
        np.arange(len(dataset)), test_size=args.val_size, stratify=labels,
        random_state=args.seed,
    )
    if args.train_size is not None and args.train_size < len(train_indices):
        train_indices, _ = train_test_split(
            train_indices, train_size=args.train_size, stratify=labels[train_indices],
            random_state=args.seed,
        )
    return Subset(dataset, train_indices), Subset(dataset, val_indices)


def train_epoch(model, loader, optimizer, criterion, device) -> None:
    model.train()
    for images, labels in loader:
        images = images.to(device, memory_format=torch.channels_last)
        labels = labels.to(device)
        optimizer.zero_grad()
        loss = criterion(model(images), labels)
        loss.backward()
        optimizer.step()


@torch.inference_mode()
def evaluate(model, loader, criterion, device) -> tuple[float, float]:
    model.eval()
    total_loss = 0.0
    correct = 0
    for images, labels in loader:
        images = images.to(device, memory_format=torch.channels_last)
        labels = labels.to(device)
        logits = model(images)
        total_loss += criterion(logits, labels).item() * labels.size(0)
        correct += (logits.argmax(dim=1) == labels).sum().item()
    return total_loss / len(loader.dataset), correct / len(loader.dataset)


def detect_overfitting(history: list[dict], delta: float, patience: int) -> dict | None:
    """Find the first sustained divergence relative to the best prior validation loss."""
    best = history[0]
    streak_start = 0
    streak = 0
    for row in history[1:]:
        if row["val_loss"] < best["val_loss"]:
            best = row
        if (row["val_loss"] - best["val_loss"] >= delta
                and best["train_loss"] - row["train_loss"] >= delta):
            if streak == 0:
                streak_start = row["epoch"]
            streak += 1
            if streak == patience:
                return {
                    "onset_epoch": streak_start,
                    "confirmation_epoch": row["epoch"],
                    "reference_epoch": best["epoch"],
                }
        else:
            streak = 0
    return None


def run_experiment(config, args, train_set, val_set, device) -> tuple[list[dict], dict]:
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    generator = torch.Generator().manual_seed(args.seed)
    train_loader = DataLoader(
        train_set, batch_size=args.batch_size, shuffle=True, generator=generator
    )
    train_eval = DataLoader(train_set, batch_size=args.batch_size)
    val_loader = DataLoader(val_set, batch_size=args.batch_size)
    model = CNN(config.channels, config.dropout).to(device, memory_format=torch.channels_last)
    optimizer = torch.optim.Adam(
        model.parameters(), lr=args.lr, weight_decay=config.weight_decay
    )
    criterion = nn.CrossEntropyLoss()
    parameters = sum(p.numel() for p in model.parameters() if p.requires_grad)
    history = []
    print(f"\n{config.name}: {parameters:,} trainable parameters", flush=True)
    for epoch in range(1, args.epochs + 1):
        train_epoch(model, train_loader, optimizer, criterion, device)
        train_loss, train_accuracy = evaluate(model, train_eval, criterion, device)
        val_loss, val_accuracy = evaluate(model, val_loader, criterion, device)
        history.append({
            "experiment": config.name,
            "epoch": epoch,
            "train_loss": train_loss,
            "val_loss": val_loss,
            "train_accuracy": train_accuracy,
            "val_accuracy": val_accuracy,
        })
        print(
            f"{config.name} | Epoch {epoch:2d}/{args.epochs} | "
            f"loss {train_loss:.3f}/{val_loss:.3f} | "
            f"accuracy {train_accuracy:.2%}/{val_accuracy:.2%} (train/val)",
            flush=True,
        )

    by_loss = min(history, key=lambda row: row["val_loss"])
    by_accuracy = max(history, key=lambda row: row["val_accuracy"])
    final = history[-1]
    summary = {
        **asdict(config),
        "parameters": parameters,
        "overfitting": detect_overfitting(history, args.delta, args.patience),
        "best_val_loss_epoch": by_loss["epoch"],
        "best_val_loss": by_loss["val_loss"],
        "best_val_accuracy_epoch": by_accuracy["epoch"],
        "best_val_accuracy": by_accuracy["val_accuracy"],
        "final_epoch": final,
        "final_accuracy_gap": final["train_accuracy"] - final["val_accuracy"],
        "final_val_loss_above_minimum": final["val_loss"] - by_loss["val_loss"],
    }
    return history, summary


def plot_results(
    histories: Sequence[list[dict]], summaries: Sequence[dict], path: Path
) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(11, 7), sharex=True, layout="constrained")
    metrics = ("train_loss", "val_loss", "train_accuracy", "val_accuracy")
    titles = ("Training loss", "Validation loss", "Training accuracy", "Validation accuracy")
    for ax, metric, title in zip(axes.flat, metrics, titles):
        is_accuracy = metric.endswith("accuracy")
        for history, summary in zip(histories, summaries):
            epochs = [row["epoch"] for row in history]
            values = [row[metric] * (100 if is_accuracy else 1) for row in history]
            line, = ax.plot(epochs, values, label=summary["name"])
            onset = summary["overfitting"]
            if metric == "val_loss" and onset is not None:
                epoch = onset["onset_epoch"]
                ax.scatter(epoch, values[epoch - 1], color=line.get_color(), marker="x", zorder=3)
        ax.set_title(title)
        ax.set_ylabel("Accuracy (%)" if is_accuracy else "Cross-entropy")
        ax.grid(alpha=0.25)
    for ax in axes[-1]:
        ax.set_xlabel("Epoch")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    axes[0, 0].legend(handles, labels, fontsize=8)
    axes[0, 1].set_title("Validation loss (× marks detected onset)")
    fig.savefig(path, dpi=180)
    plt.close(fig)


def run_cpu_worker(config, args) -> tuple[list[dict], dict]:
    torch.set_num_threads(args.threads)
    train_set, val_set = get_splits(args)
    return run_experiment(config, args, train_set, val_set, torch.device("cpu"))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--out-dir", type=Path, default=Path("outputs/task2"))
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--val-size", type=int, default=5000)
    parser.add_argument("--train-size", type=int, help="Stratified subset of the training split")
    parser.add_argument("--delta", type=float, default=0.05, help="Absolute cross-entropy change")
    parser.add_argument("--patience", type=int, default=3, help="Consecutive divergent epochs")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--jobs", type=int, default=1, help="Concurrent CPU experiments")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    args = parser.parse_args()
    if min(args.epochs, args.batch_size, args.patience, args.threads, args.jobs) < 1:
        parser.error("epochs, batch size, patience, threads, and jobs must be positive")
    if not (0 < args.lr < float("inf") and 0 < args.delta < float("inf")):
        parser.error("learning rate and delta must be positive and finite")
    if not 10 <= args.val_size <= 49990:
        parser.error("validation size must leave at least ten images in each split")
    if args.train_size is not None and not 10 <= args.train_size <= 50000 - args.val_size:
        parser.error("train size must be at least ten and fit in the training split")
    if args.train_size is not None and 0 < 50000 - args.val_size - args.train_size < 10:
        parser.error("a stratified training subset must leave at least ten unused images")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable")
    device = torch.device(
        ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    )
    if device.type == "cuda" and args.jobs > 1:
        parser.error("concurrent jobs require --device cpu")
    torch.set_num_threads(args.threads)
    train_set, val_set = get_splits(args)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    print(f"{device} | {len(train_set):,} training and {len(val_set):,} validation images",
          flush=True)

    if args.jobs == 1:
        results = [
            run_experiment(config, args, train_set, val_set, device)
            for config in EXPERIMENTS
        ]
    else:
        worker = partial(run_cpu_worker, args=args)
        with ProcessPoolExecutor(
            max_workers=min(args.jobs, len(EXPERIMENTS)),
            mp_context=multiprocessing.get_context("spawn"),
        ) as pool:
            results = list(pool.map(worker, EXPERIMENTS))
    histories, summaries = zip(*results)

    with (args.out_dir / "learning_curves.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(histories[0][0]), lineterminator="\n")
        writer.writeheader()
        for history in histories:
            writer.writerows(history)
    report = {
        "seed": args.seed,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "learning_rate": args.lr,
        "train_size": len(train_set),
        "val_size": len(val_set),
        "device": str(device),
        "threads_per_job": args.threads,
        "requested_jobs": args.jobs,
        "loss_change_threshold": args.delta,
        "patience": args.patience,
        "experiments": summaries,
    }
    (args.out_dir / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
    plot_results(histories, summaries, args.out_dir / "learning_curves.png")
    print(f"\nResults saved to {args.out_dir}", flush=True)


if __name__ == "__main__":
    main()
