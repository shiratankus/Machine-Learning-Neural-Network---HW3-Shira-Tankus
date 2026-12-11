"""Task 4: Train a two-branch CNN–MLP hybrid on CIFAR-10."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms


# Published results from the full Part 1 runs. The script can run by itself.
BASELINES = (
    {"model": "Part 1 MLP", "parameters": 3_679_754, "test_accuracy": 0.5798},
    {"model": "Part 1 CNN", "parameters": 68_194, "test_accuracy": 0.7467},
)

# Match the selected Part 1 CNN's preprocessing and training settings.
PREPROCESS = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616)),
])
BATCH_SIZE = 128
LEARNING_RATE = 1e-3
WEIGHT_DECAY = 1e-4
DROPOUT = 0.2


class HybridCNNMLP(nn.Module):
    """Extract local CNN features and whole-image MLP features in parallel."""

    def __init__(self) -> None:
        super().__init__()
        # Reuse the Part 1 CNN's convolutional blocks without its classifier.
        blocks = []
        in_channels = 3
        for out_channels in (24, 48, 96):
            blocks.extend([
                nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False),
                nn.BatchNorm2d(out_channels),
                nn.ReLU(inplace=True),
                nn.MaxPool2d(2),
            ])
            in_channels = out_channels
        self.cnn_branch = nn.Sequential(*blocks, nn.Flatten())

        # A separate MLP sees the normalized image directly as a flat vector.
        self.mlp_branch = nn.Sequential(
            nn.Flatten(),
            nn.Linear(3 * 32 * 32, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
        )
        self.classifier = nn.Sequential(
            nn.Dropout(DROPOUT),
            nn.Linear(96 * 4 * 4 + 64, 10),
        )

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        cnn_features = self.cnn_branch(images)
        mlp_features = self.mlp_branch(images)
        features = torch.cat((cnn_features, mlp_features), dim=1)
        return self.classifier(features)


def run_epoch(model, loader, criterion, device, optimizer=None) -> dict:
    training = optimizer is not None
    model.train(training)
    loss_sum = 0.0
    correct = 0
    with torch.set_grad_enabled(training):
        for images, labels in loader:
            images = images.to(device, memory_format=torch.channels_last)
            labels = labels.to(device)
            if training:
                optimizer.zero_grad()
            logits = model(images)
            loss = criterion(logits, labels)
            if training:
                loss.backward()
                optimizer.step()
            loss_sum += loss.item() * labels.size(0)
            correct += (logits.argmax(dim=1) == labels).sum().item()
    size = len(loader.dataset)
    return {"loss": loss_sum / size, "accuracy": correct / size}


def plot_architecture(path: Path) -> None:
    fig, ax = plt.subplots(figsize=(12, 4.1), layout="constrained")
    ax.set(xlim=(0, 12), ylim=(0, 4.1))
    ax.axis("off")

    # Each box uses (left, bottom, width, height) in diagram coordinates.
    boxes = (
        ((0.15, 1.43, 1.55, 1.05), "CIFAR-10 image\n3 × 32 × 32", "#E8EDF4"),
        ((2.45, 2.25, 4.35, 1.25),
         "CNN branch\n3 × (Conv 3×3 → BN → ReLU → MaxPool)\n24, 48, 96 channels → flatten to 1,536",
         "#DCEBF7"),
        ((2.45, 0.44, 4.35, 1.25),
         "MLP branch\nFlatten to 3,072 → Linear 128 → Linear 64\nReLU after each linear layer",
         "#F7E8D1"),
        ((7.48, 1.43, 1.65, 1.05), "Concatenate\n1,600 features", "#E8EDF4"),
        ((9.82, 1.43, 2.0, 1.05), "Dropout (0.2)\nLinear → 10 scores", "#E2F1E5"),
    )
    for (x, y, width, height), label, color in boxes:
        ax.add_patch(FancyBboxPatch(
            (x, y), width, height, boxstyle="round,pad=0.08",
            facecolor=color, edgecolor="#35465B",
        ))
        ax.text(x + width / 2, y + height / 2, label,
                ha="center", va="center", fontsize=10, color="#182638")

    arrows = (
        ((1.78, 2.15), (2.37, 2.87)), ((1.78, 1.75), (2.37, 1.07)),
        ((6.88, 2.87), (7.40, 2.15)), ((6.88, 1.07), (7.40, 1.75)),
        ((9.22, 1.95), (9.73, 1.95)),
    )
    for start, end in arrows:
        ax.add_patch(FancyArrowPatch(start, end, arrowstyle="-|>", mutation_scale=13,
                                     linewidth=1.5, color="#35465B"))

    ax.set_title("Hybrid CNN–MLP architecture", fontsize=16, fontweight="bold")
    fig.savefig(path, dpi=180)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--out-dir", type=Path, default=Path("outputs/task4"))
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--diagram-only", action="store_true", help="Draw the model without training")
    args = parser.parse_args()
    if min(args.epochs, args.threads) < 1:
        parser.error("epochs and threads must be positive")
    if not 0 <= args.seed < 2**32:
        parser.error("seed must be between 0 and 2**32 - 1")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    diagram = args.out_dir / "architecture.png"
    plot_architecture(diagram)
    print(f"Architecture diagram saved to {diagram}", flush=True)
    if args.diagram_only:
        return

    device_name = args.device
    if device_name == "auto":
        device_name = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(device_name)
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    shuffle_rng = torch.Generator().manual_seed(args.seed)

    train = datasets.CIFAR10(args.data_dir, train=True, download=True, transform=PREPROCESS)
    train_loader = DataLoader(train, batch_size=BATCH_SIZE, shuffle=True, generator=shuffle_rng)
    model = HybridCNNMLP().to(device, memory_format=torch.channels_last)
    parameters = sum(p.numel() for p in model.parameters() if p.requires_grad)
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    criterion = nn.CrossEntropyLoss()

    print(f"Hybrid CNN–MLP | {parameters:,} parameters | {len(train):,} images | {device}",
          flush=True)
    history = []
    for epoch in range(1, args.epochs + 1):
        metrics = run_epoch(model, train_loader, criterion, device, optimizer)
        history.append({"epoch": epoch, **metrics})
        print(f"Epoch {epoch:2d}/{args.epochs} | training loss {metrics['loss']:.4f} | "
              f"training accuracy {metrics['accuracy']:.2%}", flush=True)

    # The official test split is evaluated once after training.
    test = datasets.CIFAR10(args.data_dir, train=False, download=True, transform=PREPROCESS)
    test_loader = DataLoader(test, batch_size=BATCH_SIZE)
    test_metrics = run_epoch(model, test_loader, criterion, device)
    comparison = [
        *BASELINES,
        {"model": "Hybrid CNN–MLP", "parameters": parameters,
         "test_accuracy": test_metrics["accuracy"]},
    ]
    summary = {
        "device": str(device),
        "seed": args.seed,
        "epochs": args.epochs,
        "batch_size": BATCH_SIZE,
        "learning_rate": LEARNING_RATE,
        "weight_decay": WEIGHT_DECAY,
        "dropout": DROPOUT,
        "train_images": len(train),
        "test_images": len(test),
        "hybrid_test_loss": test_metrics["loss"],
        "comparison": comparison,
        "training_history": history,
    }
    (args.out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    with (args.out_dir / "comparison.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(comparison[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(comparison)
    for row in comparison:
        print(f"{row['model']} | test accuracy {row['test_accuracy']:.2%} | "
              f"{row['parameters']:,} parameters", flush=True)
    print(f"Results saved to {args.out_dir}", flush=True)


if __name__ == "__main__":
    main()
