"""Task 3: Compare clean and augmented CNN training on CIFAR-10."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.model_selection import train_test_split
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision import datasets, transforms
from torchvision.transforms import InterpolationMode
from torchvision.transforms import functional as TF


# Reuse Part 1's CIFAR-10 tensor conversion and per-channel normalization.
MEAN = (0.4914, 0.4822, 0.4465)
STD = (0.2470, 0.2435, 0.2616)
PREPROCESS = transforms.Compose([transforms.ToTensor(), transforms.Normalize(MEAN, STD)])
OPERATIONS = ("Random crop", "Rotation", "Zoom / resize", "Horizontal flip", "Vertical flip")
CROP_PADDING = 4
MAX_ROTATION = 20
ZOOM_SIDES = (24, 29)


def transform_image(image, operation: str, rng: np.random.Generator):
    """Apply one geometric transformation to a 32 × 32 PIL image."""
    if operation == "Random crop":
        padded = TF.pad(image, CROP_PADDING, padding_mode="reflect")
        top, left = rng.integers(0, 2 * CROP_PADDING + 1, size=2)
        return TF.crop(padded, int(top), int(left), 32, 32)
    if operation == "Rotation":
        angle = float(rng.uniform(-MAX_ROTATION, MAX_ROTATION))
        fill = [round(channel * 255) for channel in MEAN]
        return TF.rotate(image, angle, interpolation=InterpolationMode.BILINEAR, fill=fill)
    if operation == "Zoom / resize":
        side = int(rng.integers(ZOOM_SIDES[0], ZOOM_SIDES[1] + 1))
        offset = (32 - side) // 2
        return TF.resized_crop(image, offset, offset, side, side, [32, 32],
                               interpolation=InterpolationMode.BILINEAR)
    if operation == "Horizontal flip":
        return TF.hflip(image)
    if operation == "Vertical flip":
        return TF.vflip(image)
    raise ValueError(f"Unknown transformation: {operation}")


class TrainingViews(Dataset):
    """Supply a clean view and a second view of every selected source image."""

    def __init__(self, source, indices, augment: bool, seed: int) -> None:
        self.source = source
        self.indices = indices
        self.augment = augment
        self.rng = np.random.default_rng(seed)

    def __len__(self) -> int:
        return 2 * len(self.indices)

    def __getitem__(self, index: int):
        size = len(self.indices)
        image, label = self.source[int(self.indices[index % size])]
        if self.augment and index >= size:
            operation = self.rng.choice(OPERATIONS)
            image = transform_image(image, operation, self.rng)
        return PREPROCESS(image), label


class CNN(nn.Module):
    """Use the same architecture as the selected Part 1 CNN."""

    def __init__(self) -> None:
        super().__init__()
        layers = []
        in_channels = 3
        # Part 1's selected channel widths and convolutional block structure.
        for out_channels in (24, 48, 96):
            layers.extend([
                nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False),
                nn.BatchNorm2d(out_channels),
                nn.ReLU(inplace=True),
                nn.MaxPool2d(2),
            ])
            in_channels = out_channels
        # Part 1's classifier uses 0.2 dropout and produces ten class scores.
        self.network = nn.Sequential(
            *layers, nn.Flatten(), nn.Dropout(0.2), nn.Linear(96 * 4 * 4, 10)
        )

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        return self.network(images)


def plot_examples(dataset, indices, seed: int, path: Path) -> None:
    rng = np.random.default_rng(seed)
    targets = np.asarray(dataset.targets)[indices]
    class_ids = (0, 3, 9)  # Airplane, cat, truck.
    titles = ("Original", *OPERATIONS)
    fig, axes = plt.subplots(len(class_ids), len(titles), figsize=(10, 5.5),
                             layout="constrained")
    for row, class_id in enumerate(class_ids):
        index = int(rng.choice(indices[targets == class_id]))
        image, label = dataset[index]
        for col, title in enumerate(titles):
            ax = axes[row, col]
            view = image if col == 0 else transform_image(image, title, rng)
            ax.imshow(view, interpolation="nearest")
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_visible(False)
            if row == 0:
                ax.set_title(title, fontsize=10)
            if col == 0:
                ax.set_ylabel(dataset.classes[label])
    fig.suptitle("Examples of CIFAR-10 training transformations")
    fig.savefig(path, dpi=180)
    plt.close(fig)


def train_condition(source, indices, augment, args, device) -> CNN:
    torch.manual_seed(args.seed)
    order = torch.Generator().manual_seed(args.seed)
    views = TrainingViews(source, indices, augment, args.seed)
    # Keeping the loader in this process gives the augmentation a single RNG stream.
    loader = DataLoader(views, batch_size=args.batch_size, shuffle=True, generator=order)
    model = CNN().to(device, memory_format=torch.channels_last)
    # Keep the selected Part 1 CNN's Adam settings and cross-entropy loss.
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
    criterion = nn.CrossEntropyLoss()
    name = "Augmented" if augment else "Clean"
    print(f"{name}: {len(views):,} training views per epoch", flush=True)
    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss = 0.0
        for images, labels in loader:
            images = images.to(device, memory_format=torch.channels_last)
            labels = labels.to(device)
            optimizer.zero_grad()
            loss = criterion(model(images), labels)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * labels.size(0)
        print(f"{name} | epoch {epoch:2d}/{args.epochs} | "
              f"training loss {total_loss / len(views):.4f}", flush=True)
    return model


@torch.inference_mode()
def evaluate(model, loader, device) -> dict:
    model.eval()
    criterion = nn.CrossEntropyLoss(reduction="sum")
    counts = np.zeros((10, 10), dtype=np.int64)
    total_loss = 0.0
    for images, labels in loader:
        images = images.to(device, memory_format=torch.channels_last)
        scores = model(images)
        total_loss += criterion(scores, labels.to(device)).item()
        predicted = scores.argmax(dim=1).cpu().numpy()
        np.add.at(counts, (labels.numpy(), predicted), 1)
    return {
        "test_accuracy": float(np.trace(counts) / counts.sum()),
        "test_loss": total_loss / counts.sum(),
        "per_class_accuracy": (np.diag(counts) / counts.sum(axis=1)).tolist(),
        "confusion_counts": counts.tolist(),
    }


def plot_confusion(results, classes, path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.8), layout="constrained")
    for ax, (name, result) in zip(axes, results.items()):
        counts = np.asarray(result["confusion_counts"])
        rates = 100 * counts / counts.sum(axis=1, keepdims=True)
        heatmap = ax.imshow(rates, vmin=0, vmax=100, cmap="Blues")
        for (row, col), value in np.ndenumerate(rates):
            ax.text(col, row, f"{value:.0f}", ha="center", va="center",
                    color="white" if value >= 60 else "black", fontsize=7)
        ax.set_title(f"{name} training · test accuracy {result['test_accuracy']:.2%}")
        ax.set_xticks(range(len(classes)), classes, rotation=45, ha="right")
        ax.set_yticks(range(len(classes)), classes)
        ax.set_xlabel("Predicted class")
        ax.set_ylabel("True class")
    fig.colorbar(heatmap, ax=axes, label="Percentage within true class")
    fig.savefig(path, dpi=180)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--out-dir", type=Path, default=Path("outputs/task3"))
    parser.add_argument("--train-size", type=int, default=50000)
    # Match Part 1's epoch and batch-size defaults. Part 3 uses two views per image.
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--examples-only", action="store_true", help="Skip CNN training")
    args = parser.parse_args()
    if min(args.epochs, args.batch_size, args.threads) < 1:
        parser.error("epochs, batch size, and threads must be positive")
    # A stratified split needs room for all ten classes on both sides.
    # With all 50,000 images the split is skipped, so no leftover group is needed.
    if not (10 <= args.train_size <= 49990 or args.train_size == 50000):
        parser.error("train size must be 10–49,990 or 50,000")
    if not 0 <= args.seed < 2**32:
        parser.error("seed must be between 0 and 2**32 - 1")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable")
    device_name = args.device
    if device_name == "auto":
        device_name = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(device_name)

    torch.set_num_threads(args.threads)
    source = datasets.CIFAR10(args.data_dir, train=True, download=True)
    indices = np.arange(len(source))
    if args.train_size < len(indices):
        indices, _ = train_test_split(indices, train_size=args.train_size,
                                      stratify=source.targets, random_state=args.seed)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    example_path = args.out_dir / "augmentation_examples.png"
    plot_examples(source, indices, args.seed, example_path)
    print(f"Transformation examples saved to {example_path}", flush=True)
    if args.examples_only:
        return

    # As in Part 1, evaluate on the official test split with only basic preprocessing.
    test = datasets.CIFAR10(args.data_dir, train=False, download=True, transform=PREPROCESS)
    test_loader = DataLoader(test, batch_size=args.batch_size)
    results = {}
    for name, augment in (("Clean", False), ("Augmented", True)):
        model = train_condition(source, indices, augment, args, device)
        results[name] = evaluate(model, test_loader, device)
        print(f"{name} test accuracy: {results[name]['test_accuracy']:.2%}", flush=True)
        del model
    difference = 100 * (results["Augmented"]["test_accuracy"] - results["Clean"]["test_accuracy"])
    summary = {
        "seed": args.seed,
        "device": str(device),
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "learning_rate": 0.001,
        "dropout": 0.2,
        "weight_decay": 0.0001,
        "train_source_images": len(indices),
        "train_views_per_epoch": 2 * len(indices),
        "test_images": len(test),
        "class_order": test.classes,
        "augmentations": list(OPERATIONS),
        "test_accuracy_gain_percentage_points": difference,
        "results": results,
    }
    (args.out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    plot_confusion(results, test.classes, args.out_dir / "test_confusion_matrices.png")
    print(f"Augmented minus clean test accuracy: {difference:+.2f} percentage points",
          flush=True)


if __name__ == "__main__":
    main()
