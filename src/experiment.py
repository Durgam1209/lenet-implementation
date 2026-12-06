import argparse
import json
import random
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import classification_report, confusion_matrix
from torch import nn

from src.data import CLASS_NAMES, MNIST_MEAN, MNIST_STD, get_dataloaders, make_train_loader
from src.models import LeNet, MLPBaseline


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def evaluate_model(model, loader, device, max_misclassified: int = 12):
    model.eval()
    criterion = nn.CrossEntropyLoss()
    total_loss = 0.0
    total_correct = 0
    total = 0
    labels_all = []
    predictions_all = []
    misclassified = []

    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device)
            labels = labels.to(device)
            logits = model(images)
            loss = criterion(logits, labels)
            predictions = logits.argmax(dim=1)

            total_loss += loss.item() * labels.size(0)
            total_correct += (predictions == labels).sum().item()
            total += labels.size(0)
            labels_all.extend(labels.cpu().tolist())
            predictions_all.extend(predictions.cpu().tolist())

            for index in (predictions != labels).nonzero(as_tuple=True)[0].tolist():
                if len(misclassified) >= max_misclassified:
                    break
                misclassified.append(
                    {
                        "image": images[index].detach().cpu().squeeze(0).numpy(),
                        "actual": int(labels[index].item()),
                        "predicted": int(predictions[index].item()),
                    }
                )

    if total == 0:
        raise ValueError("Cannot evaluate on an empty data loader.")

    return {
        "loss": total_loss / total,
        "accuracy": total_correct / total,
        "labels": labels_all,
        "predictions": predictions_all,
        "misclassified": misclassified,
    }


def train_model(model, train_loader, val_loader, epochs: int, learning_rate: float, device):
    model = model.to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.SGD(
        model.parameters(),
        lr=learning_rate,
        momentum=0.9,
    )
    history = {"train_loss": [], "val_loss": [], "train_accuracy": [], "val_accuracy": []}
    best_val_loss = float("inf")
    best_epoch = 0
    best_state = None

    for epoch in range(epochs):
        model.train()
        train_loss_total = 0.0
        train_correct = 0
        train_count = 0
        for images, labels in train_loader:
            images = images.to(device)
            labels = labels.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(images)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()

            train_loss_total += loss.item() * labels.size(0)
            train_correct += (logits.argmax(dim=1) == labels).sum().item()
            train_count += labels.size(0)

        validation = evaluate_model(model, val_loader, device, max_misclassified=0)
        train_loss = train_loss_total / train_count
        train_accuracy = train_correct / train_count
        history["train_loss"].append(train_loss)
        history["val_loss"].append(validation["loss"])
        history["train_accuracy"].append(train_accuracy)
        history["val_accuracy"].append(validation["accuracy"])
        print(
            f"Epoch {epoch + 1:02d}/{epochs} | "
            f"train loss {train_loss:.4f} | "
            f"val loss {validation['loss']:.4f} | "
            f"train acc {train_accuracy:.2%} | "
            f"val acc {validation['accuracy']:.2%}"
        )

        if validation["loss"] < best_val_loss:
            best_val_loss = validation["loss"]
            best_epoch = epoch + 1
            best_state = {
                name: tensor.detach().cpu().clone()
                for name, tensor in model.state_dict().items()
            }

    if best_state is None:
        raise ValueError("Training requires at least one epoch and a non-empty validation set.")
    model.load_state_dict(best_state)
    return model, history, best_epoch, best_val_loss


def _save_training_plot(histories, output_path: Path) -> None:
    figure, axes = plt.subplots(1, 2, figsize=(11, 4))
    for name, history in histories.items():
        epochs = range(1, len(history["train_loss"]) + 1)
        axes[0].plot(epochs, history["train_loss"], label=f"{name} train")
        axes[0].plot(epochs, history["val_loss"], linestyle="--", label=f"{name} val")
        axes[1].plot(epochs, history["train_accuracy"], label=f"{name} train")
        axes[1].plot(epochs, history["val_accuracy"], linestyle="--", label=f"{name} val")
    axes[0].set(title="Cross-entropy loss", xlabel="Epoch", ylabel="Loss")
    axes[1].set(title="Accuracy", xlabel="Epoch", ylabel="Accuracy")
    for axis in axes:
        axis.grid(alpha=0.25)
        axis.legend()
    figure.tight_layout()
    figure.savefig(output_path, dpi=160)
    plt.close(figure)


def _save_confusion_plot(results, output_path: Path) -> None:
    figure, axes = plt.subplots(1, len(results), figsize=(6 * len(results), 5))
    axes = np.atleast_1d(axes)
    for axis, (name, result) in zip(axes, results.items()):
        matrix = confusion_matrix(
            result["labels"], result["predictions"], labels=range(10)
        )
        image = axis.imshow(matrix, cmap="Blues")
        axis.set(title=name, xlabel="Predicted digit", ylabel="Actual digit")
        axis.set_xticks(range(10))
        axis.set_yticks(range(10))
        figure.colorbar(image, ax=axis, fraction=0.046, pad=0.04)
    figure.tight_layout()
    figure.savefig(output_path, dpi=160)
    plt.close(figure)


def _save_misclassified_plot(errors, output_path: Path, model_name: str) -> None:
    columns = 4
    rows = max(1, (len(errors) + columns - 1) // columns)
    figure, axes = plt.subplots(rows, columns, figsize=(columns * 2.2, rows * 2.4))
    axes = np.asarray(axes).reshape(-1)
    for axis in axes:
        axis.axis("off")
    for axis, item in zip(axes, errors):
        image = item["image"] * MNIST_STD + MNIST_MEAN
        axis.imshow(np.clip(image, 0.0, 1.0), cmap="gray")
        axis.set_title(f"true {item['actual']} / pred {item['predicted']}")
        axis.axis("off")
    figure.suptitle(f"{model_name}: sample test errors")
    figure.tight_layout()
    figure.savefig(output_path, dpi=160)
    plt.close(figure)


def run_experiment(
    data_dir: str | Path,
    output_dir: str | Path,
    epochs: int = 10,
    batch_size: int = 64,
    learning_rate: float = 0.01,
    seed: int = 42,
):
    if epochs <= 0:
        raise ValueError("Epoch count must be positive.")
    output_dir = Path(output_dir)
    checkpoint_dir = output_dir / "checkpoints"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    seed_everything(seed)
    data = get_dataloaders(data_dir=data_dir, batch_size=batch_size, seed=seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model_factories = {"LeNet": LeNet, "MLP baseline": MLPBaseline}
    histories = {}
    test_results = {}
    report = {
        "dataset": "MNIST",
        "train_examples": len(data["train_dataset"]),
        "validation_examples": len(data["val_dataset"]),
        "test_examples": len(data["test_dataset"]),
        "seed": seed,
        "epochs": epochs,
        "batch_size": batch_size,
        "optimizer": "SGD",
        "learning_rate": learning_rate,
        "device": str(device),
        "models": {},
    }

    for name, factory in model_factories.items():
        seed_everything(seed)
        model = factory()
        train_loader = make_train_loader(
            data["train_dataset"],
            batch_size=batch_size,
            seed=seed,
        )
        model, history, best_epoch, best_val_loss = train_model(
            model,
            train_loader,
            data["val_loader"],
            epochs=epochs,
            learning_rate=learning_rate,
            device=device,
        )
        histories[name] = history
        checkpoint_path = checkpoint_dir / f"{name.lower().replace(' ', '_')}.pth"
        torch.save(
            {
                "model_state_dict": {
                    key: tensor.detach().cpu()
                    for key, tensor in model.state_dict().items()
                },
                "model_name": name,
                "seed": seed,
                "best_epoch": best_epoch,
                "best_val_loss": best_val_loss,
            },
            checkpoint_path,
        )

        result = evaluate_model(model, data["test_loader"], device)
        test_results[name] = result
        report["models"][name] = {
            "parameters": sum(parameter.numel() for parameter in model.parameters()),
            "best_epoch": best_epoch,
            "best_validation_loss": best_val_loss,
            "test_loss": result["loss"],
            "test_accuracy": result["accuracy"],
            "classification_report": classification_report(
                result["labels"],
                result["predictions"],
                labels=list(range(10)),
                target_names=CLASS_NAMES,
                output_dict=True,
                zero_division=0,
            ),
            "checkpoint": str(checkpoint_path),
        }
        print(
            f"{name}: {result['accuracy']:.2%} test accuracy "
            f"(best validation epoch {best_epoch})"
        )

    _save_training_plot(histories, output_dir / "training_curves.png")
    _save_confusion_plot(test_results, output_dir / "confusion_matrices.png")
    for name, result in test_results.items():
        filename = f"misclassified_{name.lower().replace(' ', '_')}.png"
        _save_misclassified_plot(
            result["misclassified"],
            output_dir / filename,
            name,
        )
    report_path = output_dir / "metrics.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Metrics and plots saved to: {output_dir}")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train and compare LeNet with a parameter-matched MLP on MNIST."
    )
    parser.add_argument("--data-dir", default=".mnist-cache")
    parser.add_argument("--output-dir", default="outputs")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--learning-rate", type=float, default=0.01)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    run_experiment(
        data_dir=args.data_dir,
        output_dir=args.output_dir,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
