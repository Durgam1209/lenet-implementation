import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
from torch.utils.data import Dataset

from src.data import get_dataloaders
from src.experiment import evaluate_model, run_experiment, seed_everything, train_model
from src.models import LeNet, MLPBaseline


class FakeMNIST(Dataset):
    classes = [str(index) for index in range(10)]

    def __init__(self, train, transform):
        self.size = 12 if train else 5
        self.images = torch.rand(self.size, 1, 32, 32)
        self.labels = torch.arange(self.size)

    def __len__(self):
        return self.size

    def __getitem__(self, index):
        return self.images[index], self.labels[index]


class LeNetProjectTests(unittest.TestCase):
    def test_models_accept_project_input_and_emit_ten_logits(self):
        images = torch.randn(4, 1, 32, 32)
        for model in (LeNet(), MLPBaseline()):
            with self.subTest(model=type(model).__name__):
                self.assertEqual(tuple(model(images).shape), (4, 10))

    @patch("src.data.datasets.MNIST", side_effect=lambda root, train, **kw: FakeMNIST(train, kw["transform"]))
    def test_dataset_split_and_loader_order_are_seeded(self, _mnist):
        first = get_dataloaders(
            data_dir="unused",
            batch_size=4,
            seed=7,
            train_size=8,
            val_size=4,
            download=False,
        )
        second = get_dataloaders(
            data_dir="unused",
            batch_size=4,
            seed=7,
            train_size=8,
            val_size=4,
            download=False,
        )
        self.assertEqual(first["train_dataset"].indices, second["train_dataset"].indices)
        self.assertEqual(first["val_dataset"].indices, second["val_dataset"].indices)
        first_labels = torch.cat([labels for _, labels in first["train_loader"]])
        second_labels = torch.cat([labels for _, labels in second["train_loader"]])
        self.assertTrue(torch.equal(first_labels, second_labels))

    def test_training_evaluation_and_best_checkpoint_state(self):
        images = torch.randn(20, 1, 32, 32)
        labels = torch.arange(20) % 10
        train_loader = torch.utils.data.DataLoader(
            torch.utils.data.TensorDataset(images[:16], labels[:16]),
            batch_size=8,
        )
        val_loader = torch.utils.data.DataLoader(
            torch.utils.data.TensorDataset(images[16:], labels[16:]),
            batch_size=4,
        )
        seed_everything(11)
        model = MLPBaseline()
        model, history, best_epoch, _ = train_model(
            model,
            train_loader,
            val_loader,
            epochs=2,
            learning_rate=0.01,
            device=torch.device("cpu"),
        )
        result = evaluate_model(model, val_loader, torch.device("cpu"))

        self.assertEqual(len(history["train_loss"]), 2)
        self.assertIn(best_epoch, (1, 2))
        self.assertEqual(len(result["labels"]), 4)
        self.assertEqual(len(result["predictions"]), 4)
        self.assertGreaterEqual(result["accuracy"], 0.0)
        self.assertLessEqual(result["accuracy"], 1.0)

    def test_experiment_writes_metrics_checkpoints_and_plots(self):
        train_data = torch.utils.data.TensorDataset(
            torch.randn(8, 1, 32, 32),
            torch.arange(8),
        )
        val_data = torch.utils.data.TensorDataset(
            torch.randn(4, 1, 32, 32),
            torch.arange(4),
        )
        test_data = torch.utils.data.TensorDataset(
            torch.randn(5, 1, 32, 32),
            torch.arange(5),
        )
        data = {
            "train_dataset": train_data,
            "val_dataset": val_data,
            "test_dataset": test_data,
            "val_loader": torch.utils.data.DataLoader(val_data, batch_size=4),
            "test_loader": torch.utils.data.DataLoader(test_data, batch_size=5),
        }

        with tempfile.TemporaryDirectory() as directory:
            with patch("src.experiment.get_dataloaders", return_value=data):
                report = run_experiment(
                    data_dir="unused",
                    output_dir=directory,
                    epochs=1,
                    batch_size=4,
                    seed=5,
                )
            root = Path(directory)
            for name in (
                "metrics.json",
                "training_curves.png",
                "confusion_matrices.png",
                "misclassified_lenet.png",
                "misclassified_mlp_baseline.png",
            ):
                self.assertTrue((root / name).is_file(), name)
            self.assertTrue((root / "checkpoints" / "lenet.pth").is_file())
            self.assertTrue((root / "checkpoints" / "mlp_baseline.pth").is_file())
            checkpoint = torch.load(
                root / "checkpoints" / "lenet.pth",
                map_location="cpu",
                weights_only=True,
            )
            self.assertTrue(
                all(
                    tensor.device.type == "cpu"
                    for tensor in checkpoint["model_state_dict"].values()
                )
            )

        self.assertIn("LeNet", report["models"])
        self.assertIn("MLP baseline", report["models"])
        self.assertEqual(report["seed"], 5)


if __name__ == "__main__":
    unittest.main()
