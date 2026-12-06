# LeNet on MNIST

A reproducible PyTorch image-classification project that trains a LeNet-style
CNN and compares it with a similarly sized multilayer perceptron (MLP) on the
same MNIST split.

## Experiment flow

```mermaid
flowchart TD
    A["MNIST handwritten digits"] --> B["Pad to 32 x 32<br/>normalize pixels"]
    B --> C["Seeded split<br/>55,000 train / 5,000 validation"]
    C --> D["Train LeNet CNN"]
    C --> E["Train parameter-matched MLP"]
    D --> F["Select best validation checkpoint"]
    E --> G["Select best validation checkpoint"]
    F --> H["Evaluate both once on 10,000 test images"]
    G --> H
    H --> I["Accuracy and per-digit scores"]
    H --> J["Confusion matrices and example errors"]
```

Both models use the same split, batch size, epoch count, and SGD settings.
Labels are used for supervised training and evaluation. The MLP baseline helps
show what the convolutional model gains over a dense classifier with a similar
number of parameters.

## Models

| Model | Architecture | Parameters |
|---|---|---:|
| LeNet-style CNN | Conv/pool feature extractor, then `120 -> 84 -> 10` classifier | 61,706 |
| MLP baseline | `1024 -> 64 -> 10` fully connected classifier | 66,250 |

The LeNet follows the project notebook's design: one-channel `32 x 32` inputs,
convolutions, ReLU activations, average pooling, and a 10-class output layer.
The MLP receives the same padded and normalized images, flattened before its
dense layers.

## Setup and run

Python 3.10+ is recommended. From this folder:

```bash
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# macOS/Linux:
# source .venv/bin/activate

python -m pip install -r requirements.txt
python -m src.experiment --epochs 10 --seed 42
```

The first run downloads MNIST into `.mnist-cache/`; the dataset is excluded
from version control. The experiment uses CPU by default and automatically
uses CUDA when available.

Results and model checkpoints are written to `outputs/`:

- `metrics.json`: seed, split sizes, best validation epoch, test metrics, and
  per-digit precision/recall/F1 for each model.
- `training_curves.png`: training/validation loss and accuracy.
- `confusion_matrices.png`: test-set confusion matrices.
- `misclassified_lenet.png` and `misclassified_mlp_baseline.png`: up to 12
  test examples per model, labeled with true and predicted digits.
- `checkpoints/`: best-validation model weights (ignored by Git).

## Measured results

Fresh CPU run from this repository: seed `42`, 10 epochs, batch size `64`,
learning rate `0.01`, and a 55,000/5,000 train/validation split. Each model
checkpoint was selected by lowest validation loss and evaluated on the same
10,000-image test set.

| Model | Best epoch | Test loss | Test accuracy | Macro F1 |
|---|---:|---:|---:|---:|
| LeNet-style CNN | 7 | 0.0349 | 98.90% | 98.88% |
| MLP baseline | 9 | 0.0799 | 97.48% | 97.45% |

Here, **best epoch** means the epoch with the lowest validation loss.
**Macro F1** is the average F1 score across the 10 digits, giving each digit
equal weight. LeNet scored 1.42 percentage points higher in test accuracy.
That is consistent with convolution and pooling helping capture local image
patterns, though this small comparison does not isolate architecture from all
other factors.

The full per-digit metrics and experiment configuration are in
[`outputs/metrics.json`](outputs/metrics.json).

The reported run used Python 3.12.1 and these package versions on CPU:
PyTorch 2.15.0+cpu, torchvision 0.29.2+cpu, scikit-learn 1.9.1,
matplotlib 3.11.2, and NumPy 2.5.5.

### Training curves

![Training and validation curves](outputs/training_curves.png)

### Test-set confusion matrices

![Confusion matrices for both models](outputs/confusion_matrices.png)

### Example LeNet errors

![Example LeNet misclassifications](outputs/misclassified_lenet.png)

## Tests

Tests use synthetic data and do not download MNIST:

```bash
python -m unittest discover -s tests -v
```

They cover model output shapes, deterministic data splitting and shuffling,
training/validation behavior, and test evaluation.

## Existing notebook result

The original [LeNet notebook](lenet.ipynb) contains a recorded run reporting
**99.22% validation accuracy** and **99.10% test accuracy** after 20 epochs.
Those are separate saved notebook outputs; they use a different run and should
not be conflated with the 10-epoch modular comparison above.

The notebook's MNIST files in the original `data/` folder are empty placeholders.
The modular workflow uses a separate `.mnist-cache/` directory, so it leaves
those files untouched.

## Scope and limitations

This is a classic MNIST benchmark, not a novel architecture or a claim of
state-of-the-art performance. The CNN/MLP comparison is a small educational
experiment; the shared optimizer settings are not independently tuned for each
model. No license is included.
