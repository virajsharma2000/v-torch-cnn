# v-torch-cnn

Simple convolutional neural network experiments using PyTorch.

## Project summary

This repository contains a small convolutional classifier for digit recognition trained on the SVHN (cropped_digits) dataset via the `datasets` library. It includes training and inference scripts, and a saved weights file produced by training.

## Files

- `digit-classifier.py` — training script. Builds the `DigitClassifier` model, trains on the SVHN `cropped_digits` training split (uses batches of 100, Adam optimizer with lr=1e-4, CrossEntropyLoss), and saves the trained weights to `digit_classifier_weights.pth`.
- `cnn_model_use.py` — simple evaluation / usage script. Loads a small portion of the SVHN test split, loads model weights, runs the model on examples and prints predictions vs labels.
- `digit_classifier_weights.pth` — example saved model weights (created by `digit-classifier.py`).
- `LICENSE` — project license.

## Model architecture

The `DigitClassifier` is a sequence of convolutional layers with LeakyReLU activations followed by an AdaptiveAvgPool2d and a final linear layer to 10 classes. The chain of channels (increasing depth) ends with a fully-connected layer of size 330 -> 10.

Key points:
- Input: RGB images (3 channels) converted with `torchvision.transforms.ToTensor()`
- Several Conv2d + LeakyReLU blocks
- `AdaptiveAvgPool2d(1)` + `Flatten()` before `Linear(330, 10)`

## Training

The training script `digit-classifier.py`:
- Loads the SVHN dataset (`datasets.load_dataset("svhn", 'cropped_digits')`)
- Uses batches of 100 and trains for multiple epochs (the script loops 29 epochs in the provided file)
- Optimizer: `torch.optim.Adam` (lr=1e-4)
- Loss: `torch.nn.CrossEntropyLoss(ignore_index=-1)`
- Saves weights to `digit_classifier_weights.pth` in the working directory.

Notes:
- The training script moves the model and data to CUDA (`.cuda()` / `to('cuda:0')`). A CUDA-capable GPU is recommended for reasonable speed.

## Inference / Evaluation

The evaluation script `cnn_model_use.py`:
- Loads a subset of the SVHN `test` split (the example takes 100 entries)
- Constructs the same `DigitClassifier` and calls `model.load_state_dict(torch.load(...))`
- The script in the repository loads weights from an absolute path: `/home/yash/torchwork/digit_classifier_weights.pth`. If you saved weights locally with the training script, either move the saved `digit_classifier_weights.pth` to that location or edit `cnn_model_use.py` to point to the relative path `digit_classifier_weights.pth`.

## Requirements

- Python 3.8+
- torch
- torchvision
- datasets (Hugging Face `datasets`)

Install with pip, for example:

    pip install torch torchvision datasets

(Confirm the correct torch package for your CUDA version.)

## Usage

- Train: run `python3 digit-classifier.py` from the repository root.
- Evaluate / quick test: run `python3 cnn_model_use.py` (ensure the `torch` device and weight path are correct).

## Notes and TODOs

- Add proper argument parsing (paths, device, hyperparameters) to both scripts.
- Add dataset download / cache instructions if needed.
- Consider replacing manual batching with a proper DataLoader for performance and reliability.

## License

See the `LICENSE` file for license details.
