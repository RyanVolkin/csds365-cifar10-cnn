# CIFAR-10 CNN Image Classifier

A PyTorch convolutional neural network for training and classifying images from the [CIFAR-10 dataset](https://www.cs.toronto.edu/~kriz/cifar.html). The project trains a CNN, saves the trained model, predicts the class of an individual image, and visualizes the feature maps from the first convolutional layer.

## CIFAR-10 Classes

- Airplane
- Automobile
- Bird
- Cat
- Deer
- Dog
- Frog
- Horse
- Ship
- Truck

## Model Architecture

The network contains:

- Convolutional and ReLU layers
- Batch normalization
- Max pooling
- Dropout
- Fully connected output layers

Training uses cross-entropy loss and the Adam optimizer.

## Requirements

- Python 3
- PyTorch
- torchvision
- Pillow
- Matplotlib

CUDA is optional. The script automatically uses a CUDA GPU when PyTorch detects one.

## Setup

Create and activate a virtual environment from the repository root:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

Install the dependencies:

```powershell
pip install torch torchvision pillow matplotlib
```

Place the CIFAR-10 Python data files in:

```text
data/cifar-10-batches-py/
```

The directory should contain `batches.meta`, `data_batch_1` through `data_batch_5`, and `test_batch`.

## Training

Run:

```powershell
python classify.py train
```

The default training configuration is:

- 10 epochs
- Batch size of 100
- Learning rate of `0.001`
- Horizontal flips and random cropping for training augmentation

Training progress and test accuracy are printed after each epoch. The trained model is saved to:

```text
model/cifar10_model.pth
```

## Test an Image

After training, classify an image with:

```powershell
python classify.py test path\to\image.jpg
```

For example:

```powershell
python classify.py test cat.png
```

The script prints the predicted CIFAR-10 class and writes the first convolutional layer's feature maps to `CONV_rslt.png`.

![Convolutional feature maps](CONV_rslt.png)

## Repository Layout

```text
classify.py                 Training and image-test script
model/cifar10_model.pth     Saved trained model
data/cifar-10-batches-py/   CIFAR-10 dataset files
CONV_rslt.png               Generated convolutional feature-map visualization
```
