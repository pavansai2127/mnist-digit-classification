# MNIST Digit Classification

A convolutional neural network (CNN) built with TensorFlow/Keras to classify
handwritten digits from the MNIST dataset. This project was created for Slash
Mark Machine Learning Internship Task 3.

## Model architecture

The network accepts 28 × 28 grayscale images and contains:

1. A 32-filter 3 × 3 convolution with ReLU, followed by 2 × 2 max pooling.
2. A 64-filter 3 × 3 convolution with ReLU, followed by 2 × 2 max pooling.
3. A flatten layer, a 128-unit ReLU dense layer, and 30% dropout.
4. A 10-unit softmax output layer for digit classes 0 through 9.

It is trained with the Adam optimizer and sparse categorical cross-entropy.
MNIST images are normalized to the `[0, 1]` range and reshaped to include a
single grayscale channel.

## Setup

Python 3.9 or newer is recommended. Create and activate a virtual environment,
then install the project dependencies:

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

## Train and evaluate

Run the training script from the repository root:

```bash
python train_mnist.py
```

The script downloads MNIST through Keras on the first run, trains for five
epochs by default, evaluates on the held-out test set, and writes these files
to `outputs/`:

- `mnist_cnn.keras` — trained Keras model.
- `training_history.png` — training and validation accuracy/loss curves.
- `sample_predictions.png` — predictions and true labels for ten test images.

Training settings can be changed from the command line:

```bash
python train_mnist.py --epochs 10 --batch-size 64 --output-dir outputs
```

## Example evaluation output

Results vary slightly with the environment and training run. A typical run
prints output in this format:

```text
Test loss: 0.0456
Test accuracy: 98.75%
Saved model and plots to: outputs
```

Generated model and plot files are ignored by Git and are not included in the
repository.
