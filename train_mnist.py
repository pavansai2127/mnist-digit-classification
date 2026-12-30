"""Train and evaluate a convolutional neural network on the MNIST dataset."""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf


def build_model() -> tf.keras.Model:
    """Create the CNN used to classify 28-by-28 grayscale digit images."""
    model = tf.keras.Sequential(
        [
            tf.keras.layers.Input(shape=(28, 28, 1)),
            tf.keras.layers.Conv2D(32, kernel_size=3, activation="relu"),
            tf.keras.layers.MaxPooling2D(pool_size=2),
            tf.keras.layers.Conv2D(64, kernel_size=3, activation="relu"),
            tf.keras.layers.MaxPooling2D(pool_size=2),
            tf.keras.layers.Flatten(),
            tf.keras.layers.Dense(128, activation="relu"),
            tf.keras.layers.Dropout(0.3),
            tf.keras.layers.Dense(10, activation="softmax"),
        ]
    )
    model.compile(
        optimizer="adam",
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def plot_history(history: tf.keras.callbacks.History, output_path: Path) -> None:
    """Save training and validation accuracy/loss curves."""
    figure, axes = plt.subplots(1, 2, figsize=(12, 4))

    axes[0].plot(history.history["accuracy"], label="Training")
    axes[0].plot(history.history["val_accuracy"], label="Validation")
    axes[0].set(title="Accuracy", xlabel="Epoch", ylabel="Accuracy")
    axes[0].legend()

    axes[1].plot(history.history["loss"], label="Training")
    axes[1].plot(history.history["val_loss"], label="Validation")
    axes[1].set(title="Loss", xlabel="Epoch", ylabel="Loss")
    axes[1].legend()

    figure.tight_layout()
    figure.savefig(output_path, dpi=150)
    plt.close(figure)


def plot_predictions(
    model: tf.keras.Model,
    images: np.ndarray,
    labels: np.ndarray,
    output_path: Path,
) -> None:
    """Save predictions for the first ten test images."""
    probabilities = model.predict(images[:10], verbose=0)
    predictions = np.argmax(probabilities, axis=1)
    figure, axes = plt.subplots(2, 5, figsize=(12, 5))

    for index, axis in enumerate(axes.flat):
        axis.imshow(images[index].squeeze(), cmap="gray")
        color = "green" if predictions[index] == labels[index] else "red"
        axis.set_title(
            f"Pred: {predictions[index]} | True: {labels[index]}",
            color=color,
        )
        axis.axis("off")

    figure.tight_layout()
    figure.savefig(output_path, dpi=150)
    plt.close(figure)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train a CNN to classify handwritten MNIST digits."
    )
    parser.add_argument("--epochs", type=int, default=5, help="Training epochs.")
    parser.add_argument(
        "--batch-size", type=int, default=128, help="Mini-batch size."
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs"),
        help="Directory for the model and generated plots.",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("--epochs must be at least 1")
    if args.batch_size < 1:
        parser.error("--batch-size must be at least 1")
    return args


def main() -> None:
    args = parse_args()
    tf.keras.utils.set_random_seed(args.seed)

    (x_train, y_train), (x_test, y_test) = tf.keras.datasets.mnist.load_data()
    x_train = x_train.astype("float32") / 255.0
    x_test = x_test.astype("float32") / 255.0
    x_train = np.expand_dims(x_train, axis=-1)
    x_test = np.expand_dims(x_test, axis=-1)

    model = build_model()
    history = model.fit(
        x_train,
        y_train,
        epochs=args.epochs,
        batch_size=args.batch_size,
        validation_split=0.1,
        verbose=2,
    )

    test_loss, test_accuracy = model.evaluate(x_test, y_test, verbose=0)
    print(f"Test loss: {test_loss:.4f}")
    print(f"Test accuracy: {test_accuracy:.2%}")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    model.save(args.output_dir / "mnist_cnn.keras")
    plot_history(history, args.output_dir / "training_history.png")
    plot_predictions(
        model,
        x_test,
        y_test,
        args.output_dir / "sample_predictions.png",
    )
    print(f"Saved model and plots to: {args.output_dir}")


if __name__ == "__main__":
    main()
