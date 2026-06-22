"""Handwritten character recognition with a Convolutional Neural Network.

This script trains a CNN for handwritten digit or character recognition.
MNIST digits are supported out of the box. EMNIST can be used when
`tensorflow-datasets` is installed. A custom image folder can also be used.

Examples:
    python P2.py --dataset mnist --epochs 5
    python P2.py --dataset emnist --emnist-config letters --epochs 5
    python P2.py --dataset custom --data-dir dataset --epochs 10
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")

import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf


def normalize_images(images: np.ndarray) -> np.ndarray:
    images = images.astype("float32") / 255.0
    if images.ndim == 3:
        images = np.expand_dims(images, axis=-1)
    return images


def load_mnist() -> tuple[tf.data.Dataset, tf.data.Dataset, int, tuple[int, int, int]]:
    (x_train, y_train), (x_test, y_test) = tf.keras.datasets.mnist.load_data()
    x_train = normalize_images(x_train)
    x_test = normalize_images(x_test)
    y_train = tf.keras.utils.to_categorical(y_train, 10)
    y_test = tf.keras.utils.to_categorical(y_test, 10)

    train_ds = tf.data.Dataset.from_tensor_slices((x_train, y_train))
    test_ds = tf.data.Dataset.from_tensor_slices((x_test, y_test))
    return train_ds, test_ds, 10, (28, 28, 1)


def load_emnist(config: str) -> tuple[tf.data.Dataset, tf.data.Dataset, int, tuple[int, int, int]]:
    try:
        import tensorflow_datasets as tfds
    except ImportError as exc:
        raise ImportError(
            "Install tensorflow-datasets to use EMNIST: pip install tensorflow-datasets"
        ) from exc

    train_ds, test_ds = tfds.load(
        f"emnist/{config}",
        split=["train", "test"],
        as_supervised=True,
    )
    info = tfds.builder(f"emnist/{config}").info
    num_classes = info.features["label"].num_classes

    def prepare(image: tf.Tensor, label: tf.Tensor) -> tuple[tf.Tensor, tf.Tensor]:
        image = tf.cast(image, tf.float32) / 255.0
        image = tf.image.resize(image, (28, 28))
        label = tf.one_hot(label, num_classes)
        return image, label

    return train_ds.map(prepare), test_ds.map(prepare), num_classes, (28, 28, 1)


def load_custom_dataset(
    data_dir: Path,
    image_size: tuple[int, int],
    batch_size: int,
) -> tuple[tf.data.Dataset, tf.data.Dataset, int, tuple[int, int, int]]:
    if not data_dir.exists():
        raise FileNotFoundError(f"Custom dataset folder was not found: {data_dir}")

    train_ds = tf.keras.utils.image_dataset_from_directory(
        data_dir,
        validation_split=0.2,
        subset="training",
        seed=42,
        image_size=image_size,
        color_mode="grayscale",
        batch_size=batch_size,
        label_mode="categorical",
    )
    val_ds = tf.keras.utils.image_dataset_from_directory(
        data_dir,
        validation_split=0.2,
        subset="validation",
        seed=42,
        image_size=image_size,
        color_mode="grayscale",
        batch_size=batch_size,
        label_mode="categorical",
    )

    num_classes = len(train_ds.class_names)
    normalizer = tf.keras.layers.Rescaling(1.0 / 255)
    train_ds = train_ds.map(lambda images, labels: (normalizer(images), labels))
    val_ds = val_ds.map(lambda images, labels: (normalizer(images), labels))
    return train_ds, val_ds, num_classes, (*image_size, 1)


def batch_dataset(dataset: tf.data.Dataset, batch_size: int) -> tf.data.Dataset:
    return dataset.shuffle(1000).batch(batch_size).prefetch(tf.data.AUTOTUNE)


def build_cnn(input_shape: tuple[int, int, int], num_classes: int) -> tf.keras.Model:
    model = tf.keras.Sequential(
        [
            tf.keras.layers.Input(shape=input_shape),
            tf.keras.layers.Conv2D(32, (3, 3), activation="relu"),
            tf.keras.layers.MaxPooling2D((2, 2)),
            tf.keras.layers.Conv2D(64, (3, 3), activation="relu"),
            tf.keras.layers.MaxPooling2D((2, 2)),
            tf.keras.layers.Conv2D(128, (3, 3), activation="relu"),
            tf.keras.layers.Flatten(),
            tf.keras.layers.Dense(128, activation="relu"),
            tf.keras.layers.Dropout(0.3),
            tf.keras.layers.Dense(num_classes, activation="softmax"),
        ]
    )
    model.compile(
        optimizer="adam",
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def plot_training_history(history: tf.keras.callbacks.History, output_path: Path) -> None:
    plt.figure(figsize=(8, 4))
    plt.plot(history.history["accuracy"], label="train accuracy")
    plt.plot(history.history["val_accuracy"], label="validation accuracy")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.title("CNN Training Accuracy")
    plt.legend()
    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path)
    plt.close()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a CNN for handwritten recognition.")
    parser.add_argument(
        "--dataset",
        choices=["mnist", "emnist", "custom"],
        default="mnist",
        help="Dataset to train on.",
    )
    parser.add_argument(
        "--emnist-config",
        default="letters",
        help="EMNIST configuration, such as letters, balanced, digits, or byclass.",
    )
    parser.add_argument("--data-dir", type=Path, default=Path("dataset"))
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--model-out", type=Path, default=Path("models/handwritten_cnn.keras"))
    parser.add_argument("--plot-out", type=Path, default=Path("outputs/training_accuracy.png"))
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    if args.dataset == "mnist":
        train_ds, test_ds, num_classes, input_shape = load_mnist()
        train_ds = batch_dataset(train_ds, args.batch_size)
        test_ds = test_ds.batch(args.batch_size).prefetch(tf.data.AUTOTUNE)
    elif args.dataset == "emnist":
        train_ds, test_ds, num_classes, input_shape = load_emnist(args.emnist_config)
        train_ds = batch_dataset(train_ds, args.batch_size)
        test_ds = test_ds.batch(args.batch_size).prefetch(tf.data.AUTOTUNE)
    else:
        train_ds, test_ds, num_classes, input_shape = load_custom_dataset(
            args.data_dir,
            image_size=(28, 28),
            batch_size=args.batch_size,
        )
        train_ds = train_ds.prefetch(tf.data.AUTOTUNE)
        test_ds = test_ds.prefetch(tf.data.AUTOTUNE)

    model = build_cnn(input_shape=input_shape, num_classes=num_classes)
    model.summary()

    history = model.fit(
        train_ds,
        validation_data=test_ds,
        epochs=args.epochs,
    )

    loss, accuracy = model.evaluate(test_ds, verbose=0)
    print(f"\nTest loss: {loss:.4f}")
    print(f"Test accuracy: {accuracy:.4f}")

    args.model_out.parent.mkdir(parents=True, exist_ok=True)
    model.save(args.model_out)
    plot_training_history(history, args.plot_out)
    print(f"Saved model to {args.model_out}")
    print(f"Saved training plot to {args.plot_out}")


if __name__ == "__main__":
    main()
