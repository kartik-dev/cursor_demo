#!/usr/bin/env python3
"""
NVIDIA GPU Training in Cloudera Machine Learning (CML) - TensorFlow
===================================================================
This script demonstrates how to use NVIDIA GPUs with TensorFlow in CML.
Uses Fashion MNIST as a Computer Vision example.

CML Setup: When creating a session, select a GPU configuration (e.g., 1 GPU).
TensorFlow automatically uses GPU when available (no code changes needed).
"""

# Install dependencies (run once in CML - use %pip in Jupyter/IPython)
# %pip install tensorflow scikit-learn pandas matplotlib

import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, classification_report


def check_gpu_availability():
    """Verify NVIDIA GPU is available and list physical devices."""
    gpus = tf.config.list_physical_devices("GPU")
    if gpus:
        print(f"✓ GPU Available: {len(gpus)} GPU(s) detected")
        for gpu in gpus:
            print(f"  - {gpu}")
        return True
    else:
        print("⚠ No GPU detected - TensorFlow will use CPU")
        return False


def main():
    # 1. Check GPU availability
    check_gpu_availability()

    # 2. Load Fashion MNIST dataset
    (train_images, train_labels), (test_images, test_labels) = (
        tf.keras.datasets.fashion_mnist.load_data()
    )

    # Normalize and reshape for CNN
    train_images = train_images.astype("float32") / 255.0
    test_images = test_images.astype("float32") / 255.0
    train_images = train_images.reshape(-1, 28, 28, 1)
    test_images = test_images.reshape(-1, 28, 28, 1)

    # 3. Build CNN model (runs on GPU automatically when available)
    model = tf.keras.Sequential([
        tf.keras.layers.Conv2D(32, (3, 3), activation="relu", padding="same", input_shape=(28, 28, 1)),
        tf.keras.layers.BatchNormalization(),
        tf.keras.layers.MaxPool2D(pool_size=(2, 2), strides=2),
        tf.keras.layers.Conv2D(64, (3, 3), activation="relu"),
        tf.keras.layers.BatchNormalization(),
        tf.keras.layers.MaxPool2D(pool_size=(2, 2)),
        tf.keras.layers.Flatten(),
        tf.keras.layers.Dense(600),
        tf.keras.layers.Dropout(0.25),
        tf.keras.layers.Dense(120),
        tf.keras.layers.Dense(10),
    ])

    model.compile(
        optimizer="adam",
        loss=tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True),
        metrics=["accuracy"],
    )

    # 4. Train the model (GPU-accelerated when available)
    print("\nTraining model...")
    history = model.fit(train_images, train_labels, epochs=5, batch_size=100)

    # 5. Evaluate
    test_loss, test_acc = model.evaluate(test_images, test_labels, verbose=2)
    print(f"\nTest accuracy: {test_acc:.2%}")

    # Predictions and classification report
    predictions = model.predict(test_images)
    pred_labels = np.argmax(predictions, axis=1)

    print("\n" + "=" * 50)
    print("Classification Report:")
    print(classification_report(test_labels, pred_labels))
    print("\nConfusion Matrix:")
    print(confusion_matrix(test_labels, pred_labels))

    # Plot training curves
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
    ax1.plot(history.history["loss"], color="blue")
    ax1.set_title("Training Loss")
    ax2.plot(history.history["accuracy"], color="green")
    ax2.set_title("Training Accuracy")
    plt.tight_layout()
    plt.savefig("training_results_tf.png")
    print("\nTraining plot saved to training_results_tf.png")


if __name__ == "__main__":
    main()
