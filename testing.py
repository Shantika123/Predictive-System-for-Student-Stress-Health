import os

import numpy as np
import tensorflow as tf
from tensorflow.keras.preprocessing.image import load_img, img_to_array

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "model", "emotion_model.h5")
# Unzip data/testing_dataset.zip first, so this folder exists
TESTING_DATASET_PATH = os.path.join(BASE_DIR, "data", "testing_dataset")

IMG_HEIGHT, IMG_WIDTH = 64, 64  # same size as used in training
IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png")

model = tf.keras.models.load_model(MODEL_PATH)
print("Model loaded successfully.")

class_labels = {0: "Stress-Free", 1: "Stressful"}


def predict_image(image_path):
    """Return (label, confidence) for one image."""
    img = load_img(image_path, target_size=(IMG_HEIGHT, IMG_WIDTH))
    img_array = img_to_array(img) / 255.0
    img_array = np.expand_dims(img_array, axis=0)

    prediction = model.predict(img_array, verbose=0)
    class_idx = int(np.argmax(prediction))
    confidence = float(np.max(prediction))
    return class_labels[class_idx], confidence


def main():
    if not os.path.isdir(TESTING_DATASET_PATH):
        print(f"Folder not found: {TESTING_DATASET_PATH}")
        print("Unzip data/testing_dataset.zip into the data/ folder first.")
        return

    for image_name in sorted(os.listdir(TESTING_DATASET_PATH)):
        if not image_name.lower().endswith(IMAGE_EXTENSIONS):
            continue
        image_path = os.path.join(TESTING_DATASET_PATH, image_name)
        try:
            label, confidence = predict_image(image_path)
            print(f"Image: {image_name}, Prediction: {label}, Confidence: {confidence:.2f}")
        except Exception as e:
            print(f"Error processing {image_name}: {e}")


if __name__ == "__main__":
    main()
