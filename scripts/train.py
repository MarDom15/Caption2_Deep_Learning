"""Train the pneumonia classifier and save it as models/pneumonia.tflite.

    pip install -r requirements-train.txt
    python scripts/train.py

ResNet50 (ImageNet, frozen) turns each X-ray into 2048 features, a logistic regression
classifies them. Preparing the images with preprocess_input is essential: with a plain
division by 255 most of these features stay constant.
"""
import json
import re
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, confusion_matrix, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
CLASSES = ["NORMAL", "PNEUMONIA"]
SIZE = 224
SEED = 42


def patient(name):
    """Images of one patient share the start of the file name."""
    match = re.match(r"person\d+|(?:NORMAL2-)?IM-\d+", name)
    return match.group() if match else name


def list_images(*splits):
    files = [(f, label) for split in splits for label, c in enumerate(CLASSES)
             for f in sorted((ROOT / "Data_224" / split / c).iterdir())]
    unique = {f.read_bytes(): (f, label) for f, label in files}  # drop identical images
    return list(unique.values())


def build_base():
    from tensorflow.keras.applications.resnet50 import ResNet50

    return ResNet50(weights="imagenet", include_top=False, input_shape=(SIZE, SIZE, 3), pooling="avg")


def build_feature_model(base):
    """The preparation is part of the model, so training and app cannot differ."""
    from tensorflow import keras

    inputs = keras.Input((SIZE, SIZE, 3))  # RGB, 0 to 255
    bgr = keras.layers.Lambda(lambda x: x[..., ::-1], output_shape=(SIZE, SIZE, 3))(inputs)
    centred = keras.layers.Rescaling(1.0, offset=[-103.939, -116.779, -123.68])(bgr)
    return keras.Model(inputs, base(centred, training=False))


def features(model, files, batch=32):
    from tensorflow.keras.utils import img_to_array, load_img

    result = []
    for i in range(0, len(files), batch):
        images = np.stack([img_to_array(load_img(f, target_size=(SIZE, SIZE))) for f, _ in files[i:i + batch]])
        result.append(model(images, training=False).numpy())
    return np.concatenate(result)


def train_classifier(X, y, groups):
    """Choose C by cross-validation. A patient is never in both parts."""
    folds = StratifiedGroupKFold(5, shuffle=True, random_state=SEED)
    best_score, best_model = -1, None
    for C in (1e-4, 1e-3, 1e-2, 1e-1):
        model = make_pipeline(StandardScaler(), LogisticRegression(C=C, class_weight="balanced", max_iter=3000))
        score = balanced_accuracy_score(y, cross_val_predict(model, X, y, groups=groups, cv=folds))
        print(f"C={C}: balanced accuracy {score:.4f}")
        if score > best_score:
            best_score, best_model = score, model
    return best_model.fit(X, y), best_score


def save_tflite(feature_model, classifier, path):
    """Put scaler and logistic regression on top of ResNet50 and save everything in one file."""
    import tensorflow as tf
    from tensorflow import keras

    scaler, logistic = classifier[0], classifier[1]
    weights = logistic.coef_[0] / scaler.scale_
    bias = logistic.intercept_[0] - np.sum(weights * scaler.mean_)
    dense = keras.layers.Dense(1, activation="sigmoid")
    model = keras.Model(feature_model.input, dense(feature_model.output))
    dense.set_weights([weights[:, None], np.array([bias])])
    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    converter.optimizations = [tf.lite.Optimize.DEFAULT]  # 8-bit weights, about 24 MB
    path.write_bytes(converter.convert())


def main():
    from evaluate import evaluate

    feature_model = build_feature_model(build_base())
    train = list_images("train", "val")
    X, y = features(feature_model, train), np.array([label for _, label in train])
    print(f"{len(y)} training images, normal/pneumonia: {np.bincount(y)}")
    classifier, score = train_classifier(X, y, [patient(f.name) for f, _ in train])
    save_tflite(feature_model, classifier, ROOT / "models/pneumonia.tflite")
    metrics = {"cross_validation_balanced_accuracy": score, **evaluate()}
    (ROOT / "models/metrics.json").write_text(json.dumps(metrics, indent=2))
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
