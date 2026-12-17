"""Pneumonia classifier. The image preparation is inside the model file."""
from pathlib import Path

import numpy as np
from ai_edge_litert.interpreter import Interpreter
from PIL import Image

MODEL = Path(__file__).resolve().parents[1] / "models/pneumonia.tflite"


class PneumoniaClassifier:
    def __init__(self, path=MODEL):
        self.model = Interpreter(str(path))
        self.model.allocate_tensors()
        self.input = self.model.get_input_details()[0]["index"]
        self.output = self.model.get_output_details()[0]["index"]

    def predict(self, image):
        """Return the pneumonia score from 0 to 1."""
        pixels = np.asarray(image.convert("RGB").resize((224, 224), Image.Resampling.NEAREST), dtype=np.float32)
        self.model.set_tensor(self.input, pixels[None])
        self.model.invoke()
        return float(self.model.get_tensor(self.output)[0, 0])
