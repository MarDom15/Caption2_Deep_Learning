import sys
from pathlib import Path

import pytest
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path += [str(ROOT / "app"), str(ROOT / "scripts")]

from classifier import PneumoniaClassifier
from train import patient

EXAMPLES = sorted((ROOT / "app/examples").glob("*.jpeg"))


@pytest.fixture(scope="module")
def classifier():
    return PneumoniaClassifier()


def test_examples(classifier):
    assert len(EXAMPLES) == 4
    for path in EXAMPLES:
        assert (classifier.predict(Image.open(path)) >= 0.5) == path.stem.startswith("pneumonia")


def test_model_uses_both_classes(classifier):
    """The first model answered 'pneumonia' for every image."""
    folder = ROOT / "Data_224/test/NORMAL"
    answers = {classifier.predict(Image.open(f)) >= 0.5 for f in sorted(folder.iterdir())[:40]}
    assert answers == {True, False}


def test_patient_id():
    assert patient("person100_bacteria_475.jpeg") == patient("person100_bacteria_477.jpeg") == "person100"
    assert patient("NORMAL2-IM-1427-0001.jpeg") != patient("IM-1427-0001.jpeg")
