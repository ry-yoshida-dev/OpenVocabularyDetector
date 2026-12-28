from dataclasses import replace
from pathlib import Path

import pytest
import torch
from inference_engine import Device, RuntimeSettings
from model_downloader import WeightsSettings
from PIL import Image
from transformers import GroundingDinoForObjectDetection, PreTrainedModel

from open_vocabulary_detector import (
    DetectionThresholds,
    DetectorBackend,
    DetectorSettings,
    OpenVocabularyDetector,
    Prompt,
    load_detector,
)
from open_vocabulary_detector.backends.grounding_dino import GroundingDinoDetector, MMGroundingDinoWithSeparateBoxHeads


def grounding_settings(directory: Path) -> DetectorSettings:
    return DetectorSettings(
        backend=DetectorBackend.GROUNDING_DINO,
        weights=WeightsSettings(name=str(directory)),
        thresholds=DetectionThresholds(confidence_threshold=0.0, nms_iou_threshold=None),
        execution=RuntimeSettings(device=Device.CPU),
    )


@pytest.mark.parametrize(
    ("model_type", "model_class"),
    [
        ("grounding-dino", GroundingDinoForObjectDetection),
        ("mm-grounding-dino", MMGroundingDinoWithSeparateBoxHeads),
    ],
)
def test_model_class_follows_model_type(
    grounding_dino_checkpoints: Path, model_type: str, model_class: type[PreTrainedModel]
) -> None:
    detector: OpenVocabularyDetector = load_detector(grounding_settings(grounding_dino_checkpoints / model_type))
    assert isinstance(detector, GroundingDinoDetector)
    assert type(detector.model) is model_class
    assert len(detector.detect(Image.new("RGB", (80, 60)), Prompt.from_class_names(("cat", "traffic cone")))) > 0


def test_checkpoint_of_another_architecture_is_rejected(checkpoint_directory: Path) -> None:
    with pytest.raises(ValueError, match="is a owlv2 checkpoint.*this one loads: grounding-dino, mm-grounding-dino"):
        load_detector(grounding_settings(checkpoint_directory / "owlv2"))


def test_pickled_weights_need_permission(grounding_dino_checkpoints: Path, tmp_path: Path) -> None:
    source: Path = grounding_dino_checkpoints / "grounding-dino"
    for path in source.iterdir():
        if path.suffix == ".json":
            (tmp_path / path.name).write_bytes(path.read_bytes())
    model: GroundingDinoForObjectDetection = GroundingDinoForObjectDetection.from_pretrained(source)
    torch.save(model.state_dict(), tmp_path / "pytorch_model.bin")
    settings: DetectorSettings = grounding_settings(tmp_path)
    with pytest.raises(OSError):
        load_detector(settings)
    load_detector(replace(settings, weights=replace(settings.weights, is_pickle_allowed=True)))


def test_checkpoint_without_its_vocabulary_is_refused(grounding_dino_checkpoints: Path, tmp_path: Path) -> None:
    for path in (grounding_dino_checkpoints / "grounding-dino").iterdir():
        if path.name != "tokenizer.json":
            (tmp_path / path.name).write_bytes(path.read_bytes())
    with pytest.raises(FileNotFoundError, match="has no tokenizer vocabulary"):
        load_detector(grounding_settings(tmp_path))
