from pathlib import Path
from typing import cast

import numpy as np
import pytest
import torch
from image_tools import ImageSize
from inference_engine import Device, RuntimeSettings
from model_downloader import WeightsSettings
from PIL import Image
from transformers import BatchFeature, Florence2ForConditionalGeneration, Florence2Processor

from open_vocabulary_detector import (
    DetectionResult,
    DetectionThresholds,
    DetectorBackend,
    DetectorSettings,
    OpenVocabularyDetector,
    Prompt,
    load_detector,
)
from open_vocabulary_detector.backends.florence2 import Florence2Detector, LocationParser, TokenGenerator

MAX_NEW_TOKENS: int = 24
RANDOM: np.random.Generator = np.random.default_rng(6)
IMAGES: list[Image.Image] = [
    Image.fromarray(RANDOM.integers(0, 256, (60, 80, 3), dtype=np.uint8)),
    Image.fromarray(RANDOM.integers(0, 256, (90, 50, 3), dtype=np.uint8)),
]


def transformers_boxes(weights_path: Path, query_text: str) -> list[np.ndarray]:
    model: Florence2ForConditionalGeneration = Florence2ForConditionalGeneration.from_pretrained(weights_path)
    processor: Florence2Processor = Florence2Processor.from_pretrained(weights_path)
    texts: list[str] = [Florence2Detector.TASK_TOKEN + query_text] * len(IMAGES)
    inputs: BatchFeature = BatchFeature(dict(processor(text=texts, images=IMAGES)), tensor_type="pt")
    generated_ids: torch.Tensor = cast(TokenGenerator, model).generate(
        input_ids=inputs["input_ids"],
        attention_mask=inputs["attention_mask"],
        pixel_values=inputs["pixel_values"],
        max_new_tokens=MAX_NEW_TOKENS,
        num_beams=Florence2Detector.BEAM_COUNT,
        do_sample=False,
    )
    return [LocationParser.parse(text) for text in processor.tokenizer.batch_decode(generated_ids)]


def test_every_query_is_generated_as_by_the_transformers_processor(
    monkeypatch: pytest.MonkeyPatch, florence2_checkpoint: Path
) -> None:
    monkeypatch.setattr(Florence2Detector, "MAX_NEW_TOKENS", MAX_NEW_TOKENS)
    prompt: Prompt = Prompt.from_texts({"pet": ("cat", "a dog"), "cone": ("traffic cone",)})
    results: list[DetectionResult] = load_detector(
        DetectorSettings(
            backend=DetectorBackend.FLORENCE2,
            weights=WeightsSettings(name=str(florence2_checkpoint)),
            thresholds=DetectionThresholds(confidence_threshold=0.5, nms_iou_threshold=None),
            execution=RuntimeSettings(batch_size=2, device=Device.CPU),
        )
    ).detect_images(IMAGES, prompt)
    boxes: list[list[np.ndarray]] = [transformers_boxes(florence2_checkpoint, text) for text in prompt.query_texts]
    assert sum(len(result) for result in results) > 0
    for image_index, (image, result) in enumerate(zip(IMAGES, results, strict=True)):
        image_boxes: list[np.ndarray] = [query_boxes[image_index] for query_boxes in boxes]
        query_ids: np.ndarray = np.repeat(np.arange(len(image_boxes)), [len(array) for array in image_boxes])
        expected: DetectionResult = DetectionResult.from_xyxy(
            np.concatenate(image_boxes) * np.array([image.width, image.height] * 2),
            np.ones(len(query_ids)),
            query_ids,
            prompt,
            ImageSize.from_image(image),
        )
        np.testing.assert_allclose(result.xyxy, expected.xyxy)
        assert result.query_ids.tolist() == expected.query_ids.tolist()
        assert set(result.confidences.tolist()) <= {Florence2Detector.DETECTION_CONFIDENCE}


def test_images_are_encoded_once_for_every_query(monkeypatch: pytest.MonkeyPatch, florence2_checkpoint: Path) -> None:
    monkeypatch.setattr(Florence2Detector, "MAX_NEW_TOKENS", 2)
    detector: OpenVocabularyDetector = load_detector(
        DetectorSettings(
            backend=DetectorBackend.FLORENCE2,
            weights=WeightsSettings(name=str(florence2_checkpoint)),
            thresholds=DetectionThresholds(confidence_threshold=0.5, nms_iou_threshold=None),
            execution=RuntimeSettings(batch_size=2, device=Device.CPU),
        )
    )
    assert isinstance(detector, Florence2Detector)
    encoded_batch_sizes: list[int] = []

    def record(module: torch.nn.Module, inputs: tuple[torch.Tensor, ...]) -> None:
        encoded_batch_sizes.append(inputs[0].shape[0])

    detector.model.model.vision_tower.register_forward_pre_hook(record)
    detector.detect_images(IMAGES, Prompt.from_class_names(("cat", "dog", "cone")))
    assert encoded_batch_sizes == [2]


@pytest.mark.parametrize(
    ("query_text", "message"), [("cat " * 600, "must fit in 1024 tokens"), ("a <image>", "must not contain '<image>'")]
)
def test_unreadable_query_is_refused_before_images_are_encoded(
    monkeypatch: pytest.MonkeyPatch, florence2_checkpoint: Path, query_text: str, message: str
) -> None:
    detector: OpenVocabularyDetector = load_detector(
        DetectorSettings(
            backend=DetectorBackend.FLORENCE2,
            weights=WeightsSettings(name=str(florence2_checkpoint)),
            thresholds=DetectionThresholds(confidence_threshold=0.5, nms_iou_threshold=None),
            execution=RuntimeSettings(batch_size=2, device=Device.CPU),
        )
    )

    def refuse(_: Florence2Detector, pixel_values: torch.Tensor) -> torch.Tensor:
        raise AssertionError(f"encoded {len(pixel_values)} images")

    monkeypatch.setattr(Florence2Detector, "_encode_images", refuse)
    with pytest.raises(ValueError, match=message):
        detector.detect(IMAGES[0], Prompt.from_class_names(("dog", query_text)))
