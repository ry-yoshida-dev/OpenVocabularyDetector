from pathlib import Path

import numpy as np
import pytest
import torch
from image_tools import ImageSize
from inference_engine import Device, RuntimeSettings
from model_downloader import WeightsSettings
from PIL import Image
from transformers import BatchFeature, OmDetTurboForObjectDetection, OmDetTurboProcessor

from open_vocabulary_detector import (
    DetectionResult,
    DetectionThresholds,
    DetectorBackend,
    DetectorLoader,
    DetectorSettings,
    OpenVocabularyDetector,
    Prompt,
)

RANDOM: np.random.Generator = np.random.default_rng(5)
IMAGES: list[Image.Image] = [
    Image.fromarray(RANDOM.integers(0, 256, (60, 80, 3), dtype=np.uint8)),
    Image.fromarray(RANDOM.integers(0, 256, (90, 50, 3), dtype=np.uint8)),
]


@pytest.fixture(scope="module")
def detector(omdet_checkpoint: Path) -> OpenVocabularyDetector:
    return DetectorLoader.load(
        DetectorSettings(
            backend=DetectorBackend.OMDET_TURBO,
            weights=WeightsSettings(name=str(omdet_checkpoint)),
            thresholds=DetectionThresholds(confidence_threshold=0.0, nms_iou_threshold=None),
            execution=RuntimeSettings(batch_size=2, device=Device.CPU),
        )
    )


def transformers_detections(weights_path: Path, prompt: Prompt) -> list[DetectionResult]:
    model: OmDetTurboForObjectDetection = OmDetTurboForObjectDetection.from_pretrained(weights_path)
    processor: OmDetTurboProcessor = OmDetTurboProcessor.from_pretrained(weights_path)
    query_texts: list[str] = list(prompt.query_texts)
    inputs: BatchFeature = BatchFeature(
        dict(processor(images=IMAGES, text=[query_texts] * len(IMAGES))), tensor_type="pt"
    )
    with torch.no_grad():  # from_pretrained leaves the model in evaluation mode
        outputs = model(**inputs)
    confidences, query_ids = outputs.decoder_class_logits[..., : len(query_texts)].sigmoid().max(dim=-1)
    return [
        DetectionResult.from_normalized_cxcywh(
            outputs.decoder_coord_logits[index].double().numpy(),
            confidences[index].double().numpy(),
            query_ids[index].numpy(),
            prompt,
            ImageSize.from_image(image),
        ).sort_by_confidence()
        for index, image in enumerate(IMAGES)
    ]


def test_detections_match_the_transformers_model_while_prompts_change(
    omdet_checkpoint: Path, detector: OpenVocabularyDetector
) -> None:
    several: Prompt = Prompt.from_texts({"pet": ("cat", "dog"), "letter": ("a",)})
    for prompt in (several, Prompt.from_class_names(("dog",)), several):
        results: list[DetectionResult] = detector.detect_images(IMAGES, prompt)
        for result, expected in zip(results, transformers_detections(omdet_checkpoint, prompt), strict=True):
            assert len(result) > 0
            np.testing.assert_allclose(result.confidences, expected.confidences, atol=1e-5)
            np.testing.assert_allclose(result.xyxy, expected.xyxy, atol=1e-3)
            assert result.query_ids.tolist() == expected.query_ids.tolist()


def test_query_longer_than_the_text_encoder_is_rejected(detector: OpenVocabularyDetector) -> None:
    with pytest.raises(ValueError, match="must fit in 77 tokens"):
        detector.detect(IMAGES[0], Prompt.from_class_names(("cat " * 80,)))
