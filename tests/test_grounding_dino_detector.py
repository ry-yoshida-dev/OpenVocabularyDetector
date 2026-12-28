from pathlib import Path

import numpy as np
import pytest
import torch
from image_tools import ImageSize
from inference_engine import Device, RuntimeSettings
from model_downloader import WeightsSettings
from PIL import Image
from transformers import BatchFeature, GroundingDinoForObjectDetection, GroundingDinoProcessor

from open_vocabulary_detector import (
    DetectionResult,
    DetectionThresholds,
    DetectorBackend,
    DetectorSettings,
    OpenVocabularyDetector,
    Prompt,
    load_detector,
)

RANDOM: np.random.Generator = np.random.default_rng(7)
IMAGES: list[Image.Image] = [
    Image.fromarray(RANDOM.integers(0, 256, (60, 80, 3), dtype=np.uint8)),
    Image.fromarray(RANDOM.integers(0, 256, (90, 50, 3), dtype=np.uint8)),
]
PROMPT: Prompt = Prompt.from_texts({"cone": ("traffic cone",), "pet": ("cat", "dog")})


@pytest.fixture(scope="module")
def detector(grounding_dino_checkpoints: Path) -> OpenVocabularyDetector:
    return load_detector(
        DetectorSettings(
            backend=DetectorBackend.GROUNDING_DINO,
            weights=WeightsSettings(name=str(grounding_dino_checkpoints / "grounding-dino")),
            thresholds=DetectionThresholds(confidence_threshold=0.0, nms_iou_threshold=None),
            execution=RuntimeSettings(batch_size=2, device=Device.CPU),
        )
    )


def transformers_detections(weights_path: Path) -> list[DetectionResult]:
    """Detections of every image run on its own, without the padding a mini-batch of mixed sizes would get."""
    model: GroundingDinoForObjectDetection = GroundingDinoForObjectDetection.from_pretrained(weights_path)
    processor: GroundingDinoProcessor = GroundingDinoProcessor.from_pretrained(weights_path)
    results: list[DetectionResult] = []
    for image in IMAGES:
        inputs: BatchFeature = BatchFeature(
            dict(processor(images=[image], text=["traffic cone . cat . dog ."])), tensor_type="pt"
        )
        with torch.no_grad():  # from_pretrained leaves the model in evaluation mode
            outputs = model(**inputs)
        # Tokens: [CLS] traffic cone . cat . dog . [SEP]
        token_probabilities: torch.Tensor = outputs.logits[0].sigmoid()
        query_probabilities: torch.Tensor = torch.stack(
            [token_probabilities[..., tokens].amax(dim=-1) for tokens in ([1, 2], [4], [6])], dim=-1
        )
        confidences, query_ids = query_probabilities.max(dim=-1)
        result: DetectionResult = DetectionResult.from_normalized_cxcywh(
            outputs.pred_boxes[0].double().numpy(),
            confidences.double().numpy(),
            query_ids.numpy(),
            PROMPT,
            ImageSize.from_image(image),
        )
        results.append(result.sort_by_confidence())
    return results


def test_detections_of_mixed_sizes_match_the_transformers_model(
    grounding_dino_checkpoints: Path, detector: OpenVocabularyDetector
) -> None:
    expected: list[DetectionResult] = transformers_detections(grounding_dino_checkpoints / "grounding-dino")
    for result, reference in zip(detector.detect_images(IMAGES, PROMPT), expected, strict=True):
        assert len(result) > 0
        np.testing.assert_allclose(result.confidences, reference.confidences, atol=1e-5)
        np.testing.assert_allclose(result.xyxy, reference.xyxy, atol=1e-3)
        assert result.query_ids.tolist() == reference.query_ids.tolist()


@pytest.mark.parametrize("size", [(300, 6), (6, 300)])
def test_image_with_fewer_feature_positions_than_queries_is_detected(
    detector: OpenVocabularyDetector, size: tuple[int, int]
) -> None:
    result: DetectionResult = detector.detect(Image.new("RGB", size, (90, 20, 30)), PROMPT)
    assert len(result) > 0
    assert result.image_size == ImageSize(width=size[0], height=size[1])
