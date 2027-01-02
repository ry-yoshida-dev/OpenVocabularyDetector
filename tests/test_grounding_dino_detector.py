from pathlib import Path

import numpy as np
import pytest
import torch
from image_tools import ImageSize
from inference_engine import Device, RuntimeSettings
from model_downloader import WeightsSettings
from PIL import Image
from torch.utils.hooks import RemovableHandle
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
from open_vocabulary_detector.backends.grounding_dino import GroundingDinoDetector

RANDOM: np.random.Generator = np.random.default_rng(7)
IMAGES: list[Image.Image] = [
    Image.fromarray(RANDOM.integers(0, 256, (60, 80, 3), dtype=np.uint8)),
    Image.fromarray(RANDOM.integers(0, 256, (90, 50, 3), dtype=np.uint8)),
    # Narrow, but with enough feature positions for the queries of the model.
    Image.fromarray(RANDOM.integers(0, 256, (24, 96, 3), dtype=np.uint8)),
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


def test_padding_of_a_narrow_image_is_masked(detector: OpenVocabularyDetector) -> None:
    assert isinstance(detector, GroundingDinoDetector)
    inputs: list[dict[str, torch.Tensor]] = []

    def record(_: torch.nn.Module, arguments: tuple[()], keywords: dict[str, torch.Tensor]) -> None:
        inputs.append(keywords)

    handle: RemovableHandle = detector.model.register_forward_pre_hook(record, with_kwargs=True)
    detector.detect(Image.new("RGB", (300, 6), (255, 255, 255)), PROMPT)
    handle.remove()
    (keywords,) = inputs
    # The processor normalizes white to values above 0, and padding is 0.
    is_image: torch.Tensor = (keywords["pixel_values"] != 0).any(dim=1)
    assert not bool(is_image.all())
    assert torch.equal(keywords["pixel_mask"].bool(), is_image)


@pytest.mark.parametrize("size", [(3000, 1), (2, 5000)])
def test_image_the_processor_would_shrink_to_nothing_is_detected(
    detector: OpenVocabularyDetector, size: tuple[int, int]
) -> None:
    result: DetectionResult = detector.detect(Image.new("RGB", size, (90, 20, 30)), PROMPT)
    assert len(result) > 0
    assert result.image_size == ImageSize(width=size[0], height=size[1])
    assert result.xyxy.max(axis=0)[2] > size[0] / 2


def test_query_the_tokenizer_drops_is_named(detector: OpenVocabularyDetector) -> None:
    with pytest.raises(ValueError, match=r"at least one token. got \['\\u200b'\]"):
        detector.detect(IMAGES[0], Prompt.from_class_names(("cat", "\u200b")))


def test_prompt_longer_than_the_model_reads_is_refused(detector: OpenVocabularyDetector) -> None:
    with pytest.raises(ValueError, match="exceeding the limit of 256. split the queries"):
        detector.detect(IMAGES[0], Prompt.from_class_names((" ".join(["cat"] * 300),)))
