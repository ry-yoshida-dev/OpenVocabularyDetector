import copy
from concurrent.futures import ThreadPoolExecutor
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
    DetectorSettings,
    OpenVocabularyDetector,
    Prompt,
    load_detector,
)
from open_vocabulary_detector.backends.omdet_turbo import OmDetTurboDetector

RANDOM: np.random.Generator = np.random.default_rng(5)
IMAGES: list[Image.Image] = [
    Image.fromarray(RANDOM.integers(0, 256, (60, 80, 3), dtype=np.uint8)),
    Image.fromarray(RANDOM.integers(0, 256, (90, 50, 3), dtype=np.uint8)),
]


@pytest.fixture(scope="module")
def detector(omdet_checkpoint: Path) -> OpenVocabularyDetector:
    return load_detector(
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


def test_every_text_is_embedded_once_whatever_the_images_and_the_cache_size(omdet_checkpoint: Path) -> None:
    detector: OpenVocabularyDetector = load_detector(
        DetectorSettings(
            backend=DetectorBackend.OMDET_TURBO,
            weights=WeightsSettings(name=str(omdet_checkpoint)),
            thresholds=DetectionThresholds(confidence_threshold=0.0, nms_iou_threshold=None),
            execution=RuntimeSettings(batch_size=2, device=Device.CPU),
        )
    )
    assert isinstance(detector, OmDetTurboDetector)
    detector.model.language_cache_class.capacity = 2
    text_counts: list[int] = []

    def count_texts(_: torch.nn.Module, arguments: tuple[torch.Tensor, ...]) -> None:
        text_counts.append(len(arguments[0]))

    detector.model.language_backbone.register_forward_pre_hook(count_texts)
    detector.detect_images(IMAGES * 2, Prompt.from_class_names(("cat", "dog", "a")))
    assert text_counts == [3, 1]


def test_query_longer_than_the_text_encoder_is_rejected(detector: OpenVocabularyDetector) -> None:
    with pytest.raises(ValueError, match="must fit in 77 tokens"):
        detector.detect(IMAGES[0], Prompt.from_class_names(("cat " * 80,)))
    with pytest.raises(ValueError, match="got 81 tokens for 'cat cat"):
        detector.detect(IMAGES[0], Prompt.from_class_names(("dog", " ".join(["cat"] * 79))))


def test_threads_with_different_prompts_share_a_detector(detector: OpenVocabularyDetector) -> None:
    prompts: list[Prompt] = [Prompt.from_class_names(names) for names in (("cat", "dog"), ("dog", "a"), ("a",))]
    expected: list[DetectionResult] = [detector.detect(IMAGES[0], prompt) for prompt in prompts]

    def detect(prompt: Prompt) -> DetectionResult:
        return detector.detect(IMAGES[0], prompt)

    with ThreadPoolExecutor(max_workers=6) as executor:
        results: list[DetectionResult] = list(executor.map(detect, prompts * 20))
    for index, result in enumerate(results):
        np.testing.assert_allclose(result.confidences, expected[index % len(prompts)].confidences, atol=1e-5)
        assert result.query_ids.tolist() == expected[index % len(prompts)].query_ids.tolist()


def test_a_copied_detector_gives_the_same_detections(detector: OpenVocabularyDetector) -> None:
    prompt: Prompt = Prompt.from_class_names(("cat", "dog"))
    expected: DetectionResult = detector.detect(IMAGES[0], prompt)
    result: DetectionResult = copy.deepcopy(detector).detect(IMAGES[0], prompt)
    np.testing.assert_allclose(result.confidences, expected.confidences, atol=1e-5)
    np.testing.assert_allclose(result.xyxy, expected.xyxy, atol=1e-3)
