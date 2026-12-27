from pathlib import Path

import numpy as np
import pytest
import torch
from geometry import Box2DFormat, Boxes2D
from inference_engine import Device, RuntimeSettings
from model_downloader import WeightsSettings
from PIL import Image
from transformers import (
    BatchEncoding,
    BatchFeature,
    Owlv2ForObjectDetection,
    Owlv2Processor,
    OwlViTForObjectDetection,
    OwlViTProcessor,
)

from open_vocabulary_detector import (
    DetectionResult,
    DetectionThresholds,
    DetectorBackend,
    DetectorLoader,
    DetectorSettings,
    OpenVocabularyDetector,
    Prompt,
    TextQuery,
    VisualQuery,
    VisualReference,
)

RANDOM: np.random.Generator = np.random.default_rng(3)
# Square images: OWLv2 pads others to a square, and boxes predicted in the padding fall outside the image.
SQUARE_IMAGES: list[Image.Image] = [
    Image.fromarray(RANDOM.integers(0, 256, (24, 24, 3), dtype=np.uint8)),
    Image.fromarray(RANDOM.integers(0, 256, (40, 40, 3), dtype=np.uint8)),
]
CLASS_NAMES: tuple[str, ...] = ("cat", "dog")
VERSIONS: list[str] = ["owlvit", "owlv2"]
TEXT_TOKEN_LIMIT: int = 12


def owl_settings(weights_path: Path) -> DetectorSettings:
    return DetectorSettings(
        backend=DetectorBackend.OWL_VIT,
        weights=WeightsSettings(name=str(weights_path)),
        thresholds=DetectionThresholds(confidence_threshold=0.0, nms_iou_threshold=None),
        execution=RuntimeSettings(batch_size=2, device=Device.CPU),
    )


def transformers_detections(
    weights_path: Path, version: str, images: list[Image.Image]
) -> list[tuple[np.ndarray, np.ndarray]]:
    model: OwlViTForObjectDetection | Owlv2ForObjectDetection
    processor: OwlViTProcessor | Owlv2Processor
    if version == "owlvit":
        model, processor = (
            OwlViTForObjectDetection.from_pretrained(weights_path),
            OwlViTProcessor.from_pretrained(weights_path),
        )
    else:
        model, processor = (
            Owlv2ForObjectDetection.from_pretrained(weights_path),
            Owlv2Processor.from_pretrained(weights_path),
        )
    texts: BatchEncoding = processor.tokenizer(
        list(CLASS_NAMES) * len(images), padding="max_length", max_length=TEXT_TOKEN_LIMIT, return_tensors="pt"
    )
    pixels: BatchFeature = processor.image_processor(images=images, return_tensors="pt")
    with torch.no_grad():  # from_pretrained leaves the model in evaluation mode
        outputs = model(**texts, **pixels)
    detections: list[tuple[np.ndarray, np.ndarray]] = []
    for logits, boxes, image in zip(outputs.logits, outputs.pred_boxes, images, strict=True):
        confidences: np.ndarray = logits.sigmoid().max(dim=-1).values.numpy()
        order: np.ndarray = np.argsort(-confidences, kind="stable")
        scale: np.ndarray = np.array([image.width, image.height] * 2, dtype=np.float64)
        cx, cy, width, height = (boxes.numpy()[order] * scale).T
        xyxy: np.ndarray = np.stack([cx - width / 2, cy - height / 2, cx + width / 2, cy + height / 2], axis=1)
        detections.append((confidences[order], np.clip(xyxy, 0, scale)))
    return detections


@pytest.mark.parametrize("version", VERSIONS)
def test_text_queries_score_as_the_transformers_detection_model(checkpoint_directory: Path, version: str) -> None:
    weights_path: Path = checkpoint_directory / version
    results: list[DetectionResult] = DetectorLoader.load(owl_settings(weights_path)).detect_images(
        SQUARE_IMAGES, Prompt.from_class_names(CLASS_NAMES)
    )
    for result, (confidences, xyxy) in zip(
        results, transformers_detections(weights_path, version, SQUARE_IMAGES), strict=True
    ):
        np.testing.assert_allclose(result.confidences, confidences, atol=1e-5)
        np.testing.assert_allclose(result.xyxy, xyxy, atol=1e-3)


def by_box(result: DetectionResult) -> tuple[np.ndarray, np.ndarray]:
    """Confidences and class ids of the detections, ordered by box, as every patch predicts the same box."""
    order: np.ndarray = np.lexsort(result.xyxy.T[::-1])
    return result.confidences[order], result.class_ids[order]


def reference_of(image: Image.Image, xyxy: list[float]) -> VisualReference:
    return VisualReference(image=image, boxes=Boxes2D.register(value=np.array([xyxy]), box2d_format=Box2DFormat.XYXY))


@pytest.mark.parametrize("version", VERSIONS)
def test_visual_queries_average_their_references_and_mix_with_text(checkpoint_directory: Path, version: str) -> None:
    detector: OpenVocabularyDetector = DetectorLoader.load(owl_settings(checkpoint_directory / version))
    reference: VisualReference = reference_of(SQUARE_IMAGES[1], [0.0, 0.0, 20.0, 20.0])
    single: DetectionResult = detector.detect(SQUARE_IMAGES[0], Prompt({"thing": (VisualQuery((reference,)),)}))
    repeated: DetectionResult = detector.detect(
        SQUARE_IMAGES[0],
        Prompt({"thing": (VisualQuery((reference, reference_of(SQUARE_IMAGES[1], [0.0, 0.0, 20.0, 20.0]))),)}),
    )
    assert len(single) == 16
    np.testing.assert_allclose(repeated.confidences, single.confidences, atol=1e-6)
    text: DetectionResult = detector.detect(SQUARE_IMAGES[0], Prompt.from_class_names(("cat",)))
    mixed: DetectionResult = detector.detect(
        SQUARE_IMAGES[0], Prompt({"cat": (TextQuery("cat"),), "thing": (VisualQuery((reference,)),)})
    )
    np.testing.assert_allclose(by_box(mixed)[0], np.maximum(by_box(text)[0], by_box(single)[0]), atol=1e-6)
    assert by_box(mixed)[1].tolist() == (by_box(single)[0] > by_box(text)[0]).astype(int).tolist()
