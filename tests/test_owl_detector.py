from collections.abc import Sequence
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
    DetectorSettings,
    OpenVocabularyDetector,
    Prompt,
    TextQuery,
    VisualQuery,
    VisualReference,
    load_detector,
)
from open_vocabulary_detector.backends.owl_vit import OwlDetector
from open_vocabulary_detector.backends.owl_vit.box_query_selector import OwlBoxQuerySelector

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


def transformers_outputs(
    weights_path: Path, version: str, images: list[Image.Image]
) -> tuple[torch.Tensor, torch.Tensor, list[np.ndarray]]:
    """Logits, predicted boxes, and the boxes of every image in pixels as the processor computes them."""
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
    detections = processor.post_process_grounded_object_detection(
        outputs, threshold=0.0, target_sizes=[(image.height, image.width) for image in images]
    )
    return outputs.logits, outputs.pred_boxes, [detection["boxes"].double().numpy() for detection in detections]


def transformers_detections(
    weights_path: Path, version: str, images: list[Image.Image]
) -> list[tuple[np.ndarray, np.ndarray]]:
    batch_logits, batch_boxes, _ = transformers_outputs(weights_path, version, images)
    detections: list[tuple[np.ndarray, np.ndarray]] = []
    for logits, boxes, image in zip(batch_logits, batch_boxes, images, strict=True):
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
    results: list[DetectionResult] = load_detector(owl_settings(weights_path)).detect_images(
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
    detector: OpenVocabularyDetector = load_detector(owl_settings(checkpoint_directory / version))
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


@pytest.mark.parametrize("version", VERSIONS)
def test_boxes_of_images_that_are_not_square_match_the_transformers_processor(
    checkpoint_directory: Path, version: str
) -> None:
    weights_path: Path = checkpoint_directory / version
    images: list[Image.Image] = [
        Image.fromarray(RANDOM.integers(0, 256, (24, 60, 3), dtype=np.uint8)),
        Image.fromarray(RANDOM.integers(0, 256, (70, 30, 3), dtype=np.uint8)),
    ]
    results: list[DetectionResult] = load_detector(owl_settings(weights_path)).detect_images(
        images, Prompt.from_class_names(CLASS_NAMES)
    )
    for result, image, expected in zip(
        results, images, transformers_outputs(weights_path, version, images)[2], strict=True
    ):
        clipped: np.ndarray = np.clip(expected, 0, [image.width, image.height] * 2)
        visible: np.ndarray = clipped[(clipped[:, 2] > clipped[:, 0]) & (clipped[:, 3] > clipped[:, 1])]
        assert 0 < len(visible)
        np.testing.assert_allclose(np.sort(result.xyxy, axis=0), np.sort(visible, axis=0), atol=1e-3)


def test_query_longer_than_the_text_encoder_is_named_before_images_are_encoded(
    monkeypatch: pytest.MonkeyPatch, checkpoint_directory: Path
) -> None:
    detector: OpenVocabularyDetector = load_detector(owl_settings(checkpoint_directory / "owlv2"))

    def refuse(_: OwlDetector, images: Sequence[Image.Image]) -> dict[str, torch.Tensor]:
        raise AssertionError(f"encoded {len(images)} images")

    monkeypatch.setattr(OwlDetector, "_encode_images", refuse)
    # Queries of different lengths, which make no array before they are padded.
    with pytest.raises(ValueError, match=r"must fit in 12 tokens. got 22 tokens for 'cat( cat){19}'"):
        detector.detect(SQUARE_IMAGES[0], Prompt.from_class_names(("dog", " ".join(["cat"] * 20))))


def test_editing_a_reference_image_changes_no_query(checkpoint_directory: Path) -> None:
    detector: OpenVocabularyDetector = load_detector(owl_settings(checkpoint_directory / "owlvit"))
    image: Image.Image = SQUARE_IMAGES[1].copy()
    prompts: list[Prompt] = [
        Prompt({"thing": (VisualQuery((reference_of(source, [0.0, 0.0, 20.0, 20.0]),)),)})
        for source in (SQUARE_IMAGES[1], image)
    ]
    image.paste((0, 0, 0), (0, 0, *image.size))
    expected, result = (detector.detect(SQUARE_IMAGES[0], prompt) for prompt in prompts)
    np.testing.assert_allclose(result.confidences, expected.confidences)


def test_whole_reference_image_scores_as_the_transformers_image_guided_detection(checkpoint_directory: Path) -> None:
    # Of OWL-ViT only: OWLv2 takes no reference box there, and queries by the patch of highest objectness instead.
    weights_path: Path = checkpoint_directory / "owlvit"
    target, reference = SQUARE_IMAGES
    result: DetectionResult = load_detector(owl_settings(weights_path)).detect(
        target,
        Prompt({"thing": (VisualQuery((reference_of(reference, [0.0, 0.0, *map(float, reference.size)]),)),)}),
    )
    model: OwlViTForObjectDetection = OwlViTForObjectDetection.from_pretrained(weights_path)
    processor: OwlViTProcessor = OwlViTProcessor.from_pretrained(weights_path)
    pixels, query_pixels = (
        processor.image_processor(images=[image], return_tensors="pt")["pixel_values"] for image in SQUARE_IMAGES
    )
    with torch.no_grad():  # from_pretrained leaves the model in evaluation mode
        outputs = model.image_guided_detection(pixel_values=pixels, query_pixel_values=query_pixels)
    assert outputs.logits is not None
    expected: np.ndarray = outputs.logits[0].amax(dim=-1).sigmoid().double().numpy()
    np.testing.assert_allclose(result.confidences, np.sort(expected)[::-1], atol=1e-5)


def test_reference_of_16_bits_scores_as_its_8_bit_copy(checkpoint_directory: Path) -> None:
    detector: OpenVocabularyDetector = load_detector(owl_settings(checkpoint_directory / "owlvit"))
    pixels: np.ndarray = np.asarray(SQUARE_IMAGES[1].convert("L")).copy()
    pixels[0, :2] = 0, 255  # the range of 16-bit pixels is stretched to that of 8 bits
    result, expected = (
        detector.detect(
            SQUARE_IMAGES[0], Prompt({"thing": (VisualQuery((reference_of(source, [0.0, 0.0, 20.0, 20.0]),)),)})
        )
        for source in (Image.fromarray(pixels.astype(np.uint16) * 257), Image.fromarray(pixels))
    )
    np.testing.assert_allclose(result.confidences, expected.confidences)


# OWLv2 pads the image of 60 x 24 pixels to 60 x 60.
@pytest.mark.parametrize(("version", "expected"), [("owlvit", [0.0, 0.0, 0.5, 1.0]), ("owlv2", [0.0, 0.0, 0.5, 0.4])])
def test_reference_box_is_relative_to_what_the_model_sees(
    monkeypatch: pytest.MonkeyPatch, checkpoint_directory: Path, version: str, expected: list[float]
) -> None:
    targets: list[torch.Tensor] = []

    def select(
        target_xyxy: torch.Tensor, predicted_cxcywh: torch.Tensor, class_embeddings: torch.Tensor
    ) -> torch.Tensor:
        assert len(predicted_cxcywh) == len(class_embeddings)
        targets.append(target_xyxy)
        return class_embeddings[:1]

    monkeypatch.setattr(OwlBoxQuerySelector, "select", select)
    reference: VisualReference = reference_of(Image.new("RGB", (60, 24)), [0.0, 0.0, 30.0, 24.0])
    load_detector(owl_settings(checkpoint_directory / version)).detect(
        SQUARE_IMAGES[0], Prompt({"thing": (VisualQuery((reference,)),)})
    )
    np.testing.assert_allclose(torch.cat(targets).numpy(), [expected], atol=1e-6)
