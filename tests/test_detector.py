from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from typing import ClassVar, overload

import numpy as np
import pytest
import torch
from geometry import Box2DFormat, Boxes2D
from image_tools import ImageSize
from inference_engine import Device, RuntimeSettings
from license_kit import License
from model_downloader import WeightsSettings
from PIL import Image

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
)

QUERY_BOXES: list[list[float]] = [
    [0.5, 0.5, 0.2, 0.2],
    [0.51, 0.51, 0.2, 0.2],
    [0.2, 0.2, 0.1, 0.1],
    [0.8, 0.8, 0.1, 0.1],
]
QUERY_CONFIDENCES: list[float] = [0.7, 0.9, 0.1, 0.6]
QUERY_IDS: list[int] = [0, 0, 0, 1]


@dataclass(eq=False, kw_only=True)
class StubDetector(OpenVocabularyDetector):
    BACKEND: ClassVar[DetectorBackend] = DetectorBackend.GROUNDING_DINO

    mini_batch_sizes: list[int] = field(default_factory=list[int])
    images: list[Image.Image] = field(default_factory=list[Image.Image])
    query_ids: list[int] = field(default_factory=QUERY_IDS.copy)

    def _detect_mini_batch(self, images: Sequence[Image.Image], prompt: Prompt) -> list[DetectionResult]:
        self.mini_batch_sizes.append(len(images))
        self.images.extend(images)
        query_probabilities: torch.Tensor = torch.zeros(len(QUERY_BOXES), len(prompt.queries))
        query_probabilities[torch.arange(len(QUERY_BOXES)), self.query_ids] = torch.tensor(QUERY_CONFIDENCES)
        return self._postprocess(
            query_probabilities=query_probabilities.expand(len(images), -1, -1),
            normalized_cxcywh=torch.tensor(QUERY_BOXES).expand(len(images), -1, -1),
            prompt=prompt,
            image_sizes=[ImageSize.from_image(image) for image in images],
        )


def build_settings(
    backend: DetectorBackend = DetectorBackend.GROUNDING_DINO, nms_iou_threshold: float | None = None
) -> DetectorSettings:
    return DetectorSettings(
        backend=backend,
        weights=WeightsSettings(name="stub"),
        thresholds=DetectionThresholds(confidence_threshold=0.5, nms_iou_threshold=nms_iou_threshold),
        execution=RuntimeSettings(batch_size=2, device=Device.CPU),
    )


def test_detect_images_thresholds_sorts_and_batches() -> None:
    detector: StubDetector = StubDetector(license=License.MIT, settings=build_settings())
    images: list[Image.Image] = [Image.new("L", (100, 50))] * 5
    results: list[DetectionResult] = detector.detect_images(images, Prompt.from_class_names(("cat", "dog")))
    assert detector.mini_batch_sizes == [2, 2, 1]
    assert len(results) == 5
    assert results[0].confidences.tolist() == pytest.approx([0.9, 0.7, 0.6])
    assert results[0].class_ids.tolist() == [0, 0, 1]
    assert results[0].image_size == ImageSize(width=100, height=50)


def test_confidence_equal_to_the_threshold_is_kept() -> None:
    thresholds: DetectionThresholds = DetectionThresholds(
        confidence_threshold=float(torch.tensor(0.6)), nms_iou_threshold=None
    )
    detector: StubDetector = StubDetector(
        license=License.MIT, settings=replace(build_settings(), thresholds=thresholds)
    )
    result: DetectionResult = detector.detect(Image.new("RGB", (100, 50)), Prompt.from_class_names(("cat", "dog")))
    assert result.confidences.tolist() == pytest.approx([0.9, 0.7, 0.6])


class PaddingStubDetector(StubDetector):
    IS_BATCH_PADDED: ClassVar[bool] = True


def test_padded_mini_batches_hold_one_size_and_results_keep_the_input_order() -> None:
    detector: PaddingStubDetector = PaddingStubDetector(license=License.MIT, settings=build_settings())
    sizes: list[tuple[int, int]] = [(100, 50), (50, 100), (100, 50), (3, 3), (100, 50)]
    results: list[DetectionResult] = detector.detect_images(
        [Image.new("RGB", size) for size in sizes], Prompt.from_class_names(("cat", "dog"))
    )
    assert [image.size for image in detector.images] == [(100, 50)] * 3 + [(50, 100), (3, 3)]
    assert detector.mini_batch_sizes == [2, 1, 1, 1]
    assert [(result.image_size.width, result.image_size.height) for result in results] == sizes


def test_image_without_pixels_is_rejected_before_inference() -> None:
    detector: StubDetector = StubDetector(license=License.MIT, settings=build_settings())
    images: list[Image.Image] = [Image.new("RGB", (4, 4))] * 2 + [Image.new("RGB", (0, 5))]
    with pytest.raises(ValueError, match=r"must be positive. got \(0, 5\)"):
        detector.detect_images(images, Prompt.from_class_names(("cat", "dog")))
    assert detector.mini_batch_sizes == []


class LazyImages(Sequence[Image.Image]):
    """Makes an image each time it is asked for one, as a dataset reads files."""

    def __init__(self, widths: Sequence[int]) -> None:
        self.widths: Sequence[int] = widths
        self.read_widths: list[int] = []

    @overload
    def __getitem__(self, index: int) -> Image.Image: ...
    @overload
    def __getitem__(self, index: slice) -> "LazyImages": ...
    def __getitem__(self, index: int | slice) -> "Image.Image | LazyImages":
        if isinstance(index, slice):
            return LazyImages(self.widths[index])
        self.read_widths.append(self.widths[index])
        return Image.new("RGB", (self.widths[index], 8))

    def __len__(self) -> int:
        return len(self.widths)


def test_images_of_a_lazy_sequence_are_read_once_and_checked_by_mini_batch() -> None:
    detector: StubDetector = StubDetector(license=License.MIT, settings=build_settings())
    prompt: Prompt = Prompt.from_class_names(("cat", "dog"))
    images: LazyImages = LazyImages((10, 11, 12))
    results: list[DetectionResult] = detector.detect_images(images, prompt)
    assert images.read_widths == [10, 11, 12]
    assert [result.image_size.width for result in results] == [10, 11, 12]
    with pytest.raises(ValueError, match=r"must be positive. got \(0, 8\)"):
        detector.detect_images(LazyImages((10, 0)), prompt)


def test_images_are_converted_to_rgb() -> None:
    detector: StubDetector = StubDetector(license=License.MIT, settings=build_settings())
    prompt: Prompt = Prompt.from_class_names(("cat", "dog"))
    rgb: Image.Image = Image.new("RGB", (3, 1), (10, 20, 30))
    wide: Image.Image = Image.fromarray(np.array([[1000, 30000, 65535]], dtype=np.uint16))
    transparent: Image.Image = Image.new("RGBA", (3, 1), (200, 0, 0, 0))
    _ = detector.detect_images([rgb, wide, transparent], prompt)
    assert detector.images[0] is rgb
    assert np.asarray(detector.images[1])[0].tolist() == [[0] * 3, [115] * 3, [255] * 3]
    assert np.asarray(detector.images[2])[0].tolist() == [[255] * 3] * 3


def test_detect_applies_class_wise_nms() -> None:
    detector: StubDetector = StubDetector(license=License.MIT, settings=build_settings(nms_iou_threshold=0.5))
    result: DetectionResult = detector.detect(Image.new("RGB", (100, 50)), Prompt.from_class_names(("cat", "dog")))
    assert result.confidences.tolist() == pytest.approx([0.9, 0.6])


def test_queries_of_one_class_are_merged_by_class_wise_nms() -> None:
    detector: StubDetector = StubDetector(license=License.MIT, settings=build_settings(nms_iou_threshold=0.5))
    detector.query_ids = [1, 2, 0, 3]
    prompt: Prompt = Prompt.from_texts({"car": ("car", "suv", "taxi"), "dog": ("dog",)})
    result: DetectionResult = detector.detect(Image.new("RGB", (100, 50)), prompt)
    assert result.confidences.tolist() == pytest.approx([0.9, 0.6])
    assert result.class_ids.tolist() == [0, 1]
    assert [(detection.class_name, detection.matched_query) for detection in result] == [
        ("car", TextQuery("taxi")),
        ("dog", TextQuery("dog")),
    ]


def test_queries_are_kept_without_nms() -> None:
    detector: StubDetector = StubDetector(license=License.MIT, settings=build_settings())
    detector.query_ids = [1, 2, 0, 3]
    prompt: Prompt = Prompt.from_texts({"car": ("car", "suv", "taxi"), "dog": ("dog",)})
    result: DetectionResult = detector.detect(Image.new("RGB", (100, 50)), prompt)
    assert [detection.matched_query for detection in result] == [TextQuery("taxi"), TextQuery("suv"), TextQuery("dog")]
    assert result.class_names == ("car", "dog")


def build_mixed_prompt() -> Prompt:
    reference: VisualReference = VisualReference(
        image=Image.new("RGB", (8, 8)),
        boxes=Boxes2D.register(value=np.array([[0.0, 0.0, 4.0, 4.0]]), box2d_format=Box2DFormat.XYXY),
    )
    return Prompt(
        {
            "car": (TextQuery("car"), TextQuery("suv"), VisualQuery((reference,))),
            "dog": (TextQuery("dog"),),
        }
    )


def test_unsupported_query_kind_is_rejected_before_inference() -> None:
    detector: StubDetector = StubDetector(license=License.MIT, settings=build_settings())
    with pytest.raises(ValueError, match=r"does not support \['visual'\] queries"):
        detector.detect(Image.new("RGB", (100, 50)), build_mixed_prompt())
    assert detector.mini_batch_sizes == []
    assert detector.supported_prompt_kinds == DetectorBackend.GROUNDING_DINO.supported_prompt_kinds


class VisualStubDetector(StubDetector):
    BACKEND: ClassVar[DetectorBackend] = DetectorBackend.OWL_VIT


def test_text_and_visual_queries_of_one_class_are_merged() -> None:
    detector: VisualStubDetector = VisualStubDetector(
        license=License.MIT, settings=build_settings(DetectorBackend.OWL_VIT, nms_iou_threshold=0.5)
    )
    detector.query_ids = [1, 2, 0, 3]
    prompt: Prompt = build_mixed_prompt()
    result: DetectionResult = detector.detect(Image.new("RGB", (100, 50)), prompt)
    assert result.class_ids.tolist() == [0, 1]
    assert [(detection.class_name, detection.matched_query) for detection in result] == [
        ("car", prompt.queries[2]),
        ("dog", TextQuery("dog")),
    ]


def test_settings_of_another_backend_are_rejected() -> None:
    with pytest.raises(ValueError, match="needs grounding_dino settings"):
        StubDetector(license=License.MIT, settings=build_settings(backend=DetectorBackend.YOLOE))


class MismatchedDetector(StubDetector):
    def _detect_mini_batch(self, images: Sequence[Image.Image], prompt: Prompt) -> list[DetectionResult]:
        return self._postprocess(
            query_probabilities=torch.zeros(1, 3, 1),
            normalized_cxcywh=torch.zeros(1, 2, 4),
            prompt=prompt,
            image_sizes=[ImageSize.from_image(image) for image in images],
        )


@dataclass(eq=False, kw_only=True)
class NanDetector(StubDetector):
    is_box_nan: bool

    def _detect_mini_batch(self, images: Sequence[Image.Image], prompt: Prompt) -> list[DetectionResult]:
        query_probabilities: torch.Tensor = torch.full((1, 2, 2), 0.9)
        boxes: torch.Tensor = torch.full((1, 2, 4), 0.5)
        (boxes if self.is_box_nan else query_probabilities)[0, 1, 1] = torch.nan
        return self._postprocess(query_probabilities, boxes, prompt, [ImageSize.from_image(image) for image in images])


@pytest.mark.parametrize("is_box_nan", [False, True])
def test_nan_predictions_raise_instead_of_passing_as_no_detection(is_box_nan: bool) -> None:
    detector: NanDetector = NanDetector(license=License.MIT, settings=build_settings(), is_box_nan=is_box_nan)
    with pytest.raises(FloatingPointError, match="predicted NaN in float32"):
        detector.detect(Image.new("RGB", (4, 4)), Prompt.from_class_names(("cat", "dog")))


def test_boxes_and_probabilities_of_different_counts_are_rejected() -> None:
    with pytest.raises(ValueError, match="must have shapes"):
        MismatchedDetector(license=License.MIT, settings=build_settings()).detect(
            Image.new("RGB", (4, 4)), Prompt.from_class_names(("cat",))
        )
