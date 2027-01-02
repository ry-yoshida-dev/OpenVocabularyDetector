import dataclasses

import numpy as np
import pytest
from geometry import BboxCalculator, Box2DFormat, Boxes2D
from image_tools import ImageSize

from open_vocabulary_detector import DetectionResult, Prompt, TextQuery

PROMPT: Prompt = Prompt.from_class_names(("cat", "dog"))
IMAGE_SIZE: ImageSize = ImageSize(width=100, height=50)


def build_result() -> DetectionResult:
    return DetectionResult.from_xyxy(
        xyxy=np.array([[10, 10, 40, 40], [12, 12, 42, 42], [-5, 0, 120, 60], [60, 10, 60, 20]], dtype=np.float64),
        confidences=np.array([0.9, 0.8, 0.3, 0.7], dtype=np.float64),
        query_ids=np.array([0, 0, 1, 1], dtype=np.int64),
        prompt=PROMPT,
        image_size=IMAGE_SIZE,
    )


def test_from_xyxy_clips_and_drops_degenerate_boxes() -> None:
    result: DetectionResult = build_result()
    assert len(result) == 3
    assert result.boxes.box_format is Box2DFormat.XYXY
    np.testing.assert_allclose(result.xyxy[2], [0, 0, 100, 50])
    assert result.class_ids.tolist() == [0, 0, 1]


def test_from_normalized_cxcywh() -> None:
    result: DetectionResult = DetectionResult.from_normalized_cxcywh(
        normalized_cxcywh=np.array([[0.5, 0.5, 0.2, 0.4]], dtype=np.float64),
        confidences=np.array([0.5], dtype=np.float64),
        query_ids=np.array([1], dtype=np.int64),
        prompt=PROMPT,
        image_size=IMAGE_SIZE,
    )
    np.testing.assert_allclose(result.xyxy, [[40, 15, 60, 35]], rtol=1e-6)


def test_filters_and_sort() -> None:
    result: DetectionResult = build_result()
    assert len(result.filter_by_confidence(0.5)) == 2
    # A confidence equal to the threshold is kept.
    assert result.filter_by_confidence(0.8).confidences.tolist() == [0.9, 0.8]
    assert result.sort_by_confidence().confidences.tolist() == [0.9, 0.8, 0.3]


def test_non_maximum_suppression() -> None:
    result: DetectionResult = build_result()
    assert result.non_maximum_suppression(0.5).confidences.tolist() == [0.9, 0.3]
    assert result.non_maximum_suppression(0.1, is_class_agnostic=True).confidences.tolist() == [0.9]


def test_iteration_yields_geometry_boxes() -> None:
    detections = list(build_result())
    assert detections[0].class_name == "cat"
    assert float(detections[0].box.area) == pytest.approx(900.0)


def test_empty_and_validation() -> None:
    assert len(DetectionResult.empty(PROMPT, IMAGE_SIZE)) == 0
    with pytest.raises(ValueError):
        DetectionResult.from_xyxy(
            xyxy=np.array([[0, 0, 1, 1]], dtype=np.float64),
            confidences=np.array([0.5], dtype=np.float64),
            query_ids=np.array([2], dtype=np.int64),
            prompt=PROMPT,
            image_size=IMAGE_SIZE,
        )


def test_class_ids_follow_the_matched_query() -> None:
    prompt: Prompt = Prompt.from_texts({"car": ("suv", "taxi"), "dog": ("dog",)})
    result: DetectionResult = DetectionResult.from_xyxy(
        xyxy=np.array([[10, 10, 40, 40], [12, 12, 42, 42], [60, 10, 90, 40]], dtype=np.float64),
        confidences=np.array([0.8, 0.9, 0.7], dtype=np.float64),
        query_ids=np.array([0, 1, 2], dtype=np.int64),
        prompt=prompt,
        image_size=IMAGE_SIZE,
    )
    assert result.class_ids.tolist() == [0, 0, 1]
    merged: DetectionResult = result.non_maximum_suppression(0.5)
    assert merged.query_ids.tolist() == [1, 2]
    assert [detection.matched_query for detection in merged] == [TextQuery("taxi"), TextQuery("dog")]


@pytest.mark.parametrize("confidence", [float("nan"), -0.1, 1.5])
def test_confidences_outside_the_unit_interval_are_rejected(confidence: float) -> None:
    with pytest.raises(ValueError, match="confidences must be in"):
        DetectionResult.from_xyxy(
            xyxy=np.array([[0, 0, 1, 1]], dtype=np.float64),
            confidences=np.array([confidence], dtype=np.float64),
            query_ids=np.array([0], dtype=np.int64),
            prompt=PROMPT,
            image_size=IMAGE_SIZE,
        )


def greedy_suppression(result: DetectionResult, iou_threshold: float, is_class_agnostic: bool) -> list[int]:
    overlaps: np.ndarray = np.asarray(BboxCalculator.compute_iou(result.xyxy, result.xyxy))
    kept: list[int] = []
    for index in np.argsort(-result.confidences, kind="stable").tolist():
        if not any(
            overlaps[index, other] > iou_threshold
            and (is_class_agnostic or result.class_ids[index] == result.class_ids[other])
            for other in kept
        ):
            kept.append(index)
    return kept


# torchvision suppresses more than 1000 boxes by another method than fewer.
@pytest.mark.parametrize("count", [200, 1200])
@pytest.mark.parametrize("is_class_agnostic", [False, True])
def test_non_maximum_suppression_is_greedy_and_keeps_the_order_of_equal_confidences(
    count: int, is_class_agnostic: bool
) -> None:
    random: np.random.Generator = np.random.default_rng(9)
    corners: np.ndarray = random.uniform(0, 400, (count, 2))
    result: DetectionResult = DetectionResult.from_xyxy(
        xyxy=np.hstack([corners, corners + random.uniform(20, 90, (count, 2))]),
        confidences=random.integers(1, 6, count) / 5,
        query_ids=random.integers(0, 2, count),
        prompt=PROMPT,
        image_size=ImageSize(width=500, height=500),
    )
    expected: DetectionResult = result.select(np.array(greedy_suppression(result, 0.3, is_class_agnostic)))
    kept: DetectionResult = result.non_maximum_suppression(0.3, is_class_agnostic)
    assert 0 < len(kept) < count
    np.testing.assert_array_equal(kept.xyxy, expected.xyxy)
    np.testing.assert_array_equal(kept.query_ids, expected.query_ids)


@pytest.mark.parametrize("dtype", [np.float16, np.float32])
def test_non_maximum_suppression_takes_confidences_of_lower_precision(dtype: type[np.floating]) -> None:
    result: DetectionResult = build_result()
    reduced: DetectionResult = dataclasses.replace(result, confidences=result.confidences.astype(dtype))
    kept: DetectionResult = reduced.non_maximum_suppression(0.5)
    np.testing.assert_array_equal(kept.xyxy, result.non_maximum_suppression(0.5).xyxy)


def test_boxes_over_the_edge_do_not_suppress_those_of_other_classes() -> None:
    # Built without clipping. torchvision moves classes apart by the largest coordinate, which negative ones undo.
    result: DetectionResult = DetectionResult(
        boxes=Boxes2D(np.array([[60.0, 60.0, 110.0, 110.0], [-51.0, -51.0, -1.0, -1.0]]), Box2DFormat.XYXY),
        confidences=np.array([0.9, 0.8]),
        query_ids=np.array([0, 1]),
        prompt=PROMPT,
        image_size=IMAGE_SIZE,
    )
    assert len(result.non_maximum_suppression(0.5)) == 2


def test_editing_what_a_result_returns_does_not_change_the_result() -> None:
    result: DetectionResult = build_result()
    expected: np.ndarray = result.xyxy
    for detection in result:
        detection.box.value[:] = -1.0
    result.xyxy[:] = -1.0
    np.testing.assert_array_equal(result.xyxy, expected)


def test_negative_indices_are_rejected_instead_of_counting_from_the_end() -> None:
    result: DetectionResult = build_result()
    with pytest.raises(IndexError, match="must not be negative"):
        result.select(np.array([0, -1]))
    with pytest.raises(IndexError, match="must not be negative"):
        PROMPT.class_ids_of(np.array([-1]))
    assert len(result.select(np.array([True, False, True]))) == 2


@pytest.mark.parametrize(
    ("xyxy", "message"), [(np.full((2, 4), np.nan), "must not be NaN"), (np.zeros((4, 2)), "must have shapes")]
)
def test_unusable_boxes_are_rejected_instead_of_dropped(xyxy: np.ndarray, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        DetectionResult.from_xyxy(xyxy, np.full(2, 0.5), np.zeros(2, dtype=np.int64), PROMPT, IMAGE_SIZE)
    with pytest.raises(ValueError, match="must not be NaN"):
        DetectionResult(
            Boxes2D(np.full((1, 4), np.nan), Box2DFormat.XYXY), np.ones(1), np.zeros(1, int), PROMPT, IMAGE_SIZE
        )
