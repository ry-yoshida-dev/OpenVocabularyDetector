import dataclasses
import io
import time
from collections.abc import Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from typing import TYPE_CHECKING

import numpy as np
import pytest
import torch
from geometry import Box2DFormat, Boxes2D
from inference_engine import Device, Precision, RuntimeSettings, TorchDevicePlacement
from license_kit import License
from model_downloader import WeightsSettings
from numpy.typing import NDArray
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
    load_detector,
)

if TYPE_CHECKING:
    from open_vocabulary_detector.backends.ultralytics import YoloEDetector

EMBEDDING_DIM: int = 512
EXIF_ORIENTATION_TAG: int = 274
ROTATED_BY_90_DEGREES: int = 6
IMAGE: Image.Image = Image.fromarray(np.random.default_rng(8).integers(0, 256, (640, 320, 3), dtype=np.uint8))


def random_detector(device: Device) -> "YoloEDetector":
    """
    Random YOLOE, whose text encoder, a download of its own, is replaced by one-hot embeddings of the first letter on
    the CPU, where Ultralytics keeps the model that embeds texts.
    """
    pytest.importorskip("ultralytics")
    from ultralytics.models.yolo.model import YOLOE

    from open_vocabulary_detector.backends.ultralytics import YoloEDetector

    class OneHotYoloEDetector(YoloEDetector):
        def _embed_texts(self, text_queries: Sequence[str]) -> list[torch.Tensor]:
            letters: torch.Tensor = torch.tensor([ord(text_query[0]) for text_query in text_queries])
            return list(torch.nn.functional.one_hot(letters, EMBEDDING_DIM).float())

    torch.manual_seed(0)
    return OneHotYoloEDetector(
        settings=DetectorSettings(
            backend=DetectorBackend.YOLOE,
            weights=WeightsSettings(name="random"),
            thresholds=DetectionThresholds(confidence_threshold=0.0, nms_iou_threshold=0.7),
            execution=RuntimeSettings(device=device),
        ),
        license=License.MIT,
        model=YOLOE("yoloe-11s.yaml"),
        placement=TorchDevicePlacement(device, Precision.FLOAT32),
    )


@pytest.fixture(scope="module")
def detector() -> "YoloEDetector":
    return random_detector(Device.CPU)


def active_embeddings(detector: "YoloEDetector") -> torch.Tensor:
    embeddings: object = getattr(detector.model.model, "pe", None)
    assert isinstance(embeddings, torch.Tensor)
    return embeddings[0]


def with_orientation(image: Image.Image) -> Image.Image:
    exif: Image.Exif = Image.Exif()
    exif[EXIF_ORIENTATION_TAG] = ROTATED_BY_90_DEGREES
    file: io.BytesIO = io.BytesIO()
    image.save(file, "PNG", exif=exif)
    return Image.open(file)


def reference_prompt(image: Image.Image, xyxy: list[float]) -> Prompt:
    boxes: Boxes2D[np.ndarray] = Boxes2D.register(value=np.array([xyxy]), box2d_format=Box2DFormat.XYXY)
    return Prompt({"mug": (VisualQuery((VisualReference(image=image, boxes=boxes),)),)})


def test_boxes_refer_to_the_given_pixels_whatever_the_exif_orientation(detector: "YoloEDetector") -> None:
    prompt: Prompt = Prompt.from_class_names(("cat", "dog"))
    expected: DetectionResult = detector.detect(IMAGE, prompt)
    result: DetectionResult = detector.detect(with_orientation(IMAGE), prompt)
    assert len(expected) > 0
    assert expected.xyxy[:, 3].max() > IMAGE.width
    np.testing.assert_allclose(result.xyxy, expected.xyxy)
    np.testing.assert_allclose(result.confidences, expected.confidences)


def test_reference_boxes_refer_to_the_given_pixels_whatever_the_exif_orientation(detector: "YoloEDetector") -> None:
    box: list[float] = [20.0, 400.0, 300.0, 620.0]
    detector.detect(IMAGE, reference_prompt(IMAGE, box))
    expected: torch.Tensor = active_embeddings(detector)
    detector.detect(IMAGE, reference_prompt(with_orientation(IMAGE), box))
    assert torch.equal(active_embeddings(detector), expected)


def test_model_scores_the_queries_of_every_new_prompt(detector: "YoloEDetector") -> None:
    detector.detect(IMAGE, Prompt.from_class_names(("cat", "dog")))
    embeddings: torch.Tensor = active_embeddings(detector)
    detector.detect(IMAGE, Prompt.from_class_names(("dog", "cat")))
    torch.testing.assert_close(active_embeddings(detector), embeddings.flip(0))
    detector.detect(IMAGE, reference_prompt(IMAGE, [0.0, 0.0, 100.0, 100.0]))
    first: torch.Tensor = active_embeddings(detector)
    detector.detect(IMAGE, reference_prompt(IMAGE, [100.0, 300.0, 300.0, 600.0]))
    assert not torch.allclose(active_embeddings(detector), first)


def test_text_and_visual_queries_mix_in_query_order(detector: "YoloEDetector") -> None:
    visual: Prompt = reference_prompt(IMAGE, [0.0, 0.0, 100.0, 100.0])
    detector.detect(IMAGE, visual)
    visual_embedding: torch.Tensor = active_embeddings(detector)[0]
    detector.detect(IMAGE, Prompt({"mug": (*visual.queries, TextQuery("cup")), "dog": (TextQuery("dog"),)}))
    torch.testing.assert_close(active_embeddings(detector)[0], visual_embedding)
    assert active_embeddings(detector)[1:].argmax(dim=1).tolist() == [ord("c"), ord("d")]


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="needs a GPU besides the CPU")
def test_text_and_visual_queries_mix_on_a_gpu() -> None:
    detector: YoloEDetector = random_detector(Device.MPS)
    visual: Prompt = reference_prompt(IMAGE, [0.0, 0.0, 100.0, 100.0])
    assert len(detector.detect(IMAGE, Prompt({"mug": (*visual.queries, TextQuery("cup"))}))) > 0


def test_detections_do_not_depend_on_the_other_images_of_the_mini_batch(detector: "YoloEDetector") -> None:
    prompt: Prompt = Prompt.from_class_names(("cat", "dog"))
    images: list[Image.Image] = [IMAGE, IMAGE.transpose(Image.Transpose.ROTATE_90), IMAGE.resize((9, 7))]
    for result, image in zip(detector.detect_images(images, prompt), images, strict=True):
        expected: DetectionResult = detector.detect(image, prompt)
        assert len(expected) > 0
        np.testing.assert_allclose(result.xyxy, expected.xyxy, atol=1e-3)
        np.testing.assert_allclose(result.confidences, expected.confidences, atol=1e-5)


def test_models_run_on_the_gpu_of_the_placement(monkeypatch: pytest.MonkeyPatch) -> None:
    detector: YoloEDetector = random_detector(Device.CPU)
    from ultralytics.engine.results import Results

    from open_vocabulary_detector.backends.ultralytics.detectors import yolo_e

    devices: list[object] = []
    boxes: list[NDArray[np.float64]] = []

    class RecordingPredictor:
        def __init__(self, *, overrides: dict[str, str | int | bool]) -> None:
            devices.append(overrides["device"])

        def setup_model(self, model: object, verbose: bool) -> None: ...

        def set_prompts(self, prompts: Mapping[str, NDArray[np.float64]]) -> None:
            boxes.append(prompts["bboxes"])

        def get_vpe(self, source: object) -> torch.Tensor:
            return torch.ones(1, 1, EMBEDDING_DIM)

    class EmptyResults(Results):
        def __init__(self) -> None:
            self.boxes = None

    def record_predict(source: Sequence[np.ndarray], **options: object) -> list[Results]:
        devices.append(options["device"])
        return [EmptyResults() for _ in source]

    monkeypatch.setattr(TorchDevicePlacement, "device", torch.device("cuda", 1))
    monkeypatch.setattr(yolo_e, "YOLOEVPDetectPredictor", RecordingPredictor)
    monkeypatch.setattr(detector.model, "predict", record_predict)
    assert len(detector.detect(IMAGE, reference_prompt(IMAGE, [0.0, 0.0, 100.0, 100.0]))) == 0
    assert devices == ["cuda:1", "cuda:1"]
    # The predictor takes boxes in pixels.
    np.testing.assert_array_equal(boxes, [[[0.0, 0.0, 100.0, 100.0]]])


def test_threads_with_different_prompts_share_a_detector(
    monkeypatch: pytest.MonkeyPatch, detector: "YoloEDetector"
) -> None:
    from ultralytics.engine.results import Results

    class LetterResults(Results):
        def __init__(self) -> None:
            self.boxes = None

    active_letters: list[int] = []

    def record_predict(source: Sequence[np.ndarray], **_: object) -> list[Results]:
        time.sleep(0.005)  # lets another thread replace the prompt of the model, if it can
        active_letters.append(int(active_embeddings(detector)[0].argmax()) - len(source[0]))
        return [LetterResults() for _ in source]

    monkeypatch.setattr(detector.model, "predict", record_predict)
    # The height of each image tells which prompt it was given with.
    letters: list[str] = ["a", "b", "c"] * 6

    def detect(letter: str) -> None:
        detector.detect(Image.new("RGB", (8, ord(letter))), Prompt.from_class_names((letter,)))

    with ThreadPoolExecutor(max_workers=6) as executor:
        list(executor.map(detect, letters))
    assert active_letters == [0] * len(letters)


@pytest.mark.parametrize(("nms_iou_threshold", "model_iou_threshold"), [(0.4, 0.4), (None, 1.0)])
@pytest.mark.parametrize(("precision", "quantize"), [(Precision.FLOAT32, None), (Precision.FLOAT16, 16)])
def test_settings_and_bgr_pixels_reach_the_model(
    monkeypatch: pytest.MonkeyPatch,
    detector: "YoloEDetector",
    nms_iou_threshold: float | None,
    model_iou_threshold: float,
    precision: Precision,
    quantize: int | None,
) -> None:
    from ultralytics.engine.results import Results

    options: dict[str, object] = {}

    def record_predict(source: Sequence[np.ndarray], **given: object) -> list[Results]:
        options.update(given, pixel=source[0][0, 0].tolist())
        return [Results(orig_img=source[0], path="", names={0: "cat"}, boxes=torch.tensor([[1, 1, 5, 5, 0.9, 0]]))]

    monkeypatch.setattr(detector.model, "predict", record_predict)
    settings: DetectorSettings = dataclasses.replace(
        detector.settings,
        thresholds=DetectionThresholds(confidence_threshold=0.3, nms_iou_threshold=nms_iou_threshold),
        execution=RuntimeSettings(device=Device.CPU, precision=precision),
    )
    monkeypatch.setattr(detector, "settings", settings)
    result: DetectionResult = detector.detect(Image.new("RGB", (8, 8), (10, 20, 30)), Prompt.from_class_names(("cat",)))
    assert result.xyxy.tolist() == [[1.0, 1.0, 5.0, 5.0]]
    assert options["pixel"] == [30, 20, 10]
    assert (options["conf"], options["iou"], options["agnostic_nms"]) == (0.3, model_iou_threshold, False)
    assert options["quantize"] == quantize


def ultralytics_settings(backend: DetectorBackend, name: str, precision: Precision) -> DetectorSettings:
    return DetectorSettings(
        backend=backend,
        weights=WeightsSettings(name=name, license=License.AGPL_3_0_ONLY),
        thresholds=DetectionThresholds(confidence_threshold=0.0, nms_iou_threshold=None),
        execution=RuntimeSettings(device=Device.CPU, precision=precision),
    )


def test_backend_decides_the_detector_and_yolo_world_scores_the_phrases(monkeypatch: pytest.MonkeyPatch) -> None:
    pytest.importorskip("ultralytics")
    from ultralytics.engine.results import Results

    from open_vocabulary_detector.backends.ultralytics import YoloEDetector, YoloWorldDetector

    def predict_nothing(source: Sequence[np.ndarray], **_: object) -> list[Results]:
        return [Results(orig_img=image, path="", names={}) for image in source]

    assert isinstance(
        load_detector(ultralytics_settings(DetectorBackend.YOLOE, "yoloe-11s.yaml", Precision.FLOAT32)), YoloEDetector
    )
    detector: OpenVocabularyDetector = load_detector(
        ultralytics_settings(DetectorBackend.YOLO_WORLD, "yolov8s-worldv2.yaml", Precision.FLOAT32)
    )
    assert isinstance(detector, YoloWorldDetector)
    classes: list[list[str]] = []
    monkeypatch.setattr(detector.model, "set_classes", classes.append)
    monkeypatch.setattr(detector.model, "predict", predict_nothing)
    detector.detect(IMAGE.resize((32, 32)), Prompt.from_texts({"car": ("suv", "taxi"), "dog": ("dog",)}))
    assert classes == [["suv", "taxi", "dog"]]


def test_bfloat16_is_refused_before_the_weights_are_loaded() -> None:
    pytest.importorskip("ultralytics")
    with pytest.raises(ValueError, match="bfloat16 is not supported"):
        load_detector(ultralytics_settings(DetectorBackend.YOLOE, "missing.pt", Precision.BFLOAT16))
