import io
from collections.abc import Sequence
from typing import TYPE_CHECKING

import numpy as np
import pytest
import torch
from geometry import Box2DFormat, Boxes2D
from inference_engine import Device, Precision, RuntimeSettings, TorchDevicePlacement
from license_kit import License
from model_downloader import WeightsSettings
from PIL import Image

from open_vocabulary_detector import (
    DetectionResult,
    DetectionThresholds,
    DetectorBackend,
    DetectorSettings,
    Prompt,
    TextQuery,
    VisualQuery,
    VisualReference,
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

    class RecordingPredictor:
        def __init__(self, *, overrides: dict[str, str | int | bool]) -> None:
            devices.append(overrides["device"])

        def setup_model(self, model: object, verbose: bool) -> None: ...

        def set_prompts(self, prompts: object) -> None: ...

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
