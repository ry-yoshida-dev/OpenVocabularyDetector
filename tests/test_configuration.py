from dataclasses import asdict
from pathlib import Path

import pytest
from inference_engine import Precision, RuntimeKind, RuntimeSettings
from model_downloader import WeightsSettings
from omegaconf import OmegaConf

import open_vocabulary_detector
from open_vocabulary_detector import (
    DETECTOR_PRESETS,
    DetectionThresholds,
    DetectorBackend,
    DetectorLoader,
    DetectorSettings,
    PromptKind,
)

PRESET_DIRECTORY: Path = Path(open_vocabulary_detector.__file__).parent / "config"


def test_every_backend_has_presets() -> None:
    assert {name.partition("/")[0] for name in DETECTOR_PRESETS.names()} == {
        backend.value for backend in DetectorBackend
    }


@pytest.mark.parametrize("name", DETECTOR_PRESETS.names())
def test_preset_writes_every_field(name: str) -> None:
    settings: DetectorSettings = DETECTOR_PRESETS.load(name)
    assert name.startswith(f"{settings.backend}/")
    document: object = OmegaConf.to_container(OmegaConf.load(PRESET_DIRECTORY / f"{name}.yaml"))
    # Every option is written out at its default, so Hydra overrides of any of them need no "+".
    assert document == {
        "detector": {
            "backend": settings.backend,
            "weights": {
                "name": settings.weights.name,
                "license": None if settings.weights.license is None else settings.weights.license.value,
                "revision": None,
                "is_pickle_allowed": False,
            },
            "thresholds": asdict(settings.thresholds),
            "execution": asdict(RuntimeSettings(batch_size=settings.execution.batch_size)),
        }
    }


def test_backend_capabilities() -> None:
    text_and_visual: frozenset[PromptKind] = frozenset({PromptKind.TEXT, PromptKind.VISUAL})
    assert DetectorBackend.GROUNDING_DINO.supported_prompt_kinds == frozenset({PromptKind.TEXT})
    assert DetectorBackend.OWL_VIT.supported_prompt_kinds == text_and_visual
    assert DetectorBackend.OMDET_TURBO.supported_prompt_kinds == frozenset({PromptKind.TEXT})
    assert DetectorBackend.FLORENCE2.supported_prompt_kinds == frozenset({PromptKind.TEXT})
    assert DetectorBackend.YOLOE.supported_prompt_kinds == text_and_visual
    assert DetectorBackend.YOLO_WORLD.supported_prompt_kinds == frozenset({PromptKind.TEXT})


def test_invalid_thresholds_raise() -> None:
    with pytest.raises(ValueError, match="confidence_threshold"):
        DetectionThresholds(confidence_threshold=1.5, nms_iou_threshold=None)


@pytest.mark.parametrize("runtime", [RuntimeKind.ONNX, RuntimeKind.TRITON])
def test_backends_without_exports_refuse_the_runtimes_of_exports(runtime: RuntimeKind) -> None:
    settings: DetectorSettings = DetectorSettings(
        backend=DetectorBackend.FLORENCE2,
        weights=WeightsSettings(name="not/downloaded"),
        thresholds=DetectionThresholds(confidence_threshold=0.25, nms_iou_threshold=None),
        execution=RuntimeSettings(runtime=runtime, precision=Precision.FLOAT32),
    )
    with pytest.raises(ValueError, match="runtime pytorch only"):
        DetectorLoader.load(settings)
