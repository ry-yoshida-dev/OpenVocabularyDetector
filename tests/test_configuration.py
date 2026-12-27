from dataclasses import asdict, fields
from pathlib import Path
from typing import cast

import pytest
import yaml
from model_loader.transformers import TransformersLoader

import open_vocabulary_detector
from open_vocabulary_detector import (
    DetectionThresholds,
    DetectorBackend,
    DetectorSettings,
    Device,
    OnnxRuntimeOptions,
    PromptKind,
    RuntimeSettings,
)

PRESET_DIRECTORY: Path = Path(open_vocabulary_detector.__file__).parent / "config"


def load_preset_section(path: Path) -> dict[str, object]:
    document: object = yaml.safe_load(path.read_text(encoding="utf-8"))
    assert isinstance(document, dict)
    # YAML mappings are untyped, so give the keys and values the widest type.
    typed_document: dict[object, object] = cast(dict[object, object], document)
    section: object = typed_document["detector"]
    assert isinstance(section, dict)
    typed_section: dict[object, object] = cast(dict[object, object], section)
    return {str(key): value for key, value in typed_section.items()}


def test_every_backend_has_presets() -> None:
    preset_backends: set[str] = {path.parent.name for path in PRESET_DIRECTORY.glob("*/*.yaml")}
    assert preset_backends == {backend.value for backend in DetectorBackend}


@pytest.mark.parametrize("path", sorted(PRESET_DIRECTORY.glob("*/*.yaml")), ids=lambda path: path.stem)
def test_preset_matches_settings_schema(path: Path) -> None:
    section: dict[str, object] = load_preset_section(path)
    assert set(section) == {field.name for field in fields(DetectorSettings)}
    assert section["backend"] == path.parent.name
    execution: object = section["execution"]
    assert isinstance(execution, dict)
    typed_execution: dict[object, object] = cast(dict[object, object], execution)
    assert set(typed_execution) == {field.name for field in fields(RuntimeSettings)}
    assert typed_execution["device"] in {device.value for device in Device}
    thresholds: object = section["thresholds"]
    assert isinstance(thresholds, dict)
    typed_thresholds: dict[object, object] = cast(dict[object, object], thresholds)
    assert set(typed_thresholds) == {field.name for field in fields(DetectionThresholds)}
    # Every ONNX Runtime option is written out at its default, so Hydra overrides of any of them need no "+".
    assert typed_execution["onnx_runtime"] == asdict(OnnxRuntimeOptions())


def test_only_presets_without_safetensors_weights_allow_pickles() -> None:
    allowed: set[object] = {
        section["weights_path"]
        for section in map(load_preset_section, PRESET_DIRECTORY.glob("*/*.yaml"))
        if section["is_pickle_allowed"]
    }
    assert allowed == {"google/owlvit-base-patch16", "google/owlvit-large-patch14"}


def owl_settings(weights_path: str, *, is_pickle_allowed: bool = False) -> DetectorSettings:
    return DetectorSettings(
        backend=DetectorBackend.OWL_VIT,
        weights_path=weights_path,
        is_pickle_allowed=is_pickle_allowed,
        thresholds=DetectionThresholds(confidence_threshold=0.1, nms_iou_threshold=None),
    )


def test_checkpoint_loader_of_a_folder_reads_only_that_folder(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("HF_TOKEN", "hf_test")
    loader: TransformersLoader = owl_settings(str(tmp_path)).checkpoint_loader()
    assert loader.location == str(tmp_path)
    assert loader.keywords["local_files_only"]
    assert loader.keywords["token"] is False
    assert not loader.is_pickle_allowed


def test_checkpoint_loader_of_a_repository_sends_the_token_of_the_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("HF_TOKEN", "hf_test")
    loader: TransformersLoader = owl_settings("google/owlvit-base-patch16", is_pickle_allowed=True).checkpoint_loader()
    assert loader.location == "google/owlvit-base-patch16"
    assert not loader.keywords["local_files_only"]
    assert loader.keywords["token"] == "hf_test"
    assert loader.is_pickle_allowed


def test_backend_capabilities() -> None:
    text_and_visual: frozenset[PromptKind] = frozenset({PromptKind.TEXT, PromptKind.VISUAL})
    assert DetectorBackend.GROUNDING_DINO.supported_prompt_kinds == frozenset({PromptKind.TEXT})
    assert DetectorBackend.OWL_VIT.supported_prompt_kinds == text_and_visual
    assert DetectorBackend.OMDET_TURBO.supported_prompt_kinds == frozenset({PromptKind.TEXT})
    assert DetectorBackend.FLORENCE2.supported_prompt_kinds == frozenset({PromptKind.TEXT})
    assert DetectorBackend.YOLOE.supported_prompt_kinds == text_and_visual
    assert DetectorBackend.YOLO_WORLD.supported_prompt_kinds == frozenset({PromptKind.TEXT})


def test_invalid_settings_raise() -> None:
    with pytest.raises(ValueError, match="batch_size"):
        DetectorSettings(
            backend=DetectorBackend.YOLOE,
            weights_path="yoloe-26s-seg.pt",
            thresholds=DetectionThresholds(confidence_threshold=0.25, nms_iou_threshold=0.7),
            execution=RuntimeSettings(batch_size=0),
        )
    with pytest.raises(ValueError, match="confidence_threshold"):
        DetectionThresholds(confidence_threshold=1.5, nms_iou_threshold=None)
    with pytest.raises(ValueError, match="weights_path"):
        DetectorSettings(
            backend=DetectorBackend.YOLOE,
            weights_path=" ",
            thresholds=DetectionThresholds(confidence_threshold=0.25, nms_iou_threshold=None),
        )
