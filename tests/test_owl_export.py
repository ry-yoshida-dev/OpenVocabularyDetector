import dataclasses
import sys
from pathlib import Path

import numpy as np
import pytest
from geometry import Box2DFormat, Boxes2D
from inference_engine import (
    Device,
    OnnxAccelerator,
    OnnxExportSettings,
    OnnxRuntimeOptions,
    Precision,
    RuntimeKind,
    RuntimeSettings,
    TritonModelConfig,
    TritonProtocol,
)
from inference_engine.testing import InProcessTritonServer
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
    load_detector,
)
from open_vocabulary_detector.export import DetectorExporter, ExportedDetectorModels

RANDOM: np.random.Generator = np.random.default_rng(4)
IMAGES: list[Image.Image] = [
    Image.fromarray(RANDOM.integers(0, 256, (30, 40, 3), dtype=np.uint8)),
    Image.fromarray(RANDOM.integers(0, 256, (24, 24, 3), dtype=np.uint8)),
    Image.fromarray(RANDOM.integers(0, 256, (40, 28, 3), dtype=np.uint8)),
]
VERSIONS: list[str] = ["owlvit", "owlv2"]
URL: str = "triton.test:8001"


def mixed_prompt() -> Prompt:
    reference: VisualReference = VisualReference(
        image=IMAGES[1], boxes=Boxes2D.register(value=np.array([[2.0, 2.0, 18.0, 20.0]]), box2d_format=Box2DFormat.XYXY)
    )
    return Prompt({"cat": (TextQuery("cat"), VisualQuery((reference,))), "dog": (TextQuery("dog"),)})


def torch_settings(weights_path: Path) -> DetectorSettings:
    return DetectorSettings(
        backend=DetectorBackend.OWL_VIT,
        weights=WeightsSettings(name=str(weights_path)),
        thresholds=DetectionThresholds(confidence_threshold=0.0, nms_iou_threshold=None),
        execution=RuntimeSettings(batch_size=2, device=Device.CPU),
    )


def exported_settings(
    settings: DetectorSettings,
    directory: Path,
    runtime: RuntimeKind,
    triton_protocol: TritonProtocol = TritonProtocol.HTTP,
) -> DetectorSettings:
    return dataclasses.replace(
        settings,
        weights=WeightsSettings(name=str(directory)),
        execution=dataclasses.replace(
            settings.execution,
            runtime=runtime,
            onnx_runtime=OnnxRuntimeOptions(accelerator=OnnxAccelerator.CPU),
            triton_url=URL,
            triton_protocol=triton_protocol,
        ),
    )


def assert_same_detections(results: list[DetectionResult], expected: list[DetectionResult]) -> None:
    for result, expected_result in zip(results, expected, strict=True):
        assert len(result) == len(expected_result)
        np.testing.assert_allclose(result.confidences, expected_result.confidences, atol=1e-5)
        np.testing.assert_allclose(result.xyxy, expected_result.xyxy, atol=1e-3)
        assert result.class_ids.tolist() == expected_result.class_ids.tolist()


def serve(monkeypatch: pytest.MonkeyPatch, directory: Path, protocol: TritonProtocol) -> InProcessTritonServer:
    server: InProcessTritonServer = InProcessTritonServer(
        directory / ExportedDetectorModels.TRITON_REPOSITORY_DIRECTORY, protocol, URL
    )
    monkeypatch.setitem(sys.modules, protocol.client_module, server.client_module())
    return server


@pytest.fixture(scope="module")
def onnx_exports(checkpoint_directory: Path, tmp_path_factory: pytest.TempPathFactory) -> dict[str, Path]:
    directories: dict[str, Path] = {}
    for version in VERSIONS:
        directories[version] = tmp_path_factory.mktemp(f"{version}_onnx")
        DetectorExporter().export(torch_settings(checkpoint_directory / version), directories[version])
    return directories


@pytest.fixture(scope="module")
def triton_exports(checkpoint_directory: Path, tmp_path_factory: pytest.TempPathFactory) -> dict[str, Path]:
    directories: dict[str, Path] = {}
    for version in VERSIONS:
        directories[version] = tmp_path_factory.mktemp(f"{version}_triton")
        DetectorExporter().export(
            torch_settings(checkpoint_directory / version),
            directories[version],
            OnnxExportSettings(runtime=RuntimeKind.TRITON),
        )
    return directories


@pytest.mark.parametrize("version", VERSIONS)
def test_onnx_export_writes_both_models_the_processor_and_the_exported_models(
    onnx_exports: dict[str, Path], version: str
) -> None:
    directory: Path = onnx_exports[version]
    exported_models: ExportedDetectorModels = ExportedDetectorModels.read(directory)
    assert exported_models.model_type == version
    assert exported_models.runtime is RuntimeKind.ONNX
    assert (exported_models.image_encoder, exported_models.text_encoder) == ("image_encoder.onnx", "text_encoder.onnx")
    assert exported_models.text_token_limit == 12
    for name in (exported_models.image_encoder, exported_models.text_encoder, "processor_config.json"):
        assert (directory / name).is_file()


@pytest.mark.parametrize("version", VERSIONS)
def test_onnx_detector_matches_the_pytorch_detector(
    checkpoint_directory: Path, onnx_exports: dict[str, Path], version: str
) -> None:
    settings: DetectorSettings = torch_settings(checkpoint_directory / version)
    expected: list[DetectionResult] = load_detector(settings).detect_images(IMAGES, mixed_prompt())
    onnx_settings: DetectorSettings = exported_settings(settings, onnx_exports[version], RuntimeKind.ONNX)
    assert_same_detections(load_detector(onnx_settings).detect_images(IMAGES, mixed_prompt()), expected)


@pytest.mark.parametrize("protocol", list(TritonProtocol))
@pytest.mark.parametrize("version", VERSIONS)
def test_triton_detector_matches_the_pytorch_detector(
    monkeypatch: pytest.MonkeyPatch,
    checkpoint_directory: Path,
    triton_exports: dict[str, Path],
    version: str,
    protocol: TritonProtocol,
) -> None:
    server: InProcessTritonServer = serve(monkeypatch, triton_exports[version], protocol)
    settings: DetectorSettings = torch_settings(checkpoint_directory / version)
    expected: list[DetectionResult] = load_detector(settings).detect_images(IMAGES, mixed_prompt())
    detector: OpenVocabularyDetector = load_detector(
        exported_settings(settings, triton_exports[version], RuntimeKind.TRITON, protocol)
    )
    assert_same_detections(detector.detect_images(IMAGES, mixed_prompt()), expected)
    assert set(server.requests) == {f"{version}_image_encoder", f"{version}_text_encoder"}


def test_triton_export_takes_a_prefix_and_serving_options(checkpoint_directory: Path, tmp_path: Path) -> None:
    exported_models: ExportedDetectorModels = DetectorExporter().export(
        torch_settings(checkpoint_directory / "owlv2"),
        tmp_path,
        OnnxExportSettings(
            runtime=RuntimeKind.TRITON,
            triton_model_name_prefix="detector",
            triton_model=TritonModelConfig(max_batch_size=4, tensorrt_precision=Precision.FLOAT16),
        ),
    )
    assert ExportedDetectorModels.read(tmp_path) == exported_models
    assert exported_models.runtime is RuntimeKind.TRITON
    assert exported_models.image_encoder == "detector_" + ExportedDetectorModels.IMAGE_ENCODER
    repository: Path = tmp_path / ExportedDetectorModels.TRITON_REPOSITORY_DIRECTORY
    assert sorted(path.name for path in repository.iterdir()) == ["detector_image_encoder", "detector_text_encoder"]
    config: str = (repository / exported_models.image_encoder / "config.pbtxt").read_text(encoding="utf-8")
    assert "max_batch_size: 4" in config
    assert 'value: "FP16"' in config


def test_exports_load_with_their_own_runtime_only(
    monkeypatch: pytest.MonkeyPatch,
    checkpoint_directory: Path,
    onnx_exports: dict[str, Path],
    triton_exports: dict[str, Path],
) -> None:
    settings: DetectorSettings = torch_settings(checkpoint_directory / "owlvit")
    with pytest.raises(ValueError, match="exported for runtime triton, not onnx"):
        load_detector(exported_settings(settings, triton_exports["owlvit"], RuntimeKind.ONNX))
    serve(monkeypatch, onnx_exports["owlvit"], TritonProtocol.HTTP)
    with pytest.raises(ValueError, match="exported for runtime onnx, not triton"):
        load_detector(exported_settings(settings, onnx_exports["owlvit"], RuntimeKind.TRITON))


def test_only_owl_checkpoints_loaded_with_pytorch_are_exported(checkpoint_directory: Path, tmp_path: Path) -> None:
    settings: DetectorSettings = torch_settings(checkpoint_directory / "owlvit")
    with pytest.raises(ValueError, match="cannot be exported"):
        DetectorExporter().export(
            dataclasses.replace(settings, backend=DetectorBackend.GROUNDING_DINO), tmp_path / "unsupported"
        )
    with pytest.raises(ValueError, match="with runtime pytorch"):
        DetectorExporter().export(exported_settings(settings, tmp_path, RuntimeKind.ONNX), tmp_path / "exported")
    assert not (tmp_path / "unsupported").exists()
    assert not (tmp_path / "exported").exists()


def test_export_without_its_vocabulary_is_refused(
    checkpoint_directory: Path, onnx_exports: dict[str, Path], tmp_path: Path
) -> None:
    for path in onnx_exports["owlv2"].iterdir():
        if path.name != "tokenizer.json":
            (tmp_path / path.name).write_bytes(path.read_bytes())
    settings: DetectorSettings = torch_settings(checkpoint_directory / "owlv2")
    with pytest.raises(FileNotFoundError, match="has no tokenizer vocabulary"):
        load_detector(exported_settings(settings, tmp_path, RuntimeKind.ONNX))
