import dataclasses
import sys
from pathlib import Path

import numpy as np
import pytest
from geometry import Box2DFormat, Boxes2D
from inference_engine.testing import InProcessTritonServer
from PIL import Image

from open_vocabulary_detector import (
    DetectionResult,
    DetectionThresholds,
    DetectorBackend,
    DetectorSettings,
    Device,
    OnnxAccelerator,
    OnnxExportSettings,
    OnnxRuntimeOptions,
    OpenVocabularyDetector,
    Precision,
    Prompt,
    RuntimeKind,
    RuntimeSettings,
    TextQuery,
    TritonModelConfig,
    TritonProtocol,
    VisualQuery,
    VisualReference,
)
from open_vocabulary_detector.backends.owl_vit.export import DetectorExportManifest, DetectorOnnxExporter
from open_vocabulary_detector.backends.owl_vit.export.source import DetectorExportSource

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
        weights_path=str(weights_path),
        thresholds=DetectionThresholds(confidence_threshold=0.0, nms_iou_threshold=None),
        execution=RuntimeSettings(batch_size=2, device=Device.CPU),
    )


def exported_settings(settings: DetectorSettings, directory: Path, runtime: RuntimeKind) -> DetectorSettings:
    return dataclasses.replace(
        settings,
        weights_path=str(directory),
        execution=dataclasses.replace(settings.execution, runtime=runtime, triton_url=URL),
    )


def assert_same_detections(results: list[DetectionResult], expected: list[DetectionResult]) -> None:
    for result, expected_result in zip(results, expected, strict=True):
        assert len(result) == len(expected_result)
        np.testing.assert_allclose(result.confidences, expected_result.confidences, atol=1e-5)
        np.testing.assert_allclose(result.xyxy, expected_result.xyxy, atol=1e-3)
        assert result.class_ids.tolist() == expected_result.class_ids.tolist()


def serve(monkeypatch: pytest.MonkeyPatch, directory: Path, protocol: TritonProtocol) -> InProcessTritonServer:
    server: InProcessTritonServer = InProcessTritonServer(
        directory / DetectorExportManifest.TRITON_REPOSITORY_DIRECTORY, protocol, URL
    )
    monkeypatch.setitem(sys.modules, protocol.client_module, server.client_module())
    return server


@pytest.fixture(scope="module")
def onnx_exports(checkpoint_directory: Path, tmp_path_factory: pytest.TempPathFactory) -> dict[str, Path]:
    directories: dict[str, Path] = {}
    for version in VERSIONS:
        directories[version] = tmp_path_factory.mktemp(f"{version}_onnx")
        DetectorOnnxExporter().export(torch_settings(checkpoint_directory / version), directories[version])
    return directories


@pytest.fixture(scope="module")
def triton_exports(checkpoint_directory: Path, tmp_path_factory: pytest.TempPathFactory) -> dict[str, Path]:
    directories: dict[str, Path] = {}
    for version in VERSIONS:
        directories[version] = tmp_path_factory.mktemp(f"{version}_triton")
        DetectorOnnxExporter().export(
            torch_settings(checkpoint_directory / version),
            directories[version],
            OnnxExportSettings(runtime=RuntimeKind.TRITON),
        )
    return directories


@pytest.mark.parametrize("version", VERSIONS)
def test_onnx_export_writes_both_graphs_the_processor_and_the_manifest(
    onnx_exports: dict[str, Path], version: str
) -> None:
    directory: Path = onnx_exports[version]
    manifest: DetectorExportManifest = DetectorExportManifest.read(directory)
    assert manifest.model_type == version
    assert manifest.runtime is RuntimeKind.ONNX
    assert (manifest.image_encoder, manifest.text_encoder) == ("image_encoder.onnx", "text_encoder.onnx")
    assert manifest.text_token_limit == 12
    for name in (manifest.image_encoder, manifest.text_encoder, "processor_config.json"):
        assert (directory / name).is_file()


@pytest.mark.parametrize("version", VERSIONS)
def test_onnx_detector_matches_the_pytorch_detector(
    checkpoint_directory: Path, onnx_exports: dict[str, Path], version: str
) -> None:
    settings: DetectorSettings = torch_settings(checkpoint_directory / version)
    expected: list[DetectionResult] = settings.build().detect_images(IMAGES, mixed_prompt())
    exported: DetectorSettings = exported_settings(settings, onnx_exports[version], RuntimeKind.ONNX)
    onnx_settings: DetectorSettings = dataclasses.replace(
        exported,
        execution=dataclasses.replace(
            exported.execution, onnx_runtime=OnnxRuntimeOptions(accelerator=OnnxAccelerator.CPU)
        ),
    )
    assert_same_detections(onnx_settings.build().detect_images(IMAGES, mixed_prompt()), expected)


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
    expected: list[DetectionResult] = settings.build().detect_images(IMAGES, mixed_prompt())
    exported: DetectorSettings = exported_settings(settings, triton_exports[version], RuntimeKind.TRITON)
    triton_settings: DetectorSettings = dataclasses.replace(
        exported, execution=dataclasses.replace(exported.execution, triton_protocol=protocol)
    )
    detector: OpenVocabularyDetector = triton_settings.build()
    assert_same_detections(detector.detect_images(IMAGES, mixed_prompt()), expected)
    assert set(server.requests) == {f"{version}_image_encoder", f"{version}_text_encoder"}


def test_triton_export_takes_a_prefix_and_serving_options(checkpoint_directory: Path, tmp_path: Path) -> None:
    manifest: DetectorExportManifest = DetectorOnnxExporter().export(
        torch_settings(checkpoint_directory / "owlv2"),
        tmp_path,
        OnnxExportSettings(
            runtime=RuntimeKind.TRITON,
            triton_model_name_prefix="detector",
            triton_model=TritonModelConfig(max_batch_size=4, tensorrt_precision=Precision.FLOAT16),
        ),
    )
    assert DetectorExportManifest.read(tmp_path) == manifest
    assert manifest.runtime is RuntimeKind.TRITON
    assert manifest.image_encoder == "detector_" + DetectorExportSource.IMAGE_ENCODER_ROLE
    repository: Path = tmp_path / DetectorExportManifest.TRITON_REPOSITORY_DIRECTORY
    assert sorted(path.name for path in repository.iterdir()) == ["detector_image_encoder", "detector_text_encoder"]
    config: str = (repository / manifest.image_encoder / "config.pbtxt").read_text(encoding="utf-8")
    assert "max_batch_size: 4" in config
    assert 'value: "FP16"' in config


def test_exports_load_with_their_own_runtime_and_backend_only(
    monkeypatch: pytest.MonkeyPatch,
    checkpoint_directory: Path,
    onnx_exports: dict[str, Path],
    triton_exports: dict[str, Path],
) -> None:
    settings: DetectorSettings = torch_settings(checkpoint_directory / "owlvit")
    with pytest.raises(ValueError, match="exported for runtime triton, not onnx"):
        exported_settings(settings, triton_exports["owlvit"], RuntimeKind.ONNX).build()
    serve(monkeypatch, onnx_exports["owlvit"], TritonProtocol.HTTP)
    with pytest.raises(ValueError, match="exported for runtime onnx, not triton"):
        exported_settings(settings, onnx_exports["owlvit"], RuntimeKind.TRITON).build()
    other_backend: DetectorSettings = dataclasses.replace(
        exported_settings(settings, onnx_exports["owlvit"], RuntimeKind.ONNX), backend=DetectorBackend.GROUNDING_DINO
    )
    with pytest.raises(ValueError, match="exported from a owl_vit checkpoint"):
        other_backend.build()


def test_only_owl_checkpoints_loaded_with_pytorch_are_exported(checkpoint_directory: Path, tmp_path: Path) -> None:
    settings: DetectorSettings = torch_settings(checkpoint_directory / "owlvit")
    with pytest.raises(ValueError, match="cannot be exported"):
        DetectorOnnxExporter().export(
            dataclasses.replace(settings, backend=DetectorBackend.GROUNDING_DINO), tmp_path / "unsupported"
        )
    with pytest.raises(ValueError, match="with runtime pytorch"):
        DetectorOnnxExporter().export(
            dataclasses.replace(settings, execution=dataclasses.replace(settings.execution, runtime=RuntimeKind.ONNX)),
            tmp_path / "exported",
        )
    assert not (tmp_path / "unsupported").exists()
    assert not (tmp_path / "exported").exists()


def test_settings_check_the_exported_graph_options(checkpoint_directory: Path) -> None:
    settings: DetectorSettings = torch_settings(checkpoint_directory / "owlvit")
    with pytest.raises(ValueError, match="needs precision float32"):
        dataclasses.replace(
            settings,
            execution=dataclasses.replace(settings.execution, runtime=RuntimeKind.ONNX, precision=Precision.BFLOAT16),
        )
    with pytest.raises(ValueError, match="triton_url"):
        dataclasses.replace(settings, execution=dataclasses.replace(settings.execution, triton_url=" "))
    with pytest.raises(ValueError, match="accelerator coreml cannot run on device cpu"):
        dataclasses.replace(
            settings,
            execution=dataclasses.replace(
                settings.execution,
                runtime=RuntimeKind.ONNX,
                onnx_runtime=OnnxRuntimeOptions(accelerator=OnnxAccelerator.COREML),
            ),
        )
