from dataclasses import replace
from pathlib import Path

import pytest
from file_downloader import FileDownloader
from inference_engine import RuntimeKind, RuntimeSettings
from license_kit import UNDECLARED_LICENSE, IntendedUse, License, UsePolicy, UseRestrictionError
from model_downloader import ModelDownloader, WeightsSettings

from open_vocabulary_detector import (
    DETECTOR_PRESETS,
    DetectionThresholds,
    DetectorBackend,
    DetectorLoader,
    DetectorSettings,
)
from open_vocabulary_detector.export import DetectorExporter, DetectorExportManifest

PRODUCT: UsePolicy = UsePolicy(
    intended_use=IntendedUse(
        is_commercial=True,
        is_research_only=False,
        is_used_for_ai_training=False,
        is_modified=False,
        is_combined=False,
        is_redistributed=False,
        is_offered_over_network=False,
    )
)
ONNX_RUNTIME: RuntimeSettings = RuntimeSettings(runtime=RuntimeKind.ONNX)
CATALOG_BACKENDS: list[DetectorBackend] = [
    DetectorBackend.GROUNDING_DINO,
    DetectorBackend.OWL_VIT,
    DetectorBackend.OMDET_TURBO,
    DetectorBackend.FLORENCE2,
]


def owl_settings(weights: WeightsSettings) -> DetectorSettings:
    return DetectorSettings(
        backend=DetectorBackend.OWL_VIT,
        weights=weights,
        thresholds=DetectionThresholds(confidence_threshold=0.0, nms_iou_threshold=None),
    )


@pytest.mark.parametrize("backend", CATALOG_BACKENDS)
def test_presets_name_every_pinned_checkpoint(backend: DetectorBackend) -> None:
    names: list[str] = [
        DETECTOR_PRESETS.load(name).weights.name for name in DETECTOR_PRESETS.names() if name.startswith(f"{backend}/")
    ]
    assert sorted(names) == list(backend.checkpoint_loader.WEIGHTS.names)


@pytest.mark.parametrize("backend", CATALOG_BACKENDS)
def test_use_the_terms_do_not_allow_is_refused_before_download(
    backend: DetectorBackend, monkeypatch: pytest.MonkeyPatch
) -> None:
    def refuse(*arguments: object) -> None:
        raise AssertionError("downloaded")

    monkeypatch.setattr(FileDownloader, "download", refuse)
    preset: str = next(name for name in DETECTOR_PRESETS.names() if name.startswith(f"{backend}/"))
    settings: DetectorSettings = DETECTOR_PRESETS.load(preset)
    with pytest.raises(UseRestrictionError):
        DetectorLoader.load(settings, ModelDownloader(use_policy=PRODUCT))
    with pytest.raises(AssertionError, match="downloaded"):
        DetectorLoader.load(settings, ModelDownloader(use_policy=replace(PRODUCT, is_unspecified_accepted=True)))


def test_pinned_weights_refuse_a_license_of_the_settings() -> None:
    with pytest.raises(ValueError, match="declare their own license"):
        DetectorLoader.load(owl_settings(WeightsSettings(name="google/owlv2-base-patch16", license=License.MIT)))


def test_detector_has_the_license_of_its_settings(checkpoint_directory: Path) -> None:
    settings: DetectorSettings = owl_settings(WeightsSettings(name=str(checkpoint_directory / "owlvit")))
    assert DetectorLoader.load(settings).license == UNDECLARED_LICENSE
    declared: DetectorSettings = replace(settings, weights=replace(settings.weights, license=License.MIT))
    assert DetectorLoader.load(declared, ModelDownloader(use_policy=PRODUCT)).license is License.MIT


def test_export_has_the_license_of_its_source(checkpoint_directory: Path, tmp_path: Path) -> None:
    source: DetectorSettings = owl_settings(WeightsSettings(name=str(checkpoint_directory / "owlvit")))
    with pytest.raises(UseRestrictionError):
        DetectorExporter().export(source, tmp_path, model_downloader=ModelDownloader(use_policy=PRODUCT))
    manifest: DetectorExportManifest = DetectorExporter().export(source, tmp_path)
    exported: DetectorSettings = replace(source, weights=WeightsSettings(name=str(tmp_path)), execution=ONNX_RUNTIME)
    assert DetectorLoader.load(exported).license == UNDECLARED_LICENSE
    # An export made from pinned weights, named by the repository as exports of 0.1.0 do.
    replace(manifest, source_weights_path="google/owlvit-base-patch32").write(tmp_path)
    assert (
        DetectorLoader.load(exported).license
        == DetectorBackend.OWL_VIT.checkpoint_loader.WEIGHTS.get("owlvit-base-patch32").license
    )
    with pytest.raises(UseRestrictionError):
        DetectorLoader.load(exported, ModelDownloader(use_policy=PRODUCT))
