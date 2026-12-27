from dataclasses import replace
from pathlib import Path
from typing import cast

from license_kit import LicenseExpression
from model_downloader import ModelDownloader
from transformers import AutoProcessor, Owlv2Processor, OwlViTProcessor

from ..backends.owl_vit import OwlCheckpointLoader, OwlDetector
from ..settings import DetectorSettings
from .manifest import DetectorExportManifest


class DetectorExportLoader:
    """
    Creates the detector of an export directory, its models run by ONNX Runtime or by a Triton server.
    """

    @staticmethod
    def load(settings: DetectorSettings, model_downloader: ModelDownloader) -> OwlDetector:
        """
        Load the detector of an export directory.

        Parameters
        ----------
        settings : DetectorSettings
            Export directory as ``weights.name``, with the ``execution.runtime`` it was exported for.
        model_downloader : ModelDownloader
            Its use policy is checked for the weights the export was made from; nothing is downloaded.

        Returns
        -------
        OwlDetector
            Detector on the exported models.

        Raises
        ------
        FileNotFoundError
            If ``weights.name`` is not an export directory.
        ValueError
            If the export was made for another runtime.
        TypeError
            If the saved processor is not an OWL processor.
        license_kit.UseRestrictionError
            If the licensing does not permit the intended use.
        """
        directory: Path = Path(settings.weights.name)
        manifest: DetectorExportManifest = DetectorExportManifest.read(directory)
        license: LicenseExpression = model_downloader.check_use(
            OwlCheckpointLoader.WEIGHTS, replace(settings.weights, name=manifest.source_weights_path)
        )
        manifest.check_runtime(settings.execution.runtime, directory)
        processor: object = cast(object, AutoProcessor.from_pretrained(directory))
        if not isinstance(processor, OwlViTProcessor | Owlv2Processor):
            raise TypeError(f"{directory} holds no OWL processor. got {type(processor)}")
        return OwlDetector(
            settings=settings,
            license=license,
            processor=processor,
            image_encoder=settings.execution.open_model(directory, manifest.image_encoder),
            text_encoder=settings.execution.open_model(directory, manifest.text_encoder),
            text_token_limit=manifest.text_token_limit,
        )
