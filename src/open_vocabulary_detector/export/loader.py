from dataclasses import replace
from pathlib import Path
from typing import cast

from license_kit import LicenseExpression
from model_downloader import ModelDownloader
from transformers import AutoProcessor, Owlv2Processor, OwlViTProcessor

from ..backends.owl_vit import OwlCheckpointLoader, OwlDetector
from ..settings import DetectorSettings
from .models import ExportedDetectorModels


def load_exported_detector(settings: DetectorSettings, model_downloader: ModelDownloader) -> OwlDetector:
    """
    Load the detector of an export directory, its models run by ONNX Runtime or by a Triton server.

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
        If ``weights.name`` is not an export directory, or lacks a model or the vocabulary of the tokenizer.
    ValueError
        If the export was made for another runtime.
    TypeError
        If the saved processor is not an OWL processor.
    license_kit.UseRestrictionError
        If the licensing does not permit the intended use.
    """
    directory: Path = Path(settings.weights.name)
    exported_models: ExportedDetectorModels = ExportedDetectorModels.read(directory)
    license: LicenseExpression = model_downloader.check_use(
        OwlCheckpointLoader.WEIGHTS, replace(settings.weights, name=exported_models.source_weights_path)
    )
    exported_models.check_runtime(settings.execution.runtime, directory)
    processor: object = cast(object, AutoProcessor.from_pretrained(directory))
    if not isinstance(processor, OwlViTProcessor | Owlv2Processor):
        raise TypeError(f"{directory} holds no OWL processor. got {type(processor)}")
    OwlCheckpointLoader.check_vocabulary(processor.tokenizer, str(directory))
    return OwlDetector(
        settings=settings,
        license=license,
        processor=processor,
        image_encoder=settings.execution.open_model(directory, exported_models.image_encoder),
        text_encoder=settings.execution.open_model(directory, exported_models.text_encoder),
        text_token_limit=exported_models.text_token_limit,
    )
