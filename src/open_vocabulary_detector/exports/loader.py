from pathlib import Path
from typing import cast

from inference_engine import ExportedGraphOptions
from transformers import AutoProcessor, Owlv2Processor, OwlViTProcessor

from ..backends.owl_vit import OwlTowers, OwlVersion
from ..detector import OpenVocabularyDetector
from ..settings import DetectorSettings
from .manifest import DetectorExportManifest


class DetectorExportLoader:
    """
    Creates the detector of an export directory, its graphs run by ONNX Runtime or by a Triton server.
    """

    @staticmethod
    def load(settings: DetectorSettings) -> OpenVocabularyDetector:
        """
        Load the detector of an export directory.

        Parameters
        ----------
        settings : DetectorSettings
            Export directory as ``weights_path``, with the backend and ``runtime`` it was exported for; with ``ONNX``,
            ``onnx_providers`` or else the providers of ``device`` run the graphs, and with ``TRITON``, the server
            at ``triton_url`` does, over ``triton_protocol``.

        Returns
        -------
        OpenVocabularyDetector
            Detector of the exported architecture.

        Raises
        ------
        ValueError
            If the export was made for another backend or runtime.
        TypeError
            If the saved processor is not an OWL processor.
        """
        directory: Path = Path(settings.weights_path)
        manifest: DetectorExportManifest = DetectorExportManifest.read(directory)
        if manifest.backend is not settings.backend:
            raise ValueError(f"{directory} was exported from a {manifest.backend} checkpoint, not {settings.backend}.")
        if manifest.runtime is not settings.runtime:
            raise ValueError(
                f"{directory} was exported for runtime {manifest.runtime}, not {settings.runtime}; "
                + "export the checkpoint again for this runtime."
            )
        processor: object = cast(object, AutoProcessor.from_pretrained(directory))
        if not isinstance(processor, OwlViTProcessor | Owlv2Processor):
            raise TypeError(f"{directory} holds no OWL processor. got {type(processor)}")
        options: ExportedGraphOptions = settings.graph_options
        towers: OwlTowers = OwlTowers(
            processor=processor,
            image_encoder=options.open(settings.runtime, settings.device, directory, manifest.image_encoder),
            text_encoder=options.open(settings.runtime, settings.device, directory, manifest.text_encoder),
            text_token_limit=manifest.text_token_limit,
        )
        return OwlVersion(manifest.model_type).detector_class(settings, towers)
