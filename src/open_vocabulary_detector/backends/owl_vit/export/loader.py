from pathlib import Path
from typing import cast

from transformers import AutoProcessor, Owlv2Processor, OwlViTProcessor

from ....detector import OpenVocabularyDetector
from ....settings import DetectorSettings
from ..towers import OwlTowers
from ..version import OwlVersion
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
            the accelerator of ``onnx_runtime`` runs the graphs on ``device``, and with ``TRITON``, the server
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
        towers: OwlTowers = OwlTowers(
            processor=processor,
            image_encoder=settings.open_graph(directory, manifest.image_encoder),
            text_encoder=settings.open_graph(directory, manifest.text_encoder),
            text_token_limit=manifest.text_token_limit,
        )
        return OwlVersion(manifest.model_type).detector_class(settings, towers)
