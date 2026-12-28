from pathlib import Path

from inference_engine import OnnxExportSettings
from model_downloader import ModelDownloader

from ...backends import DetectorBackend
from ...backends.owl_vit import OwlCheckpointLoader
from ...settings import DetectorSettings
from ..models import ExportedDetectorModels
from .source import OwlOnnxSource


class DetectorExporter:
    """
    Exports an OWL-ViT or OWLv2 checkpoint to ONNX with a dynamic batch size, for ONNX Runtime or a Triton server.

    The settings then name the export directory as ``weights.name``, with ``execution.runtime`` ``ONNX`` or ``TRITON``.
    The other backends fuse text and image inside one model or generate text, and are not exported.
    """

    def export(
        self,
        settings: DetectorSettings,
        directory: Path,
        export_settings: OnnxExportSettings | None = None,
        *,
        model_downloader: ModelDownloader | None = None,
    ) -> ExportedDetectorModels:
        """
        Export the checkpoint of ``settings``, which needs the ``onnx`` extra.

        Parameters
        ----------
        settings : DetectorSettings
            Backend and checkpoint; the rest of ``execution`` is ignored, exported models are float32.
        directory : Path
            Directory to write; created when missing, and files of an earlier export are overwritten. A Triton model
            repository goes into its ``ExportedDetectorModels.TRITON_REPOSITORY_DIRECTORY``.
        export_settings : OnnxExportSettings | None
            Runtime, Triton models and operator set of the export; None writes files for ONNX Runtime.
        model_downloader : ModelDownloader | None
            Downloader with its Hub settings and the use policy checked before anything is downloaded; None takes
            ``ModelDownloader()``, which checks no use.

        Returns
        -------
        ExportedDetectorModels
            Exported models, as recorded in ``directory``.

        Raises
        ------
        license_kit.UseRestrictionError
            If the licensing does not permit the intended use.
        ValueError
            If ``settings.execution.runtime`` is not ``PYTORCH``, the backend or the architecture of the checkpoint
            cannot be exported, or the Triton model names are not valid directory names.
        """
        settings.execution.check_exportable()
        if settings.backend is not DetectorBackend.OWL_VIT:
            raise ValueError(
                f"{settings.backend} detectors cannot be exported to ONNX, only {DetectorBackend.OWL_VIT} ones."
            )
        downloader: ModelDownloader = ModelDownloader() if model_downloader is None else model_downloader
        model, processor = OwlCheckpointLoader.load_parts(
            downloader.locate(OwlCheckpointLoader.WEIGHTS, settings.weights)
        )
        source: OwlOnnxSource = OwlOnnxSource(source_weights=settings.weights.name, model=model, processor=processor)
        targets: OnnxExportSettings = OnnxExportSettings() if export_settings is None else export_settings
        return targets.exporter(directory, settings.weights.name).export_checkpoint(source)
