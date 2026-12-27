from pathlib import Path
from typing import ClassVar

from inference_engine import OnnxCheckpointExporter, OnnxExportSettings
from model_loader.transformers import TransformersLoader

from ....options import DetectorBackend
from ....settings import DetectorSettings
from ..tower_modules import OwlTowerModules
from ..version import OwlVersion
from .manifest import DetectorExportManifest
from .source import DetectorExportSource


class DetectorOnnxExporter:
    """
    Exports the image and text graphs of an OWL-ViT or OWLv2 checkpoint to ONNX with a dynamic batch size, as files
    for ONNX Runtime or as a Triton model repository.

    The graphs are the modules PyTorch runs, traced on a mini-batch the processor builds from blank images and short
    queries; the processor and a ``DetectorExportManifest`` are saved in the export directory, which the client keeps
    in either case. The other backends fuse text and image inside one model or generate text, and are not exported.
    """

    EXPORTABLE_BACKENDS: ClassVar[frozenset[DetectorBackend]] = frozenset({DetectorBackend.OWL_VIT})

    def export(
        self, settings: DetectorSettings, directory: Path, export_settings: OnnxExportSettings | None = None
    ) -> DetectorExportManifest:
        """
        Export the graphs of the checkpoint of ``settings``.

        The settings then load the export with ``directory`` as ``weights_path`` and the exported ``execution.runtime``.
        Exporting needs the ``onnx`` extra.

        Parameters
        ----------
        settings : DetectorSettings
            Backend and checkpoint; ``execution`` is ignored, the graphs are float32.
        directory : Path
            Directory to write; created when missing, and files of an earlier export are overwritten. A Triton model
            repository goes into its ``DetectorExportManifest.TRITON_REPOSITORY_DIRECTORY``.
        export_settings : OnnxExportSettings | None
            Runtime to export for, with the names and serving options of Triton models; None exports for ONNX Runtime.

        Returns
        -------
        DetectorExportManifest
            Manifest saved with the graphs.

        Raises
        ------
        ValueError
            If ``settings.execution.runtime`` is not ``PYTORCH``, the backend cannot be exported, or the Triton model
            names are not valid directory names.
        """
        settings.execution.check_exportable()
        if settings.backend not in self.EXPORTABLE_BACKENDS:
            raise ValueError(
                f"{settings.backend} detectors cannot be exported to ONNX. "
                + f"exportable: {sorted(backend.value for backend in self.EXPORTABLE_BACKENDS)}"
            )
        loader: TransformersLoader = settings.checkpoint_loader()
        version: OwlVersion = OwlVersion.of_checkpoint(loader)
        modules: OwlTowerModules = version.detector_class.load_modules(loader)
        exporter: OnnxCheckpointExporter = (
            OnnxExportSettings() if export_settings is None else export_settings
        ).exporter(directory, settings.weights_path)
        return exporter.export_checkpoint(DetectorExportSource(settings, version, modules))
