from pathlib import Path
from typing import ClassVar

import torch
from inference_engine import GraphExporter, GraphExportSettings
from PIL import Image
from transformers import BatchEncoding, BatchFeature

from ....options import DetectorBackend
from ....settings import DetectorSettings
from ..image_encoder import OwlImageEncoder
from ..text_encoder import OwlTextEncoder
from ..tower_modules import OwlTowerModules
from ..version import OwlVersion
from .manifest import DetectorExportManifest


class DetectorOnnxExporter:
    """
    Exports the image and text graphs of an OWL-ViT or OWLv2 checkpoint to ONNX with a dynamic batch size, as files
    for ONNX Runtime or as a Triton model repository.

    The graphs are the modules PyTorch runs, traced on a mini-batch the processor builds from blank images and short
    queries; the processor and a ``DetectorExportManifest`` are saved in the export directory, which the client keeps
    in either case. The other backends fuse text and image inside one model or generate text, and are not exported.
    """

    EXPORTABLE_BACKENDS: ClassVar[frozenset[DetectorBackend]] = frozenset({DetectorBackend.OWL_VIT})
    EXAMPLE_IMAGE_SIZES: ClassVar[tuple[tuple[int, int], ...]] = ((64, 48), (48, 64))
    EXAMPLE_QUERIES: ClassVar[tuple[str, ...]] = ("a photo", "a cat")
    IMAGE_ENCODER_ROLE: ClassVar[str] = "image_encoder"
    TEXT_ENCODER_ROLE: ClassVar[str] = "text_encoder"

    def export(
        self, settings: DetectorSettings, directory: Path, export_settings: GraphExportSettings | None = None
    ) -> DetectorExportManifest:
        """
        Export the graphs of the checkpoint of ``settings``.

        The settings then load the export with ``directory`` as ``weights_path`` and the exported ``runtime``.
        Exporting needs the ``onnx`` extra.

        Parameters
        ----------
        settings : DetectorSettings
            Backend and checkpoint; ``device`` and ``precision`` are ignored, the graphs are float32.
        directory : Path
            Directory to write; created when missing, and files of an earlier export are overwritten. A Triton model
            repository goes into its ``DetectorExportManifest.TRITON_REPOSITORY_DIRECTORY``.
        export_settings : GraphExportSettings | None
            Runtime to export for, with the names and serving options of Triton models; None exports for ONNX Runtime.

        Returns
        -------
        DetectorExportManifest
            Manifest saved with the graphs.

        Raises
        ------
        ValueError
            If ``settings.runtime`` is not ``PYTORCH``, the backend cannot be exported, or the Triton model names are
            not valid directory names.
        """
        settings.check_exportable()
        if settings.backend not in self.EXPORTABLE_BACKENDS:
            raise ValueError(
                f"{settings.backend} detectors cannot be exported to ONNX. "
                + f"exportable: {sorted(backend.value for backend in self.EXPORTABLE_BACKENDS)}"
            )
        version: OwlVersion = OwlVersion.of_checkpoint(settings.weights_path)
        modules: OwlTowerModules = version.detector_class.load_modules(settings.weights_path)
        image_features: BatchFeature = modules.processor.image_processor(
            images=[Image.new("RGB", size) for size in self.EXAMPLE_IMAGE_SIZES], return_tensors="pt"
        )
        text_features: BatchEncoding = modules.processor.tokenizer(
            list(self.EXAMPLE_QUERIES), padding="max_length", max_length=modules.text_token_limit, return_tensors="pt"
        )
        graphs: GraphExporter = (GraphExportSettings() if export_settings is None else export_settings).exporter(
            directory, settings.weights_path
        )
        manifest: DetectorExportManifest = DetectorExportManifest(
            backend=settings.backend,
            model_type=version.value,
            text_token_limit=modules.text_token_limit,
            source_weights_path=settings.weights_path,
            runtime=graphs.runtime,
            image_encoder=graphs.export(
                self.IMAGE_ENCODER_ROLE,
                modules.image_encoder,
                self._example_inputs(image_features, OwlTowerModules.IMAGE_INPUT_NAMES),
                OwlImageEncoder.OUTPUT_NAMES,
            ),
            text_encoder=graphs.export(
                self.TEXT_ENCODER_ROLE,
                modules.text_encoder,
                self._example_inputs(text_features, OwlTowerModules.TEXT_INPUT_NAMES),
                OwlTextEncoder.OUTPUT_NAMES,
            ),
        )
        modules.processor.save_pretrained(directory)
        manifest.write(directory)
        return manifest

    @staticmethod
    def _example_inputs(
        features: BatchFeature | BatchEncoding, input_names: tuple[str, ...]
    ) -> dict[str, torch.Tensor]:
        example_inputs: dict[str, torch.Tensor] = {}
        for name in input_names:
            values: object = features[name]
            if not isinstance(values, torch.Tensor):
                raise TypeError(f"the processor returned {type(values)} for {name!r}, not a tensor.")
            example_inputs[name] = values
        return example_inputs
