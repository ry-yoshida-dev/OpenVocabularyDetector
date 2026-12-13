from dataclasses import dataclass, field
from pathlib import Path
from typing import ClassVar

import torch
from inference_engine import (
    GraphDestination,
    GraphExportTarget,
    OnnxExporter,
    OnnxFileTarget,
    RuntimeKind,
    TritonModelConfig,
    TritonModelRepository,
    TritonRepositoryTarget,
)
from PIL import Image
from transformers import BatchEncoding, BatchFeature

from ..backends.owl_vit import OwlImageEncoder, OwlTextEncoder, OwlTowerModules, OwlVersion
from ..options import DetectorBackend
from ..settings import DetectorSettings
from .manifest import DetectorExportManifest


@dataclass(frozen=True)
class DetectorOnnxExporter:
    """
    Exports the image and text graphs of an OWL-ViT or OWLv2 checkpoint to ONNX with a dynamic batch size, as files
    for ONNX Runtime or as a Triton model repository.

    The graphs are the modules PyTorch runs, traced on a mini-batch the processor builds from blank images and short
    queries; the processor and a ``DetectorExportManifest`` are saved in the export directory, which the client keeps
    in either case. The other backends fuse text and image inside one model or generate text, and are not exported.

    Attributes
    ----------
    exporter : OnnxExporter
        ONNX export options.
    """

    EXPORTABLE_BACKENDS: ClassVar[frozenset[DetectorBackend]] = frozenset({DetectorBackend.OWL_VIT})
    EXAMPLE_IMAGE_SIZES: ClassVar[tuple[tuple[int, int], ...]] = ((64, 48), (48, 64))
    EXAMPLE_QUERIES: ClassVar[tuple[str, ...]] = ("a photo", "a cat")
    BATCH_AXIS: ClassVar[str] = "batch"
    IMAGE_ENCODER_ROLE: ClassVar[str] = "image_encoder"
    TEXT_ENCODER_ROLE: ClassVar[str] = "text_encoder"

    exporter: OnnxExporter = field(default_factory=OnnxExporter)

    def export(self, settings: DetectorSettings, directory: Path) -> DetectorExportManifest:
        """
        Export the graphs of the checkpoint of ``settings`` as files that ONNX Runtime runs.

        Parameters
        ----------
        settings : DetectorSettings
            Backend and checkpoint; ``device`` and ``precision`` are ignored, the graphs are float32.
        directory : Path
            Directory to write; created when missing.

        Returns
        -------
        DetectorExportManifest
            Manifest saved with the graphs.

        Raises
        ------
        ValueError
            If ``settings.runtime`` is not ``PYTORCH`` or the backend cannot be exported.
        """
        version: OwlVersion = self._version(settings)
        return self._export(settings, version, directory, OnnxFileTarget(directory))

    def export_triton(
        self,
        settings: DetectorSettings,
        directory: Path,
        model_name_prefix: str | None = None,
        config: TritonModelConfig | None = None,
    ) -> DetectorExportManifest:
        """
        Export the graphs of the checkpoint of ``settings`` as two models of a Triton model repository.

        The repository is written to the ``TRITON_REPOSITORY_DIRECTORY`` of ``directory``, to be served by Triton;
        ``directory`` itself, with the processor and manifest, is what a client loads with ``runtime`` ``TRITON``.

        Parameters
        ----------
        settings : DetectorSettings
            Backend and checkpoint; ``device`` and ``precision`` are ignored, the graphs are float32.
        directory : Path
            Directory to write; created when missing.
        model_name_prefix : str | None
            Prefix of the model names, followed by ``_`` and ``IMAGE_ENCODER_ROLE`` or ``TEXT_ENCODER_ROLE``; None
            takes the last component of ``settings.weights_path``.
        config : TritonModelConfig | None
            Serving options of both models; None runs every request as sent.

        Returns
        -------
        DetectorExportManifest
            Manifest saved with the processor, naming the models.

        Raises
        ------
        ValueError
            If ``settings.runtime`` is not ``PYTORCH``, the backend cannot be exported, or the model names are not
            valid directory names.
        """
        version: OwlVersion = self._version(settings)
        target: TritonRepositoryTarget = TritonRepositoryTarget(
            TritonModelRepository(directory / DetectorExportManifest.TRITON_REPOSITORY_DIRECTORY),
            Path(settings.weights_path).name if model_name_prefix is None else model_name_prefix,
            TritonModelConfig() if config is None else config,
        )
        return self._export(settings, version, directory, target)

    def _version(self, settings: DetectorSettings) -> OwlVersion:
        if settings.runtime is not RuntimeKind.PYTORCH:
            raise ValueError(f"export from a checkpoint with runtime {RuntimeKind.PYTORCH}. got {settings.runtime}")
        if settings.backend not in self.EXPORTABLE_BACKENDS:
            raise ValueError(
                f"{settings.backend} detectors cannot be exported to ONNX. "
                + f"exportable: {sorted(backend.value for backend in self.EXPORTABLE_BACKENDS)}"
            )
        return OwlVersion.of_checkpoint(settings.weights_path)

    def _export(
        self, settings: DetectorSettings, version: OwlVersion, directory: Path, target: GraphExportTarget
    ) -> DetectorExportManifest:
        image_graph: GraphDestination = target.destination(self.IMAGE_ENCODER_ROLE)
        text_graph: GraphDestination = target.destination(self.TEXT_ENCODER_ROLE)
        modules: OwlTowerModules = version.detector_class.load_modules(settings.weights_path)
        image_features: BatchFeature = modules.processor.image_processor(
            images=[Image.new("RGB", size) for size in self.EXAMPLE_IMAGE_SIZES], return_tensors="pt"
        )
        text_features: BatchEncoding = modules.processor.tokenizer(
            list(self.EXAMPLE_QUERIES), padding="max_length", max_length=modules.text_token_limit, return_tensors="pt"
        )
        self._export_graph(
            modules.image_encoder,
            image_features,
            OwlTowerModules.IMAGE_INPUT_NAMES,
            OwlImageEncoder.OUTPUT_NAMES,
            image_graph.path,
        )
        self._export_graph(
            modules.text_encoder,
            text_features,
            OwlTowerModules.TEXT_INPUT_NAMES,
            OwlTextEncoder.OUTPUT_NAMES,
            text_graph.path,
        )
        modules.processor.save_pretrained(directory)
        manifest: DetectorExportManifest = DetectorExportManifest(
            backend=settings.backend,
            model_type=version.value,
            text_token_limit=modules.text_token_limit,
            source_weights_path=settings.weights_path,
            runtime=target.runtime,
            image_encoder=image_graph.name,
            text_encoder=text_graph.name,
        )
        manifest.write(directory)
        return manifest

    def _export_graph(
        self,
        module: torch.nn.Module,
        features: BatchFeature | BatchEncoding,
        input_names: tuple[str, ...],
        output_names: tuple[str, ...],
        path: Path,
    ) -> None:
        example_inputs: dict[str, torch.Tensor] = {}
        for name in input_names:
            values: object = features[name]
            if not isinstance(values, torch.Tensor):
                raise TypeError(f"the processor returned {type(values)} for {name!r}, not a tensor.")
            example_inputs[name] = values
        self.exporter.export(
            module.eval(), example_inputs, output_names, {name: {0: self.BATCH_AXIS} for name in input_names}, path
        )
