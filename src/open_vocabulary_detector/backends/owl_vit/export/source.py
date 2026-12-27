from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import ClassVar, override

import torch
from inference_engine import OnnxCheckpointSource, OnnxModelSource, RuntimeKind
from PIL import Image
from transformers import BatchEncoding, BatchFeature

from ....settings import DetectorSettings
from ..image_encoder import OwlImageEncoder
from ..text_encoder import OwlTextEncoder
from ..tower_modules import OwlTowerModules
from ..version import OwlVersion
from .manifest import DetectorExportManifest


@dataclass(frozen=True, eq=False)
class DetectorExportSource(OnnxCheckpointSource[DetectorExportManifest]):
    """
    The image and text graphs of an OWL checkpoint as ``OnnxCheckpointExporter`` exports them, with their processor
    and manifest.

    Attributes
    ----------
    settings : DetectorSettings
        Settings of the checkpoint.
    version : OwlVersion
        Architecture of the checkpoint.
    modules : OwlTowerModules
        Modules of the graphs, with the processor that prepares the inputs they are traced on.
    """

    EXAMPLE_IMAGE_SIZES: ClassVar[tuple[tuple[int, int], ...]] = ((64, 48), (48, 64))
    EXAMPLE_QUERIES: ClassVar[tuple[str, ...]] = ("a photo", "a cat")
    IMAGE_ENCODER_ROLE: ClassVar[str] = "image_encoder"
    TEXT_ENCODER_ROLE: ClassVar[str] = "text_encoder"

    settings: DetectorSettings
    version: OwlVersion
    modules: OwlTowerModules

    @override
    def models(self) -> Mapping[str, OnnxModelSource]:
        image_features: BatchFeature = self.modules.processor.image_processor(
            images=[Image.new("RGB", size) for size in self.EXAMPLE_IMAGE_SIZES], return_tensors="pt"
        )
        text_features: BatchEncoding = self.modules.processor.tokenizer(
            list(self.EXAMPLE_QUERIES),
            padding="max_length",
            max_length=self.modules.text_token_limit,
            return_tensors="pt",
        )
        return {
            self.IMAGE_ENCODER_ROLE: OnnxModelSource(
                module=self.modules.image_encoder,
                example_inputs=self._example_inputs(image_features, OwlTowerModules.IMAGE_INPUT_NAMES),
                output_names=OwlImageEncoder.OUTPUT_NAMES,
            ),
            self.TEXT_ENCODER_ROLE: OnnxModelSource(
                module=self.modules.text_encoder,
                example_inputs=self._example_inputs(text_features, OwlTowerModules.TEXT_INPUT_NAMES),
                output_names=OwlTextEncoder.OUTPUT_NAMES,
            ),
        }

    @override
    def save_companions(self, directory: Path, runtime: RuntimeKind, model_names: Mapping[str, str]) -> None:
        self.modules.processor.save_pretrained(directory)

    @override
    def manifest(self, runtime: RuntimeKind, model_names: Mapping[str, str]) -> DetectorExportManifest:
        return DetectorExportManifest(
            backend=self.settings.backend,
            model_type=self.version.value,
            text_token_limit=self.modules.text_token_limit,
            source_weights_path=self.settings.weights_path,
            runtime=runtime,
            image_encoder=model_names[self.IMAGE_ENCODER_ROLE],
            text_encoder=model_names[self.TEXT_ENCODER_ROLE],
        )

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
