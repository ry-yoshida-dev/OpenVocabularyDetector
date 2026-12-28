from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import ClassVar, override

from inference_engine import OnnxCheckpointSource, OnnxModelSource, RuntimeKind
from PIL import Image
from transformers import (
    BatchEncoding,
    BatchFeature,
    Owlv2ForObjectDetection,
    Owlv2Processor,
    OwlViTForObjectDetection,
    OwlViTProcessor,
)

from ...backends import DetectorBackend
from ...backends.owl_vit import OwlImageEncoder, OwlTextEncoder
from ..manifest import DetectorExportManifest


@dataclass(frozen=True, kw_only=True, eq=False)
class OwlOnnxSource(OnnxCheckpointSource[DetectorExportManifest]):
    """
    What is exported of an OWL-ViT or OWLv2 checkpoint: its image and text encoders, with the processor saved beside.

    The encoders are the modules PyTorch runs, traced on a mini-batch the processor makes of blank images and short
    queries.

    Attributes
    ----------
    source_weights : str
        ``weights.name`` of the checkpoint, recorded in the manifest.
    model : OwlViTForObjectDetection | Owlv2ForObjectDetection
        Model of the checkpoint.
    processor : OwlViTProcessor | Owlv2Processor
        Processor of the checkpoint.
    """

    EXAMPLE_IMAGE_SIZES: ClassVar[tuple[tuple[int, int], ...]] = ((64, 48), (48, 64))
    EXAMPLE_QUERIES: ClassVar[tuple[str, ...]] = ("a photo", "a cat")

    source_weights: str
    model: OwlViTForObjectDetection | Owlv2ForObjectDetection
    processor: OwlViTProcessor | Owlv2Processor

    @override
    def models(self) -> dict[str, OnnxModelSource]:
        """
        Image encoder and text encoder.

        Returns
        -------
        dict[str, OnnxModelSource]
            Models by the field of the manifest that records them.
        """
        text_encoder: OwlTextEncoder = OwlTextEncoder(self.model)
        images: BatchFeature = self.processor.image_processor(
            images=[Image.new("RGB", size) for size in self.EXAMPLE_IMAGE_SIZES], return_tensors="pt"
        )
        texts: BatchEncoding = self.processor.tokenizer(
            list(self.EXAMPLE_QUERIES), padding="max_length", max_length=text_encoder.token_limit, return_tensors="pt"
        )
        return {
            DetectorExportManifest.IMAGE_ENCODER: OnnxModelSource(
                module=OwlImageEncoder(self.model),
                example_inputs={name: images[name] for name in OwlImageEncoder.INPUT_NAMES},
                output_names=OwlImageEncoder.OUTPUT_NAMES,
            ),
            DetectorExportManifest.TEXT_ENCODER: OnnxModelSource(
                module=text_encoder,
                example_inputs={name: texts[name] for name in OwlTextEncoder.INPUT_NAMES},
                output_names=OwlTextEncoder.OUTPUT_NAMES,
            ),
        }

    @override
    def save_companions(self, directory: Path, runtime: RuntimeKind, model_names: Mapping[str, str]) -> None:
        """
        Save the processor.

        Parameters
        ----------
        directory : Path
            Existing export directory.
        runtime : RuntimeKind
            Runtime the models were exported for.
        model_names : Mapping[str, str]
            Name to record of every model, by role.
        """
        self.processor.save_pretrained(directory)

    @override
    def manifest(self, runtime: RuntimeKind, model_names: Mapping[str, str]) -> DetectorExportManifest:
        """
        Record the checkpoint and its models.

        Parameters
        ----------
        runtime : RuntimeKind
            Runtime the models were exported for.
        model_names : Mapping[str, str]
            Name to record of every model, by role.

        Returns
        -------
        DetectorExportManifest
            Manifest of the export.
        """
        return DetectorExportManifest(
            runtime=runtime,
            backend=DetectorBackend.OWL_VIT,
            model_type=self.model.config.model_type,
            text_token_limit=OwlTextEncoder(self.model).token_limit,
            source_weights_path=self.source_weights,
            image_encoder=model_names[DetectorExportManifest.IMAGE_ENCODER],
            text_encoder=model_names[DetectorExportManifest.TEXT_ENCODER],
        )
