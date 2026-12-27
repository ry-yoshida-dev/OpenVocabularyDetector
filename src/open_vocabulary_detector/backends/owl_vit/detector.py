from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import ClassVar, override

import numpy as np
import torch
from image_size import ImageSize
from inference_engine import Array, ModelRuntime
from PIL import Image
from transformers import BatchEncoding, BatchFeature, Owlv2Processor, OwlViTProcessor

from ...cache import QueryEmbeddingStore
from ...detector import OpenVocabularyDetector
from ...prompt import Prompt, VisualReference
from ...results import DetectionResult
from ..backend import DetectorBackend
from .box_query_selector import OwlBoxQuerySelector
from .image_fitting import ImageFitting


@dataclass(eq=False, kw_only=True)
class OwlDetector(OpenVocabularyDetector):
    """
    OWL-ViT and OWLv2 detector, running the image and text encoders of a checkpoint with any runtime.

    Text queries are embedded by the text encoder; visual queries by the patch embeddings that represent their
    reference boxes (image-guided detection), averaged per query. Both kinds may be mixed in one prompt, even
    within one class. Text embeddings are cached per phrase and reference embeddings per reference. A patch scores
    a query as the OWL class head does, by the cosine similarity of their embeddings shifted and scaled per patch.

    Both versions share their heads. The processor decides what predicted boxes are relative to, since that of OWLv2 pads
    images to a square.

    Attributes
    ----------
    processor : OwlViTProcessor | Owlv2Processor
        Processor of the checkpoint.
    image_encoder : ModelRuntime
        ``OwlImageEncoder``, or an export of it.
    text_encoder : ModelRuntime
        ``OwlTextEncoder``, or an export of it.
    text_token_limit : int
        Number of tokens the text encoder reads, padding included.
    """

    BACKEND: ClassVar[DetectorBackend] = DetectorBackend.OWL_VIT
    EPSILON: ClassVar[float] = 1e-6

    processor: OwlViTProcessor | Owlv2Processor
    image_encoder: ModelRuntime
    text_encoder: ModelRuntime
    text_token_limit: int
    _image_fitting: ImageFitting = field(init=False, repr=False)
    _query_embeddings: QueryEmbeddingStore = field(init=False, repr=False)

    @override
    def __post_init__(self) -> None:
        super().__post_init__()
        self._image_fitting = ImageFitting(is_padded_to_square=isinstance(self.processor, Owlv2Processor))
        self._query_embeddings = QueryEmbeddingStore(
            embed_texts=self._embed_texts, embed_references=self._embed_references
        )

    @override
    def _detect_mini_batch(self, images: Sequence[Image.Image], prompt: Prompt) -> list[DetectionResult]:
        patches: dict[str, torch.Tensor] = self._encode_images(images)
        logits: torch.Tensor = self._score(patches, self._query_embeddings.embed(prompt).float())
        image_sizes: list[ImageSize] = [ImageSize.from_image(image) for image in images]
        return self._postprocess(
            query_probabilities=logits.sigmoid(),
            normalized_cxcywh=self._image_fitting.boxes_to_image(patches["boxes"], image_sizes),
            prompt=prompt,
            image_sizes=image_sizes,
        )

    def _score(self, patches: Mapping[str, torch.Tensor], query_embeddings: torch.Tensor) -> torch.Tensor:
        """
        Score every patch against every query as the OWL class head does.

        Parameters
        ----------
        patches : Mapping[str, torch.Tensor]
            Outputs of the image encoder, shapes (B, N, D) and (B, N, 1).
        query_embeddings : torch.Tensor
            Unnormalized query embeddings, shape (Q, D).

        Returns
        -------
        torch.Tensor
            Logits, shape (B, N, Q).
        """
        similarities: torch.Tensor = torch.einsum(
            "bpd,qd->bpq", self._normalized(patches["class_embeddings"]), self._normalized(query_embeddings)
        )
        return (similarities + patches["logit_shift"]) * patches["logit_scale"]

    @classmethod
    def _normalized(cls, embeddings: torch.Tensor) -> torch.Tensor:
        return embeddings / (embeddings.pow(2).sum(dim=-1, keepdim=True).sqrt() + cls.EPSILON)

    def _embed_texts(self, text_queries: Sequence[str]) -> list[torch.Tensor]:
        limit: int = self.text_token_limit
        encoding: BatchEncoding = self.processor.tokenizer(
            list(text_queries), padding="max_length", max_length=limit, return_tensors="np"
        )
        token_count: int = int(np.asarray(encoding["input_ids"]).shape[1])
        if token_count > limit:
            raise ValueError(f"text queries must fit in {limit} tokens. got {token_count} tokens")
        embeddings: torch.Tensor = self._run(self.text_encoder, encoding)["embeddings"]
        return list(embeddings)

    def _embed_references(self, references: Sequence[VisualReference]) -> list[torch.Tensor]:
        return [self._embed_reference(reference) for reference in references]

    def _embed_reference(self, reference: VisualReference) -> torch.Tensor:
        patches: dict[str, torch.Tensor] = self._encode_images([self._to_rgb(reference.image)])
        return OwlBoxQuerySelector.select(
            target_xyxy=self._image_fitting.boxes_to_input(
                torch.from_numpy(reference.normalized_xyxy), ImageSize.from_image(reference.image)
            ),
            predicted_cxcywh=patches["boxes"][0],
            class_embeddings=patches["class_embeddings"][0],
        )

    def _encode_images(self, images: Sequence[Image.Image]) -> dict[str, torch.Tensor]:
        features: BatchFeature = self.processor.image_processor(images=list(images), return_tensors="np")
        return self._run(self.image_encoder, features)

    @staticmethod
    def _run(model: ModelRuntime, features: Mapping[str, object]) -> dict[str, torch.Tensor]:
        """
        Run a model on the arrays it declares out of a processor output.

        Parameters
        ----------
        model : ModelRuntime
            Image or text encoder.
        features : Mapping[str, object]
            Output of the image processor or tokenizer, as NumPy arrays.

        Returns
        -------
        dict[str, torch.Tensor]
            Every output of the model in float32 on the CPU.
        """
        arrays: dict[str, Array] = {name: np.asarray(values) for name, values in features.items()}
        outputs: dict[str, Array] = model.run(model.select_inputs(arrays))
        return {name: torch.from_numpy(values.astype(np.float32)) for name, values in outputs.items()}
