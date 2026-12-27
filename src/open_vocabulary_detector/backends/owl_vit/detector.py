from abc import abstractmethod
from collections.abc import Mapping, Sequence
from typing import ClassVar

import numpy as np
import torch
from image_size import ImageSize
from inference_engine import Array, ModelRuntime, TorchRuntime
from model_loader.transformers import TransformersLoader
from PIL import Image
from transformers import (
    BatchEncoding,
    BatchFeature,
    Owlv2ForObjectDetection,
    Owlv2Model,
    Owlv2Processor,
    OwlViTForObjectDetection,
    OwlViTModel,
    OwlViTProcessor,
)

from ...cache import QueryEmbeddingStore
from ...detector import OpenVocabularyDetector
from ...options import DetectorBackend
from ...prompt import Prompt, VisualReference
from ...result import DetectionResult
from ...settings import DetectorSettings
from ..query_prediction import QueryPrediction
from .box_query_selector import OwlBoxQuerySelector
from .image_encoder import OwlImageEncoder
from .image_fitting import ImageFitting
from .text_encoder import OwlTextEncoder
from .tower_modules import OwlTowerModules
from .towers import OwlTowers


class OwlDetector(OpenVocabularyDetector):
    """
    Base of OWL-ViT and OWLv2 detectors, running their image and text graphs with any runtime.

    Text queries are embedded by the text graph; visual queries by the patch embeddings that represent their
    reference boxes (image-guided detection), averaged per query. Both kinds may be mixed in one prompt, even
    within one class. Text embeddings are cached per phrase and reference embeddings per reference. A patch scores
    a query as the OWL class head does, by the cosine similarity of their embeddings shifted and scaled per patch.

    Both versions share their heads and the ``OWL_VIT`` backend; subclasses load the model and processor of their
    version and set ``IMAGE_FITTING``, since OWLv2 pads images to a square before resizing them.
    """

    BACKEND: ClassVar[DetectorBackend] = DetectorBackend.OWL_VIT
    IMAGE_FITTING: ClassVar[ImageFitting]
    EPSILON: ClassVar[float] = 1e-6

    def __init__(self, settings: DetectorSettings, towers: OwlTowers | None = None) -> None:
        """
        Load the checkpoint with PyTorch, or take towers run by another runtime.

        Parameters
        ----------
        settings : DetectorSettings
            Checkpoint, batching, device, precision and thresholds.
        towers : OwlTowers | None
            Towers to run; None loads the checkpoint of ``settings`` and runs it with PyTorch on its device and
            precision.
        """
        super().__init__(settings)
        self._towers: OwlTowers = (
            self.load_modules(settings.checkpoint_loader()).to_towers(
                TorchRuntime(settings.execution.device, settings.execution.precision)
            )
            if towers is None
            else towers
        )
        self._query_embeddings: QueryEmbeddingStore = QueryEmbeddingStore(
            embed_texts=self._embed_texts, embed_references=self._embed_references
        )

    @classmethod
    def load_modules(cls, loader: TransformersLoader) -> OwlTowerModules:
        """
        Load the PyTorch modules of a checkpoint of this version.

        Parameters
        ----------
        loader : TransformersLoader
            Loader of the checkpoint.

        Returns
        -------
        OwlTowerModules
            Modules in float32 on the CPU.
        """
        model: OwlViTForObjectDetection | Owlv2ForObjectDetection = cls._load_model(loader)
        backbone: OwlViTModel | Owlv2Model = cls._backbone(model)
        return OwlTowerModules(
            processor=cls._load_processor(loader),
            image_encoder=OwlImageEncoder(model),
            text_encoder=OwlTextEncoder(backbone),
            text_token_limit=backbone.text_model.embeddings.position_embedding.num_embeddings,
        )

    @classmethod
    @abstractmethod
    def _load_processor(cls, loader: TransformersLoader) -> OwlViTProcessor | Owlv2Processor:
        """
        Load the processor of the checkpoint.

        Parameters
        ----------
        loader : TransformersLoader
            Loader of the checkpoint.

        Returns
        -------
        OwlViTProcessor | Owlv2Processor
            Loaded processor.
        """

    @classmethod
    @abstractmethod
    def _load_model(cls, loader: TransformersLoader) -> OwlViTForObjectDetection | Owlv2ForObjectDetection:
        """
        Load the detection model of the checkpoint.

        Parameters
        ----------
        loader : TransformersLoader
            Loader of the checkpoint.

        Returns
        -------
        OwlViTForObjectDetection | Owlv2ForObjectDetection
            Loaded model.
        """

    @staticmethod
    @abstractmethod
    def _backbone(model: OwlViTForObjectDetection | Owlv2ForObjectDetection) -> OwlViTModel | Owlv2Model:
        """
        CLIP backbone of a detection model, whose text tower embeds text queries.

        Parameters
        ----------
        model : OwlViTForObjectDetection | Owlv2ForObjectDetection
            Loaded detection model.

        Returns
        -------
        OwlViTModel | Owlv2Model
            Backbone of ``model``.
        """

    def _detect_mini_batch(self, images: Sequence[Image.Image], prompt: Prompt) -> list[DetectionResult]:
        patches: dict[str, torch.Tensor] = self._encode_images(images)
        logits: torch.Tensor = self._score(patches, self._query_embeddings.embed(prompt).float())
        prediction: QueryPrediction = QueryPrediction.from_probabilities(logits.sigmoid())
        image_sizes: list[ImageSize] = [ImageSize.from_image(image) for image in images]
        return self._postprocess(
            raw_detections=prediction.to_raw_detections(
                self.IMAGE_FITTING.boxes_to_image(patches["boxes"], image_sizes)
            ),
            prompt=prompt,
            image_sizes=image_sizes,
        )

    def _score(self, patches: Mapping[str, torch.Tensor], query_embeddings: torch.Tensor) -> torch.Tensor:
        """
        Score every patch against every query as the OWL class head does.

        Parameters
        ----------
        patches : Mapping[str, torch.Tensor]
            Outputs of the image graph, shapes (B, N, D) and (B, N, 1).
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
        limit: int = self._towers.text_token_limit
        encoding: BatchEncoding = self._towers.processor.tokenizer(
            list(text_queries), padding="max_length", max_length=limit, return_tensors="np"
        )
        token_count: int = int(np.asarray(encoding["input_ids"]).shape[1])
        if token_count > limit:
            raise ValueError(f"text queries must fit in {limit} tokens. got {token_count} tokens")
        embeddings: torch.Tensor = self._run(self._towers.text_encoder, encoding)["embeddings"]
        return list(embeddings)

    def _embed_references(self, references: Sequence[VisualReference]) -> list[torch.Tensor]:
        return [self._embed_reference(reference) for reference in references]

    def _embed_reference(self, reference: VisualReference) -> torch.Tensor:
        patches: dict[str, torch.Tensor] = self._encode_images([self._to_rgb(reference.image)])
        return OwlBoxQuerySelector.select(
            target_xyxy=self.IMAGE_FITTING.boxes_to_input(
                torch.from_numpy(reference.normalized_xyxy), ImageSize.from_image(reference.image)
            ),
            predicted_cxcywh=patches["boxes"][0],
            class_embeddings=patches["class_embeddings"][0],
        )

    def _encode_images(self, images: Sequence[Image.Image]) -> dict[str, torch.Tensor]:
        features: BatchFeature = self._towers.processor.image_processor(images=list(images), return_tensors="np")
        return self._run(self._towers.image_encoder, features)

    @staticmethod
    def _run(graph: ModelRuntime, features: Mapping[str, object]) -> dict[str, torch.Tensor]:
        """
        Run a graph on the arrays it declares out of a processor output.

        Parameters
        ----------
        graph : ModelRuntime
            Image or text graph.
        features : Mapping[str, object]
            Output of the image processor or tokenizer, as NumPy arrays.

        Returns
        -------
        dict[str, torch.Tensor]
            Every output of the graph in float32 on the CPU.
        """
        arrays: dict[str, Array] = {name: np.asarray(values) for name, values in features.items()}
        outputs: dict[str, Array] = graph.run(graph.select_inputs(arrays))
        return {name: torch.from_numpy(values.astype(np.float32)) for name, values in outputs.items()}
