from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import ClassVar, override

import torch
from image_tools import ImageSize
from inference_engine import TorchDevicePlacement
from PIL import Image
from transformers import BatchEncoding, OmDetTurboForObjectDetection, OmDetTurboProcessor, TensorType

from ...detector import OpenVocabularyDetector
from ...prompt import Prompt
from ...results import DetectionResult
from ..backend import DetectorBackend
from ..clip_text_tokenizer import ClipTextTokenizer
from ..prompt_lock import PromptLock


@dataclass(eq=False, kw_only=True)
class OmDetTurboDetector(OpenVocabularyDetector):
    """
    OmDet-Turbo detector backed by ``transformers.OmDetTurboForObjectDetection``.

    Every text query is encoded as one class, and the prompt as the task sentence ``"Detect car, suv, person."``.
    Both are tokenized and embedded once per prompt and reused while the same prompt is detected, from the cache of
    text embeddings the model holds. Each predicted box takes its most probable query.
    Queries and the task are padded to ``TEXT_TOKEN_LIMIT`` CLIP tokens, like the ``transformers`` processor; a
    longer query is rejected, while a longer task is truncated.

    Attributes
    ----------
    processor : OmDetTurboProcessor
        Processor of the checkpoint.
    model : OmDetTurboForObjectDetection
        Model of the checkpoint, prepared by ``placement``.
    placement : TorchDevicePlacement
        Device and precision of the model.
    """

    BACKEND: ClassVar[DetectorBackend] = DetectorBackend.OMDET_TURBO
    TEXT_TOKEN_LIMIT: ClassVar[int] = 77

    processor: OmDetTurboProcessor
    model: OmDetTurboForObjectDetection
    placement: TorchDevicePlacement
    _active_prompt: Prompt | None = field(default=None, init=False, repr=False)
    _class_tokens: BatchEncoding = field(default_factory=BatchEncoding, init=False, repr=False)
    _task_tokens: BatchEncoding = field(default_factory=BatchEncoding, init=False, repr=False)
    _prompt_lock: PromptLock = field(default_factory=PromptLock, init=False, repr=False)

    def _activate(self, prompt: Prompt) -> None:
        if self._active_prompt != prompt:
            self._active_prompt = None  # stays unset if embedding fails, as the tokens below are replaced before it
            query_texts: tuple[str, ...] = prompt.query_texts
            self._class_tokens = (
                ClipTextTokenizer(self.processor.tokenizer, self.TEXT_TOKEN_LIMIT)
                .tokenize(query_texts, TensorType.PYTORCH)
                .to(self.placement.device)
            )
            self._task_tokens = self.processor.tokenizer(
                [f"Detect {', '.join(query_texts)}."],
                padding="max_length",
                truncation=True,
                max_length=self.TEXT_TOKEN_LIMIT,
                return_tensors="pt",
            ).to(self.placement.device)
            self._embed_texts()
            self._active_prompt = prompt

    def _embed_texts(self) -> None:
        """
        Fill the cache of the model with the active queries and task.

        A forward pass embeds texts missing from the cache once for every image of the mini-batch, and every time when
        there are more queries than the cache holds.
        """
        self.model.language_cache_class.capacity = max(
            self.model.language_cache_class.capacity, len(self._class_tokens["input_ids"])
        )
        with torch.inference_mode():
            self.model.get_cached_class_embeddings(
                self._class_tokens["input_ids"], self._class_tokens["attention_mask"]
            )
            self.model.get_cached_task_embeddings(self._task_tokens["input_ids"], self._task_tokens["attention_mask"])

    @override
    def _detect_mini_batch(self, images: Sequence[Image.Image], prompt: Prompt) -> list[DetectionResult]:
        with self._prompt_lock:
            self._activate(prompt)
            return self._detect_active_prompt(images, prompt)

    def _detect_active_prompt(self, images: Sequence[Image.Image], prompt: Prompt) -> list[DetectionResult]:
        image_inputs: BatchEncoding = self.processor.image_processor(images=list(images), return_tensors="pt")
        batch_size: int = len(images)
        query_count: int = len(prompt.queries)
        with torch.inference_mode():
            outputs = self.model(
                pixel_values=self.placement.to_model_input(image_inputs["pixel_values"]),
                classes_input_ids=self._class_tokens["input_ids"].repeat(batch_size, 1),
                classes_attention_mask=self._class_tokens["attention_mask"].repeat(batch_size, 1),
                tasks_input_ids=self._task_tokens["input_ids"].expand(batch_size, -1),
                tasks_attention_mask=self._task_tokens["attention_mask"].expand(batch_size, -1),
                classes_structure=torch.full(
                    (batch_size,), query_count, dtype=torch.long, device=self.placement.device
                ),
            )
        return self._postprocess(
            query_probabilities=outputs.decoder_class_logits[..., :query_count].float().sigmoid(),
            normalized_cxcywh=outputs.decoder_coord_logits,
            prompt=prompt,
            image_sizes=[ImageSize.from_image(image) for image in images],
        )
