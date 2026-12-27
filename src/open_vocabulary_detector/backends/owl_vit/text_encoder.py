from typing import ClassVar, cast

import torch
from transformers import Owlv2ForObjectDetection, Owlv2Model, OwlViTForObjectDetection, OwlViTModel
from transformers.modeling_outputs import BaseModelOutputWithPooling


class OwlTextEncoder(torch.nn.Module):
    """
    Text side of an OWL detection model as one module, embedding text queries as the class head expects.
    """

    INPUT_NAMES: ClassVar[tuple[str, ...]] = ("input_ids", "attention_mask")
    OUTPUT_NAMES: ClassVar[tuple[str, ...]] = ("embeddings",)

    def __init__(self, model: OwlViTForObjectDetection | Owlv2ForObjectDetection) -> None:
        """
        Parameters
        ----------
        model : OwlViTForObjectDetection | Owlv2ForObjectDetection
            Loaded detection model.
        """
        super().__init__()
        self.backbone: OwlViTModel | Owlv2Model = (
            model.owlvit if isinstance(model, OwlViTForObjectDetection) else model.owlv2
        )

    @property
    def token_limit(self) -> int:
        """
        Number of tokens the text tower reads, padding included.

        Returns
        -------
        int
            Number of text positions.
        """
        return self.backbone.text_model.embeddings.position_embedding.num_embeddings

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        """
        Embed tokenized text queries.

        Parameters
        ----------
        input_ids : torch.Tensor
            Token ids padded to the text positions, shape (Q, T).
        attention_mask : torch.Tensor
            1 for tokens and 0 for padding, shape (Q, T).

        Returns
        -------
        torch.Tensor
            Unnormalized query embeddings, shape (Q, D).

        Raises
        ------
        RuntimeError
            If the backbone returns no pooled output.
        """
        outputs: object = cast(
            object, self.backbone.get_text_features(input_ids=input_ids, attention_mask=attention_mask)
        )
        if not isinstance(outputs, BaseModelOutputWithPooling) or outputs.pooler_output is None:
            raise RuntimeError(f"unexpected text encoder output: {type(outputs)}")
        return outputs.pooler_output
