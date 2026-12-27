from typing import ClassVar

import torch
from transformers import Owlv2ForObjectDetection, OwlViTForObjectDetection


class OwlImageEncoder(torch.nn.Module):
    """
    Image side of an OWL detection model as one module: a box per patch, and what scores it against any query.

    The class head of OWL scores a patch against a query by the cosine similarity of their embeddings, shifted and
    scaled per patch; the module returns the patch class embeddings and that shift and scale, so the queries stay out
    of the module and can change with every prompt. The class embeddings are unnormalized, as visual queries need.
    """

    INPUT_NAMES: ClassVar[tuple[str, ...]] = ("pixel_values",)
    OUTPUT_NAMES: ClassVar[tuple[str, ...]] = ("boxes", "class_embeddings", "logit_shift", "logit_scale")

    def __init__(self, model: OwlViTForObjectDetection | Owlv2ForObjectDetection) -> None:
        """
        Parameters
        ----------
        model : OwlViTForObjectDetection | Owlv2ForObjectDetection
            Loaded detection model.
        """
        super().__init__()
        self.model: OwlViTForObjectDetection | Owlv2ForObjectDetection = model

    def forward(self, pixel_values: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Embed the patches of a mini-batch and predict their boxes.

        Parameters
        ----------
        pixel_values : torch.Tensor
            Processed images, shape (B, 3, H, W).

        Returns
        -------
        tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]
            Normalized (cx, cy, w, h) box of every patch relative to the model input, shape (B, N, 4); class
            embeddings, shape (B, N, D); logit shift and logit scale, shape (B, N, 1).
        """
        feature_map: torch.Tensor = self.model.image_embedder(pixel_values=pixel_values)[0]
        batch_size, patch_rows, patch_columns, hidden_size = feature_map.shape
        patch_features: torch.Tensor = feature_map.reshape(batch_size, patch_rows * patch_columns, hidden_size)
        boxes: torch.Tensor = self.model.box_predictor(patch_features, feature_map)
        head = self.model.class_head
        class_embeddings: torch.Tensor = head.dense0(patch_features)
        logit_shift: torch.Tensor = head.logit_shift(patch_features)
        logit_scale: torch.Tensor = head.elu(head.logit_scale(patch_features)) + 1
        return boxes, class_embeddings, logit_shift, logit_scale
