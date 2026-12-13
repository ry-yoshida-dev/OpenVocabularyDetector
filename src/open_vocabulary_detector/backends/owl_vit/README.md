# owl_vit

## Overview

OWL-ViT and OWLv2 through `transformers` (`DetectorBackend.OWL_VIT`), with text and visual queries, also mixed. The checkpoint's `model_type` selects the version. The image and text sides are separate graphs run by any `GraphRuntime`, so PyTorch, ONNX Runtime and Triton share the scoring.

## Components

| Component | Description |
| --------- | ----------- |
| [core.py](./core.py) | `OwlDetector`, the shared base of both versions, scoring patches against queries on the outputs of the towers. |
| [image_encoder.py](./image_encoder.py) | `OwlImageEncoder`, the image graph: boxes, class embeddings and logit shift and scale of every patch. |
| [text_encoder.py](./text_encoder.py) | `OwlTextEncoder`, the text graph: query embeddings. |
| [towers.py](./towers.py) | `OwlTowers`, the processor and the image and text graphs a detector runs. |
| [tower_modules.py](./tower_modules.py) | `OwlTowerModules`, the PyTorch modules of a checkpoint, run with PyTorch or exported. |
| [detector/](./detector/README.md) | `OwlViTDetector` (v1) and `Owlv2Detector` (v2). |
| [image_fitting.py](./image_fitting.py) | `ImageFitting`, how an image fits the model input. |
| [version.py](./version.py) | `OwlVersion`, the version of a checkpoint. |
| [box_query_selector.py](./box_query_selector.py) | `OwlBoxQuerySelector`, which picks the embedding representing a reference box. |
