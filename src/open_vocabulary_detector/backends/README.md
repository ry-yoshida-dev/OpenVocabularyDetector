# backends

## Overview

Concrete `OpenVocabularyDetector` implementations, one sub-package per `DetectorBackend`. `DetectorBackend.checkpoint_loader` imports only the sub-package of the requested backend, so importing `open_vocabulary_detector` loads neither `transformers` models nor Ultralytics.

Each backend implements `CheckpointLoader` in its `checkpoint_loader.py`, next to `weights.py`, the `model_downloader.ModelCatalog` of the checkpoints it pins with their license. The use policy of the `ModelDownloader` is checked before anything is downloaded.

## Components

| Component | Description |
| --------- | ----------- |
| [backend.py](./backend.py) | `DetectorBackend`: detector family, what loads it and the query kinds it supports. |
| [checkpoint_loader.py](./checkpoint_loader.py) | `CheckpointLoader`, what every backend implements to turn a checkpoint into its detector. |
| [transformers_checkpoint_loader.py](./transformers_checkpoint_loader.py) | `TransformersCheckpointLoader`, the shared steps for checkpoints of Hugging Face `transformers`. |
| [clip_text_tokenizer.py](./clip_text_tokenizer.py) | `ClipTextTokenizer`, the text queries of the CLIP text encoders of OWL-ViT, OWLv2 and OmDet-Turbo. |
| [prompt_lock.py](./prompt_lock.py) | `PromptLock`, which the detectors whose model holds one prompt at a time run their mini-batches under. |
| [grounding_dino/](./grounding_dino/README.md) | Grounding DINO and MM-Grounding-DINO (also LLMDet); text queries. |
| [owl_vit/](./owl_vit/README.md) | OWL-ViT and OWLv2; text and visual queries, also mixed. |
| [omdet_turbo/](./omdet_turbo/README.md) | OmDet-Turbo; text queries. |
| [florence2/](./florence2/README.md) | Florence-2 open-vocabulary detection; text queries, no scores. |
| [ultralytics/](./ultralytics/README.md) | YOLO-World (text queries) and YOLOE (text and visual queries, also mixed). |
