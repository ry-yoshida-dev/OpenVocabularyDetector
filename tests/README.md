# tests

## Overview

Unit tests that run without downloading model weights; the OWL tests build tiny random OWL-ViT and OWLv2 checkpoints in [conftest.py](./conftest.py).

## Components

| Component | Description |
| --------- | ----------- |
| [test_prompt.py](./test_prompt.py) | Prompts with text, visual and mixed queries: validation, kinds, query-to-class mapping, visual references and equality. |
| [test_configuration.py](./test_configuration.py) | YAML presets matching the `DetectorSettings` schema with every ONNX Runtime option at its default, the presets allowing pickled weights, the checkpoint loader, backend capabilities and settings validation. |
| [test_detector.py](./test_detector.py) | Shared mini-batching, conversion of images to RGB, post-processing (threshold, NMS, sorting), merging of mixed queries per class, query kind and backend checks. |
| [test_package_import.py](./test_package_import.py) | Importing the package loads neither a backend library (`transformers` models, Ultralytics), ModelLoader, HuggingFaceAccount nor PyTorch or OpenCV. |
| [test_detection_result.py](./test_detection_result.py) | `DetectionResult` construction, filtering, sorting and NMS. |
| [test_grounding_caption.py](./test_grounding_caption.py) | Grounding DINO captions joined from text queries. |
| [test_tokenized_caption.py](./test_tokenized_caption.py) | Grounding DINO class-to-token mapping and per-class confidence. |
| [test_visual_query.py](./test_visual_query.py) | Reference box embedding selection (OWL-ViT and OWLv2). |
| [test_image_fitting.py](./test_image_fitting.py) | OWL box mapping between the model input and images, stretched (v1) or padded to a square (v2). |
| [test_architecture_selection.py](./test_architecture_selection.py) | Grounding DINO variant and OWL version chosen from the checkpoint `model_type`. |
| [test_separate_box_heads.py](./test_separate_box_heads.py) | MM-Grounding-DINO per-layer box heads kept or shared after loading, following the checkpoint. |
| [test_omdet_prompt_encoding.py](./test_omdet_prompt_encoding.py) | OmDet-Turbo prompt encoding validation and reuse. |
| [test_florence2_location_parser.py](./test_florence2_location_parser.py) | Florence-2 location tokens and polygons read into boxes. |
| [test_florence2_task_text.py](./test_florence2_task_text.py) | `TaskText`: image tokens, special tokens and task input. |
| [test_owl_detector.py](./test_owl_detector.py) | OWL-ViT and OWLv2 text queries scoring as the `transformers` detection models, visual queries averaging their references and mixing with text, and pickled weights refused unless allowed. |
| [test_owl_export.py](./test_owl_export.py) | ONNX and Triton exports of both versions: files, manifest, detections matching PyTorch with ONNX Runtime and with `InProcessTritonServer` over HTTP and gRPC, serving options, runtime and backend mismatches, rejected exports and settings. |
| [test_query_embedding_store.py](./test_query_embedding_store.py) | Query embeddings cached per text query and per visual reference, averaging of the references of a visual query, mixed query order, and release of unused references. |
