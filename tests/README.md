# tests

## Overview

Unit tests that run without downloading model weights; [conftest.py](./conftest.py) builds tiny random checkpoints of Grounding DINO, MM-Grounding-DINO, OWL-ViT, OWLv2, OmDet-Turbo and Florence-2, and the Ultralytics tests a random YOLOE.

## Components

| Component | Description |
| --------- | ----------- |
| [test_prompt.py](./test_prompt.py) | Prompts with text, visual and mixed queries: validation, kinds, query-to-class mapping, visual references and equality. |
| [test_configuration.py](./test_configuration.py) | YAML presets building `DetectorSettings` with every option written out, backend capabilities, settings validation and refused runtimes. |
| [test_detector.py](./test_detector.py) | Shared mini-batching, by image size where a backend pads, refused empty images, conversion of images to RGB, post-processing (threshold, NMS, sorting), refused NaN predictions, merging of mixed queries per class, query kind and backend checks. |
| [test_package_import.py](./test_package_import.py) | Importing the package loads neither a backend library (`transformers` models, Ultralytics) nor PyTorch or OpenCV. |
| [test_detection_result.py](./test_detection_result.py) | `DetectionResult` construction, filtering, sorting and NMS, copies of its boxes, and refused boxes and indices. |
| [test_grounding_caption.py](./test_grounding_caption.py) | Grounding DINO captions joined from text queries. |
| [test_tokenized_caption.py](./test_tokenized_caption.py) | Grounding DINO class-to-token mapping and per-class confidence. |
| [test_grounding_dino_detector.py](./test_grounding_dino_detector.py) | Grounding DINO detections of images of mixed sizes matching the `transformers` model run on each, very elongated images, and queries without tokens named. |
| [test_visual_query.py](./test_visual_query.py) | Reference box embedding selection (OWL-ViT and OWLv2). |
| [test_input_box_mapper.py](./test_input_box_mapper.py) | OWL box mapping between the model input and images, stretched (v1) or padded to a square (v2). |
| [test_architecture_selection.py](./test_architecture_selection.py) | Grounding DINO model classes chosen from the checkpoint `model_type`, and refused architectures, pickles and folders without a vocabulary. |
| [test_licensing.py](./test_licensing.py) | Pinned checkpoints of the presets, licenses of detectors and exports, and uses refused before any download. |
| [test_separate_box_heads.py](./test_separate_box_heads.py) | MM-Grounding-DINO per-layer box heads kept or shared after loading, following the checkpoint. |
| [test_omdet_detector.py](./test_omdet_detector.py) | OmDet-Turbo detections matching the `transformers` model while prompts change, texts embedded once, rejected long queries, and threads sharing a detector. |
| [test_florence2_detector.py](./test_florence2_detector.py) | Florence-2 boxes of every query matching generation through the `transformers` processor, images encoded once for every query, and unreadable queries refused before that. |
| [test_florence2_location_parser.py](./test_florence2_location_parser.py) | Florence-2 location tokens and polygons read into boxes. |
| [test_florence2_task_text_writer.py](./test_florence2_task_text_writer.py) | `TaskTextWriter`: image tokens, special tokens and task input. |
| [test_ultralytics_detector.py](./test_ultralytics_detector.py) | YOLOE boxes and references of images with an EXIF orientation, the queries of changing and mixed prompts, detections independent of the other images, settings and pixels given to the model, threads sharing a detector, the detector of each backend, and the GPU models run on; skipped without Ultralytics. |
| [test_owl_detector.py](./test_owl_detector.py) | OWL-ViT and OWLv2 text queries scoring as the `transformers` detection models, boxes of images that are not square, visual queries scoring as image-guided detection, averaging their references and mixing with text, and too long queries refused first. |
| [test_owl_export.py](./test_owl_export.py) | ONNX and Triton exports of both versions: files, record, detections matching PyTorch with ONNX Runtime and with `InProcessTritonServer` over HTTP and gRPC, serving options, runtime mismatches, an export without its vocabulary and rejected exports. |
| [test_query_embedder.py](./test_query_embedder.py) | Query embeddings cached per text query and per visual reference, averaging of the references of a visual query, mixed query order, and release of unused references. |
