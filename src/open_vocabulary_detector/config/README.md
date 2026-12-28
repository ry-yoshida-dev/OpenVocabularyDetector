# config

## Overview

Ready-made YAML presets of every supported model, one folder per `DetectorBackend` value, named by model variant and size. Each preset's `detector` section maps onto the fields of [`DetectorSettings`](../settings/detector.py); its `execution` section is `inference_engine.RuntimeSettings`. Copy a preset into an application config to change the device, precision, thresholds or weights.

`weights` is `model_downloader.WeightsSettings`. The presets of the `transformers` backends name weights the package pins, which carry their own license, so their `license` stays `null`; those of YOLOE state the license Ultralytics publishes its weights under. YOLO-World states none, since the original repository of its weights could not be read in December 2026, so a use policy refuses it until you set one.

## Components

| Component | Presets |
| --------- | ------- |
| [grounding_dino/](./grounding_dino) | Grounding DINO `original_tiny`, `original_base`; MM-Grounding-DINO `mm_tiny_*`, `mm_base_*`, `mm_large_*`; LLMDet `llmdet_tiny`, `llmdet_base`, `llmdet_large` |
| [owl_vit/](./owl_vit) | OWL-ViT `v1_base_patch32`, `v1_base_patch16`, `v1_large_patch14`; OWLv2 `v2_base_patch16`, `v2_large_patch14` and their `_ensemble` weights |
| [omdet_turbo/](./omdet_turbo) | `swin_tiny` |
| [florence2/](./florence2) | `base`, `base_ft`, `large`, `large_ft` |
| [yolo_world/](./yolo_world) | YOLO-World v2 `s`, `m`, `l`, `x` |
| [yoloe/](./yoloe) | YOLOE text/visual-prompt `26n`-`26x`, `11s`-`11l`, `v8s`-`v8l` (no prompt-free `-pf` weights) |

## Examples

```python
DETECTOR_PRESETS.load("yoloe/26s")
```

```yaml
detector:
  backend: yoloe
  weights:
    name: yoloe-26s-seg.pt
    license: AGPL-3.0-only
    revision: null
    is_pickle_allowed: false
  thresholds:
    confidence_threshold: 0.25
    nms_iou_threshold: 0.7
  execution:
    device: auto
    precision: float32
    batch_size: 16
    runtime: pytorch
    onnx_runtime:
      accelerator: auto
      tensorrt:
        is_fp16_enabled: false
        is_bf16_enabled: false
        engine_cache_directory: null
        timing_cache_directory: null
        max_workspace_bytes: null
        builder_optimization_level: 3
      cuda:
        memory_limit_bytes: null
        arena_extend_strategy: next_power_of_two
        convolution_algorithm_search: exhaustive
        is_tf32_enabled: true
      coreml:
        compute_units: all
        model_format: ml_program
        specialization_strategy: default
        is_low_precision_gpu_accumulation_allowed: false
        model_cache_directory: null
        fixed_batch_size: null
    triton_url: localhost:8000
    triton_protocol: http
```
