# Changelog

All notable changes are recorded here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and versions follow
[Semantic Versioning](https://semver.org/); before 1.0.0, a minor version may break
the API.

## [Unreleased]

### Added

- `OpenVocabularyDetector.detect_images(images, prompt, batch_size=...)`: the most images per forward pass, instead of
  `settings.execution.batch_size`.
- `DetectorSettings.checkpoint_loader()`, the `TransformersLoader` of
  [ModelLoader](https://github.com/ry-yoshida-dev/ModelLoader) that reads the configuration, processor and weights of
  `weights_path`.
- `DetectorSettings.is_pickle_allowed`, false by default: whether a checkpoint without a safetensors file is read from
  its pickle. Every preset writes it, and `owl_vit/v1_base_patch16` and `owl_vit/v1_large_patch14`, whose repositories
  hold only a pickle, set it.

### Changed

- **Breaking:** weights are read only from safetensors unless `is_pickle_allowed` is set. For a Hub repository without
  them, `transformers` takes the conversion Hugging Face's bot has proposed, if it can be reached. The Ultralytics
  backends load their `.pt` files as before.
- The Hugging Face Hub is reached with the defaults of `HubSettings` of
  [HuggingFaceAccount](https://github.com/ry-yoshida-dev/HuggingFaceAccount). `HF_TOKEN`, `HUGGING_FACE_HUB_TOKEN`, the
  stored login, `HF_ENDPOINT`, `HF_HUB_CACHE` and `HF_HUB_OFFLINE` work as before, but:
  - `HF_HUB_DISABLE_IMPLICIT_TOKEN` no longer keeps the token from being sent, and tokens of `HF_OIDC_RESOURCE` and
    Google Colab secrets are no longer used;
  - a token variable with whitespace inside the token raises `ValueError`;
  - `~` in the `weights_path` of a local checkpoint is expanded.
- **Breaking:** `OwlVersion.of_checkpoint`, `GroundingDinoVariant.of_checkpoint` and `OwlDetector.load_modules` take a
  `TransformersLoader`, such as that of `DetectorSettings.checkpoint_loader()`, instead of the weights path.
- **Breaking:** how a detector runs is in a section of its own, `execution`, which is the `RuntimeSettings` of
  [InferenceEngine](https://github.com/ry-yoshida-dev/InferenceEngine) 0.4.0, also importable from the package:
  `device`, `precision`, `batch_size`, `runtime`, `onnx_runtime`, `triton_url` and `triton_protocol` move there, in YAML
  files and Hydra overrides too (`detector.device` is `detector.execution.device`). `DetectorSettings(device=...)` is
  `DetectorSettings(execution=RuntimeSettings(device=...))`. The presets keep their batch sizes; settings that give none
  run 16 images per forward pass instead of 8.
- **Breaking:** `DetectorOnnxExporter.export` takes the `OnnxExportSettings` of
  [InferenceEngine](https://github.com/ry-yoshida-dev/InferenceEngine) 0.3.0, the new name of `GraphExportSettings`,
  which is also importable from `open_vocabulary_detector` under the new name only. Exports made before still load.
- **Breaking:** `OwlTowers` built by hand takes a `ModelRuntime`, the new name of `GraphRuntime`.

### Removed

- **Breaking:** `open_vocabulary_detector.backends.checkpoint_config.CheckpointConfig`; use
  `DetectorSettings.checkpoint_loader().load_model_type()`.

## [0.1.0] - 2026-12-27

### Added

- `GraphExportSettings` of `inference_engine`, also importable from `open_vocabulary_detector`: the runtime, opset, and
  Triton names and serving options of an export, for `DetectorOnnxExporter.export`.
- `Prompt.check_kinds(supported_kinds, model_name)`: refuses a prompt with queries a model does not accept.
- `TaskText` in `backends.florence2`: writes the text Florence-2 reads for a task, also for OpenVocabularySegmentation.

### Changed

- **Breaking:** exports are written by the exporter instead of the settings, for ONNX Runtime and Triton alike. The
  exporter sits with the only backend it exports, in `backends.owl_vit.export` instead of `exports`. Directories exported
  before still load.

  | Before | After |
  | ------ | ----- |
  | `from open_vocabulary_detector.exports import ...` | `from open_vocabulary_detector.backends.owl_vit.export import ...` |
  | `settings.export_onnx(directory)` | `DetectorOnnxExporter().export(settings, directory)` |
  | `settings.export_triton(directory, prefix, config)` | `DetectorOnnxExporter().export(settings, directory, GraphExportSettings(runtime=RuntimeKind.TRITON, triton_model_name_prefix=prefix, triton_model=config))` |
  | `DetectorOnnxExporter().export_triton(settings, directory, prefix, config)` | as above |
  | `DetectorOnnxExporter(exporter=OnnxExporter(opset_version=n))` | `GraphExportSettings(opset_version=n)` given to `export` |
  | `DetectorOnnxExporter.BATCH_AXIS` | `inference_engine.GraphExporter.BATCH_AXIS` |

- **Breaking:** modules are named after what they hold. Names imported from a sub-package, such as
  `from open_vocabulary_detector.backends.owl_vit import OwlDetector`, stay where they were; only imports of the modules
  themselves change.

  | Before | After |
  | ------ | ----- |
  | `backends.{grounding_dino,owl_vit,ultralytics}.core` | `backends.{grounding_dino,owl_vit,ultralytics}.detector` |
  | `backends.{grounding_dino,owl_vit,ultralytics}.detector` (folder) | `backends.{grounding_dino,owl_vit,ultralytics}.detectors` |
  | `cache.core` | `cache.per_key` |
  | `prompt.core` | `prompt.class_queries` |
  | `prompt.queries.core` | `prompt.queries.union` |
  | `result.detection_result` | `result.per_image` |

- **Breaking:** `ImageSize` is that of the `image-size` package, still importable from `open_vocabulary_detector` and its
  `result`; `result.image_size` is gone.
- Images are converted to RGB by `image_container`: transparent pixels are composited over white, and single-channel
  images of more than 8 bits are stretched from their lowest to their highest value. Before, transparency was dropped and
  high values were clipped.
- An invalid Triton model name is reported after the checkpoint is loaded, no longer before.
- `import open_vocabulary_detector` loads neither PyTorch nor OpenCV.
- Requires `inference-engine>=0.2.0`, `geometry>=0.3.0`, `image-container>=0.4.0` and `image-size>=0.1.0`.

### Removed

- **Breaking:** `DetectorSettings.export_onnx` and `DetectorSettings.export_triton`, replaced as above.
