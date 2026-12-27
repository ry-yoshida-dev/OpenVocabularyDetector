# Changelog

All notable changes are recorded here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and versions follow
[Semantic Versioning](https://semver.org/); before 1.0.0, a minor version may break
the API.

## [Unreleased]

### Added

- `OpenVocabularyDetector.detect_images(images, prompt, batch_size=...)`: the most images per forward pass, instead of
  `settings.execution.batch_size`.

### Changed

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
