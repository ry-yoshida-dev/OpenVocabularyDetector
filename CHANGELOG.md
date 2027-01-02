# Changelog

All notable changes are recorded here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and versions follow
[Semantic Versioning](https://semver.org/); before 1.0.0, a minor version may break
the API.

## [Unreleased]

## [0.5.1] - 2026-12-29

### Fixed

- `DetectionResult.non_maximum_suppression` failed on confidences in `float16` or `float32`, since 0.5.0.
- Detectors of OmDet-Turbo, and those of YOLO-World and YOLOE before their first detection, could not be copied with
  `copy.deepcopy` or pickled, since 0.5.0.
- Grounding DINO gave other detections since 0.5.0 for images about 28 to 40 times as long as wide, which were padded
  although the model takes them as they are.
- `Prompt.from_class_names` takes generators and other iterables again, which 0.5.0 refused.
- `detect_images` reads each image of a sequence that loads them on access once again; 0.5.0 read them twice. Grounding
  DINO, YOLO-World and YOLOE still read them twice, since they need every size to form mini-batches.

## [0.5.0] - 2026-12-29

### Changed

- Needs DictConfigHandler 0.3.1, ImageContainer 0.5.1, ImageTools 0.3.0, InferenceEngine 0.8.0, ModelDownloader 0.6.0 and ModelLoader 0.2.0.
- The presets list `fixed_batch_size` of the Core ML settings.
- **Breaking:** inputs that gave wrong detections without a message now raise.

  | Input | Before | After |
  | ----- | ------ | ----- |
  | `Prompt.from_class_names(("a", "b", "a", "c"))` | the repeated name was dropped, shifting the class ids after it | `ValueError` |
  | `Prompt.from_class_names("dog")`, `Prompt.from_texts({"car": "suv"})` | one query per character | `TypeError` |
  | `VisualReference` with a NaN box or a box without area | embedded an arbitrary patch | `ValueError` |
  | `DetectionResult` with a confidence that is NaN or outside `[0, 1]` | accepted | `ValueError` |
  | A `transformers` model predicting NaN, such as after an overflow in `float16` | an image without detections | `FloatingPointError` |
  | A checkpoint folder or export without its tokenizer vocabulary, such as one copied in part | every phrase was read as the same unknown token | `FileNotFoundError` |
  | `DetectionResult` with a box coordinate that is NaN | dropped by `from_xyxy` and `from_normalized_cxcywh`, kept by the constructor | `ValueError` |
  | `DetectionResult.from_xyxy` with boxes of another shape than (N, 4), such as (4, N) | read as other boxes when the number of values was the same | `ValueError` |
  | `DetectionResult.select` and `Prompt.class_ids_of` with a negative index | counted from the end | `IndexError` |

- `VisualReference` copies its image and boxes, and `DetectionResult.xyxy`, `VisualReference.xyxy` and the boxes of the
  `Detection`s of a result are copies.
- The `ultralytics` extra needs Ultralytics 8.4.163.
- OmDet-Turbo embeds every text of a prompt once, instead of once per image of the first mini-batch, and for every
  mini-batch when a prompt has more than 100 queries.
- Florence-2 encodes the images once per mini-batch instead of once per query; boxes are unchanged.
- `DetectionResult.non_maximum_suppression` runs in `torchvision` instead of on an N x N matrix of overlaps; it keeps the
  same boxes.

### Fixed

- The detections of an image depended on the other images given with it for Grounding DINO, YOLO-World and YOLOE, since
  images of different sizes were padded to a common shape. Their mini-batches now hold images of one size, so they equal
  those of the image alone.
- YOLOE failed on a GPU when a prompt had both text and visual queries, whose embeddings were on different devices.
- YOLO-World and YOLOE run on the GPU of their placement, whose index was dropped.
- An image without pixels raises a `ValueError` before any image is processed, instead of an error of the image processor.
- YOLO-World and YOLOE returned boxes of the rotated image for images with an EXIF orientation, such as photos of phones,
  and embedded the wrong region of such reference images. Boxes refer to the pixels of the given image, as with every
  other backend.
- YOLOE kept the queries of the previous prompt when only their order or their reference images changed, and so reported
  wrong classes, with Ultralytics 8.4.80 and some later versions, which are no longer accepted.
- OmDet-Turbo, Grounding DINO, YOLO-World and YOLOE could give a thread the detections of the prompt of another thread
  using the same detector.
- A visual query changed when the caller edited its reference image or boxes before the first detection, and a result when
  the caller edited the box of one of its detections.
- Grounding DINO failed with `selected index k out of range` on very elongated images, and with an error about missing size
  keys on those over 2666 times as long as wide.
- A text query too long for its model is named by the error, before any image is encoded. OWL-ViT and OWLv2 raised
  `tuple index out of range` and OmDet-Turbo asked for truncation when a shorter query was given with it; Florence-2
  failed with `index out of range in self`, also for a query holding `<image>`.
- `examples/detect_directory.py` opened every image of the directory at once and failed with `Too many open files`.
- The hint shown without Ultralytics installs with `uv` from the index of these packages, since `pip` can take packages of
  the same names from PyPI, and names the CLIP that `uv` takes from GitHub only when it is named.

## [0.4.0] - 2026-12-28

Needs InferenceEngine 0.6.0.

### Changed

- **Breaking:** what was called an export manifest is named after what it holds, as in InferenceEngine. The JSON files
  are unchanged, so existing exports load.

  | Before | After |
  | ------ | ----- |
  | `DetectorExportManifest` | `ExportedDetectorModels` |
  | `export.manifest` | `export.models` |

## [0.3.0] - 2026-12-28

### Changed

- **Breaking:** detectors are loaded by a function, and the checkpoint loaders are with the backends.

  | Before | After |
  | ------ | ----- |
  | `DetectorLoader.load(settings, model_downloader)` | `load_detector(settings, model_downloader)` |
  | `export.DetectorExportLoader.load(settings, model_downloader)` | `export.load_exported_detector(settings, model_downloader)` |
  | `loading.CheckpointLoader` | `backends.checkpoint_loader.CheckpointLoader` |
  | `loading.TransformersCheckpointLoader` | `backends.transformers_checkpoint_loader.TransformersCheckpointLoader` |
  | `presets.DETECTOR_PRESETS` | `preset_loader.DETECTOR_PRESETS`, still importable from `open_vocabulary_detector` |

## [0.2.0] - 2026-12-28

Detections are unchanged, and directories exported before still load. Needs `inference-engine`, `license-kit` and
`model-downloader` 0.4.0.

### Added

- `DETECTOR_PRESETS`: the YAML presets by name, `DETECTOR_PRESETS.load("yoloe/26s")`.
- The 25 `transformers` checkpoints of the presets are pinned by commit and digest, with their license and training
  datasets, in `weights.py` of each backend.
- `OpenVocabularyDetector.license`: license of the weights. `DetectorLoader.load(settings, model_downloader)` and
  `DetectorExporter.export(..., model_downloader=...)` check a use policy before anything is downloaded.

### Changed

- **Breaking:** weights are named as in every model package, by `model_downloader.WeightsSettings`.

  | Before | After |
  | ------ | ----- |
  | `DetectorSettings(weights_path="...")` | `DetectorSettings(weights=WeightsSettings(name="..."))` |
  | preset key `detector.weights_path` | `detector.weights.name`, beside `license`, `revision` and `is_pickle_allowed` |
  | preset weights `google/owlv2-base-patch16` | `owlv2-base-patch16`; the repository id still finds the same pinned weights |
  | a checkpoint with pickled weights only | refused unless `weights.is_pickle_allowed` is true |

- **Breaking:** detectors take their loaded parts, and a loader builds them.

  | Before | After |
  | ------ | ----- |
  | `OwlDetector(settings)`, and those of the other backends | `DetectorLoader.load(settings)` |
  | `backends.checkpoint_config.CheckpointConfig` | `loading.TransformersCheckpointLoader` |
  | `detector.batch_size`, `detector.thresholds` | `detector.settings.execution.batch_size`, `detector.settings.thresholds` |

- **Breaking:** `open_vocabulary_detector.result` is `open_vocabulary_detector.results`.
- **Breaking:** settings are plain values, loaded by `DetectorLoader`, and how the model runs is a section of its own.

  | Before | After |
  | ------ | ----- |
  | `settings.build()` | `DetectorLoader.load(settings)` |
  | `DetectorSettings(device=..., precision=..., runtime=..., batch_size=...)`, and `onnx_runtime`, `triton_url`, `triton_protocol` | `DetectorSettings(execution=RuntimeSettings(device=..., ...))` |
  | preset keys `detector.device`, `detector.batch_size`, ... | `detector.execution.device`, `detector.execution.batch_size`, ... |
  | default `batch_size` of 8 | 16, that of `RuntimeSettings`; every preset keeps its own |
  | `from open_vocabulary_detector import Device, Precision, RuntimeKind, ...` | `from inference_engine import ...` |
  | `from open_vocabulary_detector import ImageSize`, also from its `result` | `from image_tools import ImageSize` |
  | `options.DetectorBackend`, `options.DetectionThresholds` | `backends.DetectorBackend`, `settings.DetectionThresholds`, both also importable from `open_vocabulary_detector` |

- **Breaking:** OWL-ViT and OWLv2 are exported by the steps of `inference_engine`.

  | Before | After |
  | ------ | ----- |
  | `DetectorOnnxExporter` | `DetectorExporter` |
  | `from open_vocabulary_detector.backends.owl_vit.export import ...` | `from open_vocabulary_detector.export import ...` |
  | `GraphExportSettings` | `inference_engine.OnnxExportSettings` |
  | `DetectorOnnxExporter.IMAGE_ENCODER_ROLE`, `.TEXT_ENCODER_ROLE` | `DetectorExportManifest.IMAGE_ENCODER`, `.TEXT_ENCODER` |

- **Breaking:** one detector class loads every architecture of its backend, chosen by the `model_type` of the checkpoint.

  | Before | After |
  | ------ | ----- |
  | `GroundingDetector`, `MMGroundingDinoDetector`, `GroundingDinoVariant` | `GroundingDinoDetector` |
  | `OwlViTDetector`, `Owlv2Detector`, `OwlVersion` | `OwlDetector` |
  | `ImageFitting.STRETCH`, `ImageFitting.PAD_TO_SQUARE` | `InputBoxMapper(is_padded_to_square=False)`, `InputBoxMapper(is_padded_to_square=True)` |

- Settings with runtime `onnx` or `triton` and a backend other than `owl_vit` are refused as such by a `ValueError`;
  before, the export directory was looked for first.

- **Breaking:** classes are named after what they do; what they compute is unchanged.

  | Before | After |
  | ------ | ----- |
  | `cache.QueryEmbeddingStore`, `cache.store` | `cache.QueryEmbedder`, `cache.query_embedder` |
  | `backends.florence2.TaskText`, `backends.florence2.task_text` | `backends.florence2.TaskTextWriter`, `backends.florence2.task_text_writer` |
  | `backends.owl_vit.ImageFitting`, `backends.owl_vit.image_fitting` | `backends.owl_vit.InputBoxMapper`, `backends.owl_vit.input_box_mapper` |
  | `runtime` of the PyTorch detectors, a `TorchRuntime` | `placement`, a `TorchDevicePlacement` |

- **Breaking:** `ImageSize` comes from `image-tools`, into which `image-size` was merged. Import it from `image_tools`.

### Removed

- **Breaking:** internal types that repeated or only wrapped others.

  | Before | After |
  | ------ | ----- |
  | `result.RawDetections`, `backends.query_prediction.QueryPrediction` | query probabilities and boxes given to `OpenVocabularyDetector._postprocess` |
  | `backends.grounding_dino.ActiveCaption` | `TokenizedCaption.caption` |
  | `backends.grounding_dino.CharacterSpan` | `(start, end)` in `GroundingCaption.query_spans` |
  | `TokenizedCaption.to(device)` | `TokenizedCaption.from_encoding(caption, encoding.to(device))` |
  | `backends.omdet_turbo.PromptEncoding` | nothing; `OmDetTurboDetector` keeps the tokens of its current prompt |
  | `backends.owl_vit.OwlTowers` | `processor`, `image_encoder`, `text_encoder` and `text_token_limit` of `OwlDetector` |
  | `backends.owl_vit.OwlTowerModules`, `OwlDetector.load_modules` | `OwlCheckpointLoader.load_parts(location)`, then `OwlImageEncoder(model)` and `OwlTextEncoder(model)` |
  | `OwlTextEncoder(backbone)` | `OwlTextEncoder(model)` |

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
