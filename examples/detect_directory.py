"""
Detect a fixed set of classes in every image of a directory.

Usage
-----
python examples/detect_directory.py IMAGE_DIR --backend yoloe --weights yoloe-26s-seg.pt --classes person bus

A class written as ``name:query,query`` (e.g. ``car:car,suv,taxi``) is queried by each phrase and reported as ``name``.
A class given in several arguments collects the queries of every one. ``--runtime onnx`` or ``--runtime triton`` runs
an export directory (``--weights``) written for that runtime by
``open_vocabulary_detector.export.DetectorExporter``.
"""

import argparse
from pathlib import Path

from inference_engine import (
    Device,
    OnnxAccelerator,
    OnnxRuntimeOptions,
    Precision,
    RuntimeKind,
    RuntimeSettings,
    TensorRTOptions,
    TritonProtocol,
)
from license_kit import License
from model_downloader import WeightsSettings
from PIL import Image

from open_vocabulary_detector import (
    DetectionResult,
    DetectionThresholds,
    DetectorBackend,
    DetectorSettings,
    OpenVocabularyDetector,
    Prompt,
    PromptQuery,
    TextQuery,
    VisualQuery,
    load_detector,
)

IMAGE_SUFFIXES: frozenset[str] = frozenset({".jpg", ".jpeg", ".png", ".bmp", ".webp"})
CLASS_QUERY_SEPARATOR: str = ":"
QUERY_SEPARATOR: str = ","


def parse_prompt(class_arguments: list[str]) -> Prompt:
    """
    Build a text prompt from ``name`` or ``name:query,query`` arguments.

    A class given more than once collects the phrases of every argument, e.g. ``car:car,suv car:van``.

    Parameters
    ----------
    class_arguments : list[str]
        Command-line class arguments.

    Returns
    -------
    Prompt
        Classes named ``name``, each queried by its listed phrases or by its name.
    """
    class_texts: dict[str, list[str]] = {}
    for argument in class_arguments:
        class_name, _, phrases = argument.partition(CLASS_QUERY_SEPARATOR)
        stripped_name: str = class_name.strip()
        class_phrases: list[str] = phrases.split(QUERY_SEPARATOR) if phrases else [stripped_name]
        class_texts.setdefault(stripped_name, []).extend(class_phrases)
    return Prompt.from_texts(class_texts)


def describe_query(query: PromptQuery) -> str:
    """
    Short label of the query that matched a detection.

    Parameters
    ----------
    query : PromptQuery
        Matched query.

    Returns
    -------
    str
        The phrase of a text query, or the reference count of a visual query.
    """
    match query:
        case TextQuery(text=text):
            return text
        case VisualQuery(references=references):
            return f"<{len(references)} reference images>"


def read_image(path: Path) -> Image.Image:
    """
    Read an image completely and close its file.

    Parameters
    ----------
    path : Path
        Image file.

    Returns
    -------
    Image.Image
        Decoded image.
    """
    with Image.open(path) as image:
        image.load()
        return image


def print_result(path: Path, result: DetectionResult) -> None:
    """
    Print the detections of one image.

    Parameters
    ----------
    path : Path
        Image file the detections are for.
    result : DetectionResult
        Detections of the image.
    """
    print(f"{path.name}: {len(result)} detections")
    for detection in result:
        print(
            f"  {detection.class_name:20s} {describe_query(detection.matched_query):20s} {detection.confidence:.3f} "
            + f"{detection.box.value.round(1).tolist()}"
        )


def main() -> None:
    """
    Parse arguments, run detection and print the detections of each image.
    """
    parser: argparse.ArgumentParser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image_directory", type=Path)
    parser.add_argument("--backend", type=DetectorBackend, choices=list(DetectorBackend), required=True)
    parser.add_argument("--weights", required=True)
    parser.add_argument(
        "--license",
        type=License,
        default=None,
        help="SPDX identifier of the license of weights the package does not pin",
    )
    parser.add_argument("--classes", nargs="+", required=True)
    parser.add_argument("--confidence-threshold", type=float, default=0.25)
    parser.add_argument("--nms-iou-threshold", type=float, default=None)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--device", type=Device, choices=list(Device), default=Device.AUTO)
    parser.add_argument("--precision", type=Precision, choices=list(Precision), default=Precision.FLOAT32)
    parser.add_argument("--runtime", type=RuntimeKind, choices=list(RuntimeKind), default=RuntimeKind.PYTORCH)
    parser.add_argument(
        "--onnx-accelerator",
        type=OnnxAccelerator,
        choices=list(OnnxAccelerator),
        default=OnnxAccelerator.AUTO,
        help="ONNX Runtime accelerator, which must suit --device; auto follows the device",
    )
    parser.add_argument(
        "--tensorrt-fp16", action="store_true", help="let TensorRT run layers in float16 (--onnx-accelerator tensorrt)"
    )
    parser.add_argument(
        "--tensorrt-engine-cache", type=Path, default=None, help="directory to save and reuse TensorRT engines in"
    )
    parser.add_argument("--triton-url", default="localhost:8000", help="host:port of the Triton server")
    parser.add_argument(
        "--triton-protocol", type=TritonProtocol, choices=list(TritonProtocol), default=TritonProtocol.HTTP
    )
    arguments: argparse.Namespace = parser.parse_args()

    image_directory: Path = arguments.image_directory
    image_paths: list[Path] = sorted(
        path for path in image_directory.iterdir() if path.suffix.lower() in IMAGE_SUFFIXES
    )
    if not image_paths:
        raise FileNotFoundError(f"no images found in {image_directory}")

    settings: DetectorSettings = DetectorSettings(
        backend=arguments.backend,
        weights=WeightsSettings(name=arguments.weights, license=arguments.license),
        thresholds=DetectionThresholds(
            confidence_threshold=arguments.confidence_threshold, nms_iou_threshold=arguments.nms_iou_threshold
        ),
        execution=RuntimeSettings(
            batch_size=arguments.batch_size,
            device=arguments.device,
            precision=arguments.precision,
            runtime=arguments.runtime,
            onnx_runtime=OnnxRuntimeOptions(
                accelerator=arguments.onnx_accelerator,
                tensorrt=TensorRTOptions(
                    is_fp16_enabled=arguments.tensorrt_fp16,
                    engine_cache_directory=None
                    if arguments.tensorrt_engine_cache is None
                    else str(arguments.tensorrt_engine_cache),
                ),
            ),
            triton_url=arguments.triton_url,
            triton_protocol=arguments.triton_protocol,
        ),
    )
    prompt: Prompt = parse_prompt(arguments.classes)
    detector: OpenVocabularyDetector = load_detector(settings)

    # One mini-batch at a time, as a directory may hold more images than fit in memory or than files can be open.
    for start in range(0, len(image_paths), arguments.batch_size):
        batch_paths: list[Path] = image_paths[start : start + arguments.batch_size]
        results: list[DetectionResult] = detector.detect_images([read_image(path) for path in batch_paths], prompt)
        for path, result in zip(batch_paths, results, strict=True):
            print_result(path, result)


if __name__ == "__main__":
    main()
