import subprocess
import sys

LAZY_MODULES: tuple[str, ...] = (
    "torch",
    "cv2",
    "transformers",
    "ultralytics",
    "timm",
    "open_vocabulary_detector.backends.grounding_dino",
    "open_vocabulary_detector.backends.owl_vit",
    "open_vocabulary_detector.backends.omdet_turbo",
    "open_vocabulary_detector.backends.florence2",
    "open_vocabulary_detector.export",
    "open_vocabulary_detector.backends.transformers_checkpoint_loader",
)


def test_package_import_loads_no_backend_and_no_image_library() -> None:
    script: str = (
        "import sys\n"
        + "import open_vocabulary_detector\n"
        + f"print(','.join(name for name in {LAZY_MODULES!r} if name in sys.modules))\n"
    )
    completed: subprocess.CompletedProcess[str] = subprocess.run(
        [sys.executable, "-c", script], capture_output=True, text=True, check=True
    )
    assert completed.stdout.strip() == ""
