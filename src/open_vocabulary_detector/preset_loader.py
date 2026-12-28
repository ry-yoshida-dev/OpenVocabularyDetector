"""Loading of the packaged presets, each naming weights with the settings they run with."""

from dictconfig_handler import PresetCatalog

from .settings import DetectorSettings

DETECTOR_PRESETS: PresetCatalog[DetectorSettings] = PresetCatalog(
    DetectorSettings, package="open_vocabulary_detector", section="detector"
)
"""
The YAML presets under ``config``, by ``<backend>/<name>``.

``DetectorLoader.load(DETECTOR_PRESETS.load("yoloe/26s"))`` is the shortest way to a detector, and ``load_file`` reads
an edited copy of a preset.
"""
