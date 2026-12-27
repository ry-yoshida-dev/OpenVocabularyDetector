"""
Concrete detectors, imported from their sub-packages so that loading one backend does not load the others.
"""

from .backend import DetectorBackend

__all__ = ["DetectorBackend"]
