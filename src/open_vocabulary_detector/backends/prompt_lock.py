from threading import Lock
from types import TracebackType


class PromptLock:
    """
    Lock of a model that holds one prompt at a time. A copy of its detector gets a lock of its own.

    A plain ``Lock`` can be neither copied nor pickled, and so neither could the detector holding it.
    """

    def __init__(self) -> None:
        self._lock: Lock = Lock()

    def __enter__(self) -> None:
        self._lock.acquire()

    def __exit__(
        self, exception_type: type[BaseException] | None, exception: BaseException | None, trace: TracebackType | None
    ) -> None:
        self._lock.release()

    def __reduce__(self) -> tuple[type["PromptLock"], tuple[()]]:
        return type(self), ()
