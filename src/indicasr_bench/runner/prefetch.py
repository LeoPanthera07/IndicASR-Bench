"""Bounded prefetch pipeline: overlap audio I/O with (serial) inference.

Model inference on Apple Silicon is one GPU queue — parallelizing it buys
nothing and risks memory blowups on 16GB. What IS worth overlapping is the
producer side: streaming download + decode + resample of the NEXT clips
while the GPU transcribes the current one. `prefetch()` runs the source
iterator on a background thread into a bounded queue (backpressure keeps at
most `depth` preprocessed clips in memory).
"""

from __future__ import annotations

import queue
import threading
from collections.abc import Iterable, Iterator
from typing import TypeVar

T = TypeVar("T")

_SENTINEL = object()


def prefetch(source: Iterable[T], depth: int = 4) -> Iterator[T]:
    """Iterate `source` on a background thread, `depth` items ahead."""
    q: queue.Queue = queue.Queue(maxsize=depth)
    error: list[BaseException] = []

    def worker() -> None:
        try:
            for item in source:
                q.put(item)
        except BaseException as e:  # re-raised on the consumer side
            error.append(e)
        finally:
            q.put(_SENTINEL)

    t = threading.Thread(target=worker, daemon=True, name="prefetch")
    t.start()
    while True:
        item = q.get()
        if item is _SENTINEL:
            break
        yield item
    t.join()
    if error:
        raise error[0]
