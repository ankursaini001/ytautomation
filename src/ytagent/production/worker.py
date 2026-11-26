"""Render Shorts in parallel worker processes (``YTAGENT_RENDER_WORKERS`` > 1).

Each worker renders, runs QA and hashes keyframes for one slot (:func:`ytagent.production.pipeline.render_slot`);
the database is only touched by the parent process. Workers are started with ``spawn`` (the only start method on
Windows, and safe with Skia / FFmpeg pipes elsewhere). A worker failure comes back as an error string for that
slot, never as an exception, so the other slots are unaffected.
"""

from __future__ import annotations

import logging
import multiprocessing
import traceback
from collections.abc import Callable, Sequence
from concurrent.futures import ProcessPoolExecutor
from typing import Any

from ytagent.production.pipeline import RenderJob, SlotRender

log = logging.getLogger(__name__)

__all__ = ["render_in_worker", "render_many"]


def render_in_worker(job: RenderJob) -> SlotRender | str:
    """Worker entry point: build the voice in this process, render, and return data or an error string."""
    from ytagent.production import pipeline

    try:
        voice = pipeline.get_voice_provider(job.settings) if job.voice else None
        return pipeline.render_slot(job, voice)
    except Exception as exc:  # noqa: BLE001 - reported per slot
        return f"{type(exc).__name__}: {exc}\n{traceback.format_exc(limit=6)}"


def render_many(jobs: Sequence[Any], workers: int,
                fn: Callable[[Any], Any] = render_in_worker) -> list[Any]:
    """Run ``fn(job)`` for every job in up to ``workers`` spawned processes; results keep the job order.

    ``fn`` must be a module-level (picklable) function. A crashed worker process becomes an error string.
    """
    if not jobs:
        return []
    ctx = multiprocessing.get_context("spawn")
    results: list[Any] = []
    with ProcessPoolExecutor(max_workers=max(1, min(workers, len(jobs))), mp_context=ctx) as pool:
        futures = [pool.submit(fn, job) for job in jobs]
        for fut in futures:
            try:
                results.append(fut.result())
            except Exception as exc:  # noqa: BLE001 - BrokenProcessPool, pickling errors ...
                log.exception("render worker failed")
                results.append(f"worker failed: {type(exc).__name__}: {exc}")
    return results
