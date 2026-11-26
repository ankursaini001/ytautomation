"""Near-duplicate detection: every video on a channel must differ in a way a viewer would notice.

Two signals, both stored on :class:`~ytagent.db.models.ProductionItem`:

* ``fingerprint`` (from :func:`ytagent.production.spec.fingerprint`): template, palette, the template's coarse
  variation key and the hook. Equal fingerprints = the same video to a viewer, whatever the seed.
* ``keyframe_hashes``: 64-bit DCT perceptual hashes of the probe's keyframe thumbnails. Several
  keyframes close to the same earlier video = it *looks* the same even if the spec differs.
"""

from __future__ import annotations

from datetime import timedelta
from functools import lru_cache

import numpy as np
from sqlalchemy import select
from sqlalchemy.orm import Session

from ytagent.db.models import ProductionItem, ProductionStatus, utcnow
from ytagent.production.frames import FrameProbe

_IGNORED = (
    ProductionStatus.QA_FAILED,
    ProductionStatus.FAILED,
    ProductionStatus.DUPLICATE,
    ProductionStatus.PLANNED,
)
MIN_MATCHING_KEYFRAMES = 3


@lru_cache(maxsize=4)
def _dct_matrix(n: int) -> np.ndarray:
    """Orthonormal DCT-II basis (n x n)."""
    k = np.arange(n)[:, None]
    i = np.arange(n)[None, :]
    m = np.cos(np.pi * (2 * i + 1) * k / (2 * n)) * np.sqrt(2.0 / n)
    m[0] /= np.sqrt(2.0)
    return m


def _resize_32(img: np.ndarray) -> np.ndarray:
    """Box-average a grey image down to 32x32 (block means; edges trimmed so blocks are equal)."""
    h, w = img.shape
    if h < 32 or w < 32:  # upsample tiny inputs by repetition
        img = np.repeat(np.repeat(img, -(-32 // h), axis=0), -(-32 // w), axis=1)
        h, w = img.shape
    by, bx = h // 32, w // 32
    return img[: by * 32, : bx * 32].reshape(32, by, 32, bx).mean(axis=(1, 3))


def phash(thumb: np.ndarray) -> str:
    """64-bit perceptual hash (16 hex chars) of a grey thumbnail such as ``FrameProbe.keyframes[i]`` (64x64).

    Classic pHash: 32x32 block means -> 2-D DCT -> the 8x8 lowest frequencies -> one bit per coefficient, set
    when it is above their median. Robust to small shifts, noise and compression; differs for different
    layouts.
    """
    a = np.asarray(thumb, dtype=np.float64)
    if a.ndim == 3:
        a = a[..., :3].mean(axis=2)
    d = _dct_matrix(32)
    coeffs = d @ _resize_32(a) @ d.T
    low = coeffs[:8, :8].ravel()
    bits = low > np.median(low)
    value = 0
    for b in bits:
        value = (value << 1) | int(b)
    return f"{value:016x}"


def hamming(a: str, b: str) -> int:
    """Number of differing bits between two hex hashes of equal length."""
    if len(a) != len(b):
        raise ValueError(f"hash lengths differ: {a!r} vs {b!r}")
    return (int(a, 16) ^ int(b, 16)).bit_count()


def keyframe_hashes(probe: FrameProbe) -> list[str]:
    """Perceptual hashes of a probe's keyframes, in frame order (what ``ProductionItem.keyframe_hashes``
    stores)."""
    return [phash(probe.keyframes[i]) for i in sorted(probe.keyframes)]


def _label(item: ProductionItem) -> str:
    name = (
        f"{item.series} #{item.episode}" if item.series and item.episode else (item.series or item.template)
    )
    return f"item #{item.id} ({name}, {item.plan_date.isoformat()})"


def check_unique(
    session: Session,
    channel_id: int,
    fingerprint: str,
    keyframe_hashes: list[str],
    *,
    lookback_days: int = 60,
    max_distance: int = 10,
    exclude_item_id: int | None = None,
) -> list[str]:
    """Problems that make a new render a near-duplicate of a recent one on the channel (empty list = unique).

    Compared against the channel's items created in the last ``lookback_days`` that were rendered (planned,
    failed, QA-failed and already-rejected duplicates are ignored). A problem is either the same fingerprint,
    or at least 3 keyframes (fewer if either side has fewer) each within ``max_distance`` bits of a keyframe
    of one item.
    """
    since = utcnow() - timedelta(days=lookback_days)
    q = (
        select(ProductionItem)
        .where(
            ProductionItem.channel_id == channel_id,
            ProductionItem.created_at >= since,
            ProductionItem.status.not_in(_IGNORED),
        )
        .order_by(ProductionItem.id)
    )
    if exclude_item_id is not None:
        q = q.where(ProductionItem.id != exclude_item_id)
    problems: list[str] = []
    for item in session.scalars(q):
        if fingerprint and item.fingerprint == fingerprint:
            problems.append(f"same template, palette, variation and hook as {_label(item)}")
            continue
        theirs = [h for h in (item.keyframe_hashes or []) if isinstance(h, str)]
        if not keyframe_hashes or not theirs:
            continue
        need = min(MIN_MATCHING_KEYFRAMES, len(keyframe_hashes), len(theirs))
        close = sum(
            1
            for h in keyframe_hashes
            if min((hamming(h, o) for o in theirs if len(o) == len(h)), default=65) <= max_distance
        )
        if close >= need:
            problems.append(f"{close} of {len(keyframe_hashes)} keyframes look like {_label(item)}")
    return problems
