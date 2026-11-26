"""Near-duplicate detection: perceptual hashes and the channel lookup."""

from __future__ import annotations

from datetime import date, timedelta

import numpy as np
import pytest

from ytagent.db.models import Channel, ProductionItem, ProductionStatus, VideoFormat, utcnow
from ytagent.production.frames import FrameProbe
from ytagent.production.uniqueness import check_unique, hamming, keyframe_hashes, phash


def scene_thumb(seed: int, shift: int = 0) -> np.ndarray:
    """A 64x64 grey 'frame': a few bright discs on a gradient, like a probe keyframe."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:64, 0:64].astype(np.float32)
    img = 40 + 0.8 * yy
    for _ in range(6):
        cx, cy, r = rng.uniform(8, 56), rng.uniform(8, 56), rng.uniform(4, 10)
        img[(xx - cx - shift) ** 2 + (yy - cy) ** 2 < r * r] = rng.uniform(150, 250)
    return img


def test_phash_format_and_stability():
    a = scene_thumb(1)
    h = phash(a)
    assert len(h) == 16 and int(h, 16) >= 0
    assert phash(a.copy()) == h
    noisy = a + np.random.default_rng(9).normal(0, 4, a.shape)
    assert hamming(h, phash(noisy)) <= 4
    assert hamming(h, phash(scene_thumb(1, shift=1))) <= 8
    assert hamming(h, phash(a * 0.8 + 20)) <= 4  # brightness / contrast change
    others = [hamming(h, phash(scene_thumb(s))) for s in range(2, 12)]
    assert min(others) > 12 and np.mean(others) > 20


def test_phash_accepts_other_shapes():
    assert len(phash(np.zeros((20, 30)))) == 16
    assert len(phash(np.full((100, 60, 4), 128, np.uint8))) == 16


def test_hamming():
    assert hamming("0000000000000000", "000000000000000f") == 4
    assert hamming("ffffffffffffffff", "0000000000000000") == 64
    with pytest.raises(ValueError):
        hamming("ff", "fff")


def test_keyframe_hashes_from_probe():
    p = FrameProbe(keyframes={30: scene_thumb(2), 10: scene_thumb(1)})
    assert keyframe_hashes(p) == [phash(scene_thumb(1)), phash(scene_thumb(2))]


# ---------------------------------------------------------------- check_unique
@pytest.fixture
def add_item(session, channel):
    def _add(
        *, fingerprint="", hashes=(), status=ProductionStatus.READY, age_days=0, ch: Channel | None = None
    ):
        item = ProductionItem(
            channel=ch or channel,
            format=VideoFormat.SHORT,
            template="circle_escape",
            series="Ball Escape",
            episode=4,
            plan_date=date(2026, 11, 20),
            status=status,
            fingerprint=fingerprint,
            keyframe_hashes=list(hashes),
            created_at=utcnow() - timedelta(days=age_days),
        )
        session.add(item)
        session.flush()
        return item

    return _add


def test_same_fingerprint_is_a_duplicate(session, channel, add_item):
    item = add_item(fingerprint="fp-1")
    problems = check_unique(session, channel.id, "fp-1", [])
    assert len(problems) == 1 and f"#{item.id}" in problems[0] and "Ball Escape #4" in problems[0]
    assert check_unique(session, channel.id, "fp-2", []) == []
    assert check_unique(session, channel.id, "fp-1", [], exclude_item_id=item.id) == []


@pytest.mark.parametrize(
    "status",
    [
        ProductionStatus.QA_FAILED,
        ProductionStatus.FAILED,
        ProductionStatus.DUPLICATE,
        ProductionStatus.PLANNED,
    ],
)
def test_unrendered_or_rejected_items_are_ignored(session, channel, add_item, status):
    add_item(fingerprint="fp-1", status=status)
    assert check_unique(session, channel.id, "fp-1", []) == []


def test_old_items_and_other_channels_are_ignored(session, channel, add_item):
    add_item(fingerprint="fp-1", age_days=90)
    other = Channel(
        key="other", name="Other", niche="x", timezone="UTC", cap_long_per_day=1, cap_shorts_per_day=1
    )
    session.add(other)
    session.flush()
    add_item(fingerprint="fp-1", ch=other)
    assert check_unique(session, channel.id, "fp-1", []) == []
    assert check_unique(session, channel.id, "fp-1", [], lookback_days=120) != []


def test_keyframes_close_to_one_item_are_a_duplicate(session, channel, add_item):
    old = [phash(scene_thumb(s)) for s in (1, 2, 3, 4, 5)]
    add_item(fingerprint="fp-old", hashes=old)
    similar = [phash(scene_thumb(s) + 3.0) for s in (1, 2, 3)] + [
        phash(scene_thumb(40)),
        phash(scene_thumb(41)),
    ]
    problems = check_unique(session, channel.id, "fp-new", similar)
    assert len(problems) == 1 and "3 of 5 keyframes" in problems[0]
    two_only = similar[:2] + [phash(scene_thumb(s)) for s in (40, 41, 42)]
    assert check_unique(session, channel.id, "fp-new", two_only) == []
    fresh = [phash(scene_thumb(s)) for s in range(50, 55)]
    assert check_unique(session, channel.id, "fp-new", fresh) == []
