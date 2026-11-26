"""Thumbnails: 1280x720 JPEG under 2 MB, built from a real frame, for vertical and landscape frames."""

from __future__ import annotations

import pytest
import skia
from test_assembly import FakeTemplate, make_spec

from ytagent.production.frames import FrameSink, PngWriter
from ytagent.production.palettes import get_palette
from ytagent.production.spec import Aspect, RenderTarget
from ytagent.production.thumbnails import MAX_BYTES, make_thumbnail


def frame_png(tmp_path, aspect: Aspect, palette: str):
    target = RenderTarget.preview(aspect, fps=4, scale=0.5)
    w = PngWriter(tmp_path, [1], prefix=aspect.value)
    FakeTemplate().render(
        make_spec(duration_s=0.5, palette=get_palette(palette)), target, FrameSink(target, w)
    )
    return w.saved[0]


@pytest.mark.parametrize(
    "aspect,palette", [(Aspect.PORTRAIT, "candy_pastel"), (Aspect.LANDSCAPE, "kinetic_sand")]
)
def test_thumbnail_size_and_format(tmp_path, aspect, palette):
    src = frame_png(tmp_path, aspect, palette)
    out = make_thumbnail(
        src,
        tmp_path / "thumbs" / f"{aspect.value}.jpg",
        text="Which color escapes first?",
        palette=get_palette(palette),
    )
    data = out.read_bytes()
    assert data[:2] == b"\xff\xd8" and len(data) < MAX_BYTES
    img = skia.Image.open(str(out))
    assert (img.width(), img.height()) == (1280, 720)


def test_thumbnail_custom_size_and_bad_input(tmp_path):
    src = frame_png(tmp_path, Aspect.PORTRAIT, "ocean")
    out = make_thumbnail(
        src, tmp_path / "t.jpg", text="Bubble Pop #5", palette=get_palette("ocean"), size=(640, 360)
    )
    img = skia.Image.open(str(out))
    assert (img.width(), img.height()) == (640, 360)
    bad = tmp_path / "bad.png"
    bad.write_bytes(b"not an image")
    with pytest.raises(ValueError):
        make_thumbnail(bad, tmp_path / "x.jpg", text="x", palette=get_palette("ocean"))


def test_best_frame_prefers_a_busy_frame_and_skips_unreadable(tmp_path):
    from ytagent.production.thumbnails import best_frame, frame_score

    target = RenderTarget.preview(Aspect.LANDSCAPE, fps=4, scale=0.5)
    empty = skia.Surface(target.width, target.height)
    empty.getCanvas().clear(skia.ColorSetRGB(40, 60, 120))
    empty_png = tmp_path / "empty.png"
    empty.makeImageSnapshot().save(str(empty_png), skia.kPNG)
    busy = frame_png(tmp_path, Aspect.LANDSCAPE, "rainbow_night")
    broken = tmp_path / "broken.png"
    broken.write_bytes(b"png")
    assert frame_score(broken) == -1.0
    assert frame_score(busy) > frame_score(empty_png)
    assert best_frame([empty_png, busy, broken]) == busy
    assert best_frame([broken, broken.with_name("b2.png"), broken]) == broken.with_name("b2.png")  # the middle
