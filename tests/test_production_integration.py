"""Integration fixes across Module 8: fast backgrounds, planner limits from the real templates, daily trend
caching, and loading the Claude API key from .env."""

from __future__ import annotations

import os
import random
from types import SimpleNamespace

import numpy as np
import pytest

from ytagent import factories
from ytagent.config import ChannelConfig, ProductionConfig, Settings, load_api_env
from ytagent.production import draw, pipeline, planner
from ytagent.production.frames import FrameSink
from ytagent.production.palettes import get_palette
from ytagent.production.spec import RenderTarget
from ytagent.production.templates import all_templates
from ytagent.production.types import TrendSignals


def kids_cfg(lo: float, hi: float) -> ChannelConfig:
    return ChannelConfig(key="kids", name="Kids", niche="sensory", made_for_kids=True,
                         caps={"shorts_per_day": 5, "long_per_day": 1},
                         production=ProductionConfig(shorts_per_day=5, short_duration_s=(lo, hi)))


def test_cached_background_matches_and_sink_is_premultiplied():
    import skia

    target = RenderTarget(108, 192, 30)
    pal = get_palette("ocean")
    sink = FrameSink(target)
    assert sink.surface.imageInfo().alphaType() == skia.kPremul_AlphaType
    draw.paint_background(sink.canvas(), pal, target.width, target.height)
    sink.surface.flushAndSubmit()
    cached = draw.background_array(pal, target.width, target.height)
    assert not cached.flags.writeable and cached.shape == sink.array.shape
    assert np.abs(cached.astype(int) - sink.array.astype(int)).max() <= 1
    assert (sink.array[..., 3] == 255).all()


def test_planner_skips_templates_that_cannot_finish_in_the_channels_longest_short():
    short = set(planner.allowed_templates(kids_cfg(5, 6)))
    assert short == {"ball_multiply", "bubble_pop", "kinetic_sand", "squishy"}
    assert set(planner.allowed_templates(kids_cfg(30, 58))) == set(all_templates())
    for t in all_templates().values():
        assert 5.0 <= planner.min_duration(t) <= 20.0


@pytest.mark.parametrize(("key", "hint", "ok", "count_ok"), [
    ("slime", {"mode": "play"}, False, True), ("slime", {"mode": "mix"}, True, False),  # mix counts folds
    ("oddly_satisfying", {"mode": "perfect_fill"}, False, True),
    ("oddly_satisfying", {"mode": "color_sort"}, True, True),
    ("oddly_satisfying", {"mode": "marble_run"}, True, False),  # a count hook asks about balls, not ramps
    ("ball_multiply", {"start_colors": 1}, False, True), ("circle_escape", {"balls": 3}, True, True),
])
def test_templates_say_which_hooks_they_can_answer(key, hint, ok, count_ok):
    t = all_templates()[key]
    params = t.sample_params(random.Random(1), hint)
    pal = get_palette("ocean")
    assert planner.hook_supported(t, params, "winner_color", pal) is ok
    assert planner.hook_supported(t, params, "final_count", pal) is count_ok


def test_niche_trends_are_fetched_once_a_day_and_cached(tmp_path, monkeypatch, engine):
    from sqlalchemy.orm import sessionmaker

    calls: list[str] = []
    monkeypatch.setattr(factories, "public_source", lambda s, settings, channel=None: object())

    def fake_signals(public, cfg, **_):
        calls.append(cfg.key)
        return TrendSignals(template_scores={"slime": 1.0}, colors=["blue"])

    monkeypatch.setattr("ytagent.production.trends.niche_signals", fake_signals)
    run = SimpleNamespace(settings=Settings(data_dir=tmp_path, _env_file=None), key="kids",
                          cfg=kids_cfg(30, 58), channel_id=1, session_factory=sessionmaker(bind=engine))
    first = pipeline.niche_trends(run)
    second = pipeline.niche_trends(run)
    assert calls == ["kids"] and first.template_scores == second.template_scores == {"slime": 1.0}
    monkeypatch.setattr(factories, "public_source", lambda s, settings, channel=None: None)
    run.key = "other"
    assert pipeline.niche_trends(run) is None  # no API key / authorised channel: plan without trends


def test_load_api_env_copies_only_anthropic_names_and_never_overrides(tmp_path, monkeypatch):
    env = tmp_path / ".env"
    env.write_text("ANTHROPIC_API_KEY=sk-test\nANTHROPIC_BASE_URL=\nOTHER_SECRET=x\n", encoding="utf-8")
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.delenv("OTHER_SECRET", raising=False)
    assert load_api_env((env,)) == ["ANTHROPIC_API_KEY"]
    assert os.environ["ANTHROPIC_API_KEY"] == "sk-test" and "OTHER_SECRET" not in os.environ
    monkeypatch.setenv("ANTHROPIC_API_KEY", "real")
    assert load_api_env((env,)) == [] and os.environ["ANTHROPIC_API_KEY"] == "real"
    assert load_api_env((tmp_path / "missing.env",)) == []


def test_growing_ball_never_flickers_as_it_fills():
    """Regression: a big bright ball bouncing (or changing color) fast in a small space gave 4 flashes/s."""
    from ytagent.production.assembly import ProbeWriter
    from ytagent.production.palettes import PALETTES
    from ytagent.production.qa import flash_stats
    from ytagent.production.spec import HookSpec, SceneSpec

    t = all_templates()["growing_ball"]
    seed = 3
    params = t.sample_params(random.Random(seed))
    spec = SceneSpec(template=t.key, seed=seed, duration_s=30.0, params=params.model_dump(mode="json"),
                     palette=get_palette(sorted(PALETTES)[seed % len(PALETTES)]),
                     hook=HookSpec(question="How many can you count?", answer_kind="final_count"))
    target = RenderTarget(136, 240, 60)
    probe = ProbeWriter(target)
    result = t.render(spec, target, FrameSink(target, probe))
    stats = flash_stats(probe.probe, target.fps)
    assert not result.glitches
    assert stats["max_flashes_per_s"] <= 2.5 and stats["sustained_flash_s"] <= 5.0
