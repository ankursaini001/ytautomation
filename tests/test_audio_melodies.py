"""Audio catalogue: public-domain melodies, scales, note assignment, registries and the planner description."""

from __future__ import annotations

import pytest

from ytagent.production.audio import (
    CONTENT_ID_RISK,
    INSTRUMENTS,
    MELODIES,
    MUSIC_BEDS,
    SCALES,
    SFX_SETS,
    assign_note_pitches,
    describe_audio_options,
)
from ytagent.production.audio.melodies import BANNED_TITLES, note_midi, parse_notes, scale_walk
from ytagent.production.base import EVENT_KINDS, NOTE, POP, VOICE, AudioEvent
from ytagent.production.spec import AudioSpec


def test_note_names():
    assert note_midi("C4") == 60 and note_midi("A4") == 69
    assert note_midi("F#3") == 54 and note_midi("Bb4") == 70 and note_midi("C-1") == 0
    assert parse_notes("C4 G4:2 E4:0.5") == ((60, 1.0), (67, 2.0), (64, 0.5))
    with pytest.raises(ValueError):
        parse_notes("H4")


def test_every_melody_is_public_domain_with_provenance():
    assert len(MELODIES) >= 12
    for key, m in MELODIES.items():
        assert key == m.key
        assert m.origin.strip() and m.pd_reason.strip() and m.mood.strip(), key
        assert 1600 <= m.year < 1931, (key, m.year)  # US public domain: published before 1931
        assert len(m.notes) >= 8 and all(b > 0 for _, b in m.notes), key
        assert all(36 <= p <= 96 for p, _ in m.notes), key
        assert m.mode in ("major", "minor", "harmonic_minor")
        text = f"{m.key} {m.title}".lower().replace("_", " ")
        for banned in BANNED_TITLES:
            assert banned not in text, (key, banned)


def test_banned_list_covers_known_copyrighted_songs():
    for title in ("wheels on the bus", "happy birthday", "baby shark", "if you're happy"):
        assert title in BANNED_TITLES
    assert not any("wheels" in k or "birthday" in k or "shark" in k for k in MELODIES)


def test_melody_transposes_tonic_to_root():
    twinkle = MELODIES["twinkle_twinkle"]
    assert twinkle.pitches(60)[:7] == [60, 60, 67, 67, 69, 69, 67]
    assert twinkle.pitches(62)[:3] == [62, 62, 69]
    elise = MELODIES["fur_elise"]  # written around A4 (tonic 69): E5 -> fifth above the root
    p = elise.pitches(57)
    assert p[0] - 57 in (7, 19, -5)
    for m in MELODIES.values():  # register stays around the root
        pitches = m.pitches(64)
        med = sorted(pitches)[len(pitches) // 2]
        assert 64 - 3 <= med <= 64 + 12, m.key


def test_kth_note_event_plays_kth_melody_note_in_time_order():
    audio = AudioSpec(melody="twinkle_twinkle", root_midi=60)
    events = [AudioEvent(0.5, NOTE), AudioEvent(0.1, NOTE), AudioEvent(0.3, POP), AudioEvent(0.3, NOTE),
              AudioEvent(0.9, NOTE, pitch=50), AudioEvent(1.0, NOTE)]
    out = assign_note_pitches(events, audio)
    assert [e.t for e, _ in out] == [0.1, 0.3, 0.5, 0.9, 1.0]
    # explicit pitch is kept and does not advance the melody
    assert [p for _, p in out] == [60, 60, 67, 50, 67]


def test_melody_cycles():
    audio = AudioSpec(melody="hot_cross_buns", root_midi=60)
    n = len(MELODIES["hot_cross_buns"].notes)
    out = assign_note_pitches([AudioEvent(i * 0.25, NOTE) for i in range(n + 2)], audio)
    pitches = [p for _, p in out]
    assert pitches[n:] == pitches[:2]


def test_equal_times_keep_input_order():
    audio = AudioSpec(melody="mary_had_a_little_lamb", root_midi=60)
    a, b = AudioEvent(1.0, NOTE, data={"id": "a"}), AudioEvent(1.0, NOTE, data={"id": "b"})
    c = AudioEvent(1.5, NOTE, data={"id": "c"})
    out = assign_note_pitches([a, b, c], audio)
    # simultaneous hits share a note (the tune does not jump ahead), the next one moves on
    assert [e.data["id"] for e, _ in out] == ["a", "b", "c"] and [p for _, p in out] == [64, 64, 62]


def test_melody_tempo_is_capped_so_the_tune_stays_recognisable():
    from ytagent.production.audio.melodies import MIN_MELODY_STEP_S

    audio = AudioSpec(melody="twinkle_twinkle", root_midi=60)
    tune = MELODIES["twinkle_twinkle"].pitches(60)
    events = [AudioEvent(i / 12, NOTE) for i in range(96)]  # a busy scene: 12 hits a second for 8 s
    out = assign_note_pitches(events, audio)
    assert len(out) == 96  # every hit still sounds
    moves = [e.t for (e, p), (_, q) in zip(out[1:], out, strict=False) if p != q]
    distinct = [p for i, (_, p) in enumerate(out) if i == 0 or p != out[i - 1][1]]
    assert all(b - a >= MIN_MELODY_STEP_S - 1e-9 for a, b in zip(moves, moves[1:], strict=False))
    # the notes heard, with repeats collapsed, are the tune in order
    collapsed = [p for i, p in enumerate(tune) if i == 0 or p != tune[i - 1]]
    assert len(distinct) >= 12 and distinct[:12] == collapsed[:12]


def test_scale_walk_goes_up_then_down_and_stays_in_scale():
    for key, scale in SCALES.items():
        walk = scale_walk(key, 62)
        top = walk.index(max(walk))
        assert walk[0] == 62 and walk[:top + 1] == sorted(walk[:top + 1])
        assert walk[top:] == sorted(walk[top:], reverse=True)
        assert max(walk) <= 62 + 19
        assert all((p - 62) % 12 in scale.intervals for p in walk), key
    audio = AudioSpec(scale="major_pentatonic", root_midi=60, melody=None)
    out = assign_note_pitches([AudioEvent(i * 0.25, NOTE) for i in range(6)], audio)
    assert [p for _, p in out] == [60, 62, 64, 67, 69, 72]


def test_unknown_keys_raise_value_error():
    with pytest.raises(ValueError, match="melody"):
        assign_note_pitches([], AudioSpec(melody="wheels_on_the_bus"))
    with pytest.raises(ValueError, match="scale"):
        assign_note_pitches([], AudioSpec(scale="chromatic_madness"))


def test_registries_cover_the_contract():
    for key in ("marimba", "xylophone", "kalimba", "music_box", "glockenspiel", "soft_bell", "pluck", "celesta",
                "ukulele"):
        assert key in INSTRUMENTS
    assert AudioSpec().instrument in INSTRUMENTS and AudioSpec().scale in SCALES
    assert AudioSpec().sfx_set in SFX_SETS
    assert {"music_box_lullaby", "happy_ukulele", "soft_pads", "playful_pizzicato", "dreamy_bells"} <= set(MUSIC_BEDS)
    for b in MUSIC_BEDS.values():
        assert 90 <= b.bpm[0] <= b.bpm[1] <= 115
    for s in SFX_SETS.values():  # every non-melodic event kind has a sound in every set
        assert set(s.kinds) == set(EVENT_KINDS) - {NOTE, VOICE}
        assert all(k.gain_db <= 0 for k in s.kinds.values())


def test_describe_audio_options_lists_everything_except_content_id_risks():
    text = describe_audio_options()
    for key in [*INSTRUMENTS, *MUSIC_BEDS, *SCALES, *SFX_SETS, *(set(MELODIES) - CONTENT_ID_RISK)]:
        assert key in text
    for key in CONTENT_ID_RISK:  # often falsely matched against registered recordings: not offered to the planner
        assert key in MELODIES and f"  {key}:" not in text
    assert len(text) < 6000
