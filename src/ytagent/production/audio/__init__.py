"""Physics-synced audio for Module 8: synthesised instruments, gentle SFX, public-domain melodies, original music
beds, an optional counting / color-naming voice, and a kid-safe mixer.

Public API::

    render_audio(events, spec, duration_s, *, sample_rate=48000, voice=None) -> AudioTrack
    get_voice_provider(settings) -> VoiceProvider | None
    INSTRUMENTS, MELODIES, MUSIC_BEDS, SCALES, SFX_SETS      # registries (keys used in AudioSpec)
    describe_audio_options() -> str                           # compact catalogue for the planner LLM
"""

from __future__ import annotations

from ytagent.production.audio.melodies import CONTENT_ID_RISK, MELODIES, SCALES, assign_note_pitches
from ytagent.production.audio.mixer import render_audio, validate_audio_spec
from ytagent.production.audio.music import MUSIC_BEDS, render_music_bed
from ytagent.production.audio.sfx import SFX_SETS
from ytagent.production.audio.synth import INSTRUMENTS
from ytagent.production.audio.voice import (
    VOICE_MODEL_FILES,
    KokoroVoice,
    SilentVoice,
    VoiceProvider,
    get_voice_provider,
)

__all__ = [
    "CONTENT_ID_RISK", "INSTRUMENTS", "MELODIES", "MUSIC_BEDS", "SCALES", "SFX_SETS", "VOICE_MODEL_FILES",
    "KokoroVoice", "SilentVoice", "VoiceProvider",
    "assign_note_pitches", "describe_audio_options", "get_voice_provider", "render_audio", "render_music_bed",
    "validate_audio_spec",
]


def describe_audio_options() -> str:
    """Compact text listing every audio choice, for the planner LLM's prompt."""
    lines = ["AUDIO OPTIONS (AudioSpec fields). Every sound is synthesised; melodies are US public domain.",
             "instrument (plays each NOTE hit):"]
    lines += [f"  {i.key}: {i.mood}" for i in INSTRUMENTS.values()]
    lines.append("melody (optional; each hit plays the next note, so the tune emerges from the physics; melodies whose "
                 "famous recordings are often matched by Content ID are left out):")
    lines += [f"  {m.key}: {m.title} - {m.mood}" for m in MELODIES.values() if m.key not in CONTENT_ID_RISK]
    lines.append("scale (used when melody is null; hits walk up and down the scale):")
    lines += [f"  {s.key}: {s.mood}" for s in SCALES.values()]
    lines.append("music_bed (optional quiet background loop in the same key; null = physics sounds only):")
    lines += [f"  {b.key}: {b.mood}, {int(b.bpm[0])}-{int(b.bpm[1])} BPM" for b in MUSIC_BEDS.values()]
    lines.append("sfx_set: " + "; ".join(f"{s.key} ({s.description})" for s in SFX_SETS.values()))
    lines.append("root_midi: 36-84 (60 = middle C; 60-67 suits most instruments). bed_gain_db: -26 (faint) to -14.")
    return "\n".join(lines)
