"""Public-domain melodies, scales and the rule that turns NOTE events into pitches.

Only melodies that are in the public domain in the USA are listed, each with its provenance. Our own synthesised
performance means there is no recording copyright either. (Content ID can still false-match very famous tunes;
see the module docs.) Notes are written in note names with beat lengths ("G4:2" = G4 for two beats) and transposed
so the melody's tonic lands on ``AudioSpec.root_midi``.

Note assignment: NOTE events are taken in time order (stable for ties). With a melody, each NOTE event without an
explicit pitch plays the next melody note, cycling at the end, but the tune advances at most once every
:data:`MIN_MELODY_STEP_S` (a recognisable tempo even when a busy scene bounces 10+ times a second): hits in between
re-strike the current note, so every bounce stays audible. Without a melody the chosen scale is walked up and back
down over about an octave and a half, with the same tempo ceiling. Events with an explicit pitch keep it and do not
advance the melody.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass

from ytagent.production.base import NOTE, AudioEvent
from ytagent.production.spec import AudioSpec

MIN_MELODY_STEP_S = 0.2  # the tune moves on at most 5 notes a second
_NAME = re.compile(r"^([A-G])([#b]?)(-?\d)(?::([0-9.]+))?$")
_PC = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}


def note_midi(name: str) -> int:
    """'C4' -> 60, 'F#3' -> 54, 'Bb4' -> 70."""
    m = _NAME.match(name)
    if not m:
        raise ValueError(f"bad note name {name!r}")
    letter, acc, octave, _ = m.groups()
    return 12 * (int(octave) + 1) + _PC[letter] + (1 if acc == "#" else -1 if acc == "b" else 0)


def parse_notes(text: str) -> tuple[tuple[int, float], ...]:
    """'C4 C4 G4:2' -> ((60, 1.0), (60, 1.0), (67, 2.0))."""
    out = []
    for tok in text.split():
        m = _NAME.match(tok)
        if not m:
            raise ValueError(f"bad note token {tok!r}")
        out.append((note_midi(tok.split(":")[0]), float(m.group(4) or 1.0)))
    return tuple(out)


@dataclass(frozen=True)
class Melody:
    key: str
    title: str
    origin: str  # composer or tradition
    year: int  # first composition / publication (earliest documented)
    pd_reason: str  # why it is public domain in the USA
    mood: str  # one line for the planner
    notes: tuple[tuple[int, float], ...]  # (midi, beats)
    tonic: int = 60  # the melody's home note as written
    mode: str = "major"  # "major" | "minor" | "harmonic_minor": which chords the music bed uses

    def pitches(self, root_midi: int) -> list[int]:
        """Melody transposed so its tonic is ``root_midi``, then moved by octaves to sit around the root."""
        shift = root_midi - self.tonic
        notes = [m + shift for m, _ in self.notes]
        med = sorted(notes)[len(notes) // 2]
        while med < root_midi - 3:
            notes = [m + 12 for m in notes]
            med += 12
        while med > root_midi + 12:
            notes = [m - 12 for m in notes]
            med -= 12
        return notes


_PD_OLD = "Published before 1931, so its copyright (if any) has expired in the USA."


def _m(key, title, origin, year, mood, notes, tonic="C4", mode="major", pd=_PD_OLD) -> Melody:
    return Melody(key, title, origin, year, pd, mood, parse_notes(notes), note_midi(tonic), mode)


MELODIES: dict[str, Melody] = {
    m.key: m
    for m in (
        _m("twinkle_twinkle", "Twinkle, Twinkle, Little Star",
           "French folk melody 'Ah! vous dirai-je, maman' (1761); words by Jane Taylor (1806)", 1761,
           "gentle, starry, instantly familiar",
           "C4 C4 G4 G4 A4 A4 G4:2 F4 F4 E4 E4 D4 D4 C4:2 G4 G4 F4 F4 E4 E4 D4:2 G4 G4 F4 F4 E4 E4 D4:2 "
           "C4 C4 G4 G4 A4 A4 G4:2 F4 F4 E4 E4 D4 D4 C4:2"),
        _m("mary_had_a_little_lamb", "Mary Had a Little Lamb",
           "American nursery song; words by Sarah Josepha Hale (1830), tune popularised by Lowell Mason (1830s)", 1830,
           "simple, friendly, sing-along",
           "E4 D4 C4 D4 E4 E4 E4:2 D4 D4 D4:2 E4 G4 G4:2 E4 D4 C4 D4 E4 E4 E4 E4 D4 D4 E4 D4 C4:4"),
        _m("ode_to_joy", "Ode to Joy", "Ludwig van Beethoven, Symphony No. 9 (1824)", 1824,
           "bright, triumphant, celebratory",
           "E4 E4 F4 G4 G4 F4 E4 D4 C4 C4 D4 E4 E4:1.5 D4:0.5 D4:2 E4 E4 F4 G4 G4 F4 E4 D4 C4 C4 D4 E4 D4:1.5 "
           "C4:0.5 C4:2 D4 D4 E4 C4 D4 E4:0.5 F4:0.5 E4 C4 D4 E4:0.5 F4:0.5 E4 D4 C4 D4 G3:2 "
           "E4 E4 F4 G4 G4 F4 E4 D4 C4 C4 D4 E4 D4:1.5 C4:0.5 C4:2"),
        _m("row_your_boat", "Row, Row, Row Your Boat", "American nursery round, first published 1852", 1852,
           "rolling, cheerful, round-like",
           "C4:1.5 C4:1.5 C4 D4:0.5 E4:1.5 E4 D4:0.5 E4 F4:0.5 G4:3 C5:0.5 C5:0.5 C5:0.5 G4:0.5 G4:0.5 G4:0.5 "
           "E4:0.5 E4:0.5 E4:0.5 C4:0.5 C4:0.5 C4:0.5 G4 F4:0.5 E4 D4:0.5 C4:3"),
        _m("frere_jacques", "Frere Jacques (Are You Sleeping?)", "French traditional round, printed c. 1780", 1780,
           "playful, marching, round-like",
           "C4 D4 E4 C4 C4 D4 E4 C4 E4 F4 G4:2 E4 F4 G4:2 G4:0.5 A4:0.5 G4:0.5 F4:0.5 E4 C4 "
           "G4:0.5 A4:0.5 G4:0.5 F4:0.5 E4 C4 C4 G3 C4:2 C4 G3 C4:2"),
        _m("london_bridge", "London Bridge Is Falling Down",
           "English traditional, first printed in Tommy Thumb's Pretty Song Book (1744)", 1744,
           "bouncy, singsong, playground",
           "G4:1.5 A4:0.5 G4 F4 E4 F4 G4:2 D4 E4 F4:2 E4 F4 G4:2 G4:1.5 A4:0.5 G4 F4 E4 F4 G4:2 D4:2 G4:2 E4 C4:3"),
        _m("brahms_lullaby", "Lullaby (Wiegenlied), Op. 49 No. 4", "Johannes Brahms (1868)", 1868,
           "sleepy, tender, soothing",
           "E4:0.5 E4:0.5 G4:2 E4:0.5 E4:0.5 G4:2 E4:0.5 G4:0.5 C5 B4:1.5 A4:0.5 A4 G4:2 D4:0.5 E4:0.5 F4 D4 "
           "D4:0.5 E4:0.5 F4:2 D4:0.5 F4:0.5 B4:0.5 A4:0.5 G4 B4 C5:2 C4:0.5 C4:0.5 C5:2 A4:0.5 F4:0.5 G4:2 "
           "E4:0.5 C4:0.5 F4 G4 A4 G4:2 C4:0.5 C4:0.5 C5:2 A4:0.5 F4:0.5 G4:2 E4:0.5 C4:0.5 F4 E4 D4 C4:2"),
        _m("hot_cross_buns", "Hot Cross Buns", "English street cry, printed in Christmas Box (1798)", 1798,
           "tiny, simple, three-note",
           "E4 D4 C4:2 E4 D4 C4:2 C4:0.5 C4:0.5 C4:0.5 C4:0.5 D4:0.5 D4:0.5 D4:0.5 D4:0.5 E4 D4 C4:2"),
        _m("old_macdonald", "Old MacDonald Had a Farm",
           "American folk song; this tune published 1917 (Tommy's Tunes), older folk roots", 1917,
           "silly, farmyard, sing-along",
           "C4 C4 C4 G3 A3 A3 G3:2 E4 E4 D4 D4 C4:3 G3 C4 C4 C4 G3 A3 A3 G3:2 E4 E4 D4 D4 C4:3"),
        _m("jingle_bells", "Jingle Bells (chorus)", "James Lord Pierpont (1857)", 1857,
           "jolly, wintry, holiday",
           "E4 E4 E4:2 E4 E4 E4:2 E4 G4 C4:1.5 D4:0.5 E4:4 F4 F4 F4:1.5 F4:0.5 F4 E4 E4 E4:0.5 E4:0.5 E4 D4 D4 "
           "E4 D4:2 G4:2 E4 E4 E4:2 E4 E4 E4:2 E4 G4 C4:1.5 D4:0.5 E4:4 F4 F4 F4:1.5 F4:0.5 F4 E4 E4 E4:0.5 "
           "E4:0.5 G4 G4 F4 D4 C4:4"),
        _m("yankee_doodle", "Yankee Doodle", "American traditional, Revolutionary War era (c. 1775)", 1775,
           "perky, marching, all-American",
           "C4 C4 D4 E4 C4 E4 D4 G3 C4 C4 D4 E4 C4:2 B3:2 C4 C4 D4 E4 F4 E4 D4 C4 B3 G3 A3 B3 C4:2 C4:2"),
        _m("pop_goes_the_weasel", "Pop Goes the Weasel", "English traditional dance tune (1852)", 1852,
           "bouncy, building, surprise at the end",
           "C4 C4:0.5 D4 D4:0.5 E4:0.5 G4:0.5 E4:0.5 C4:1.5 C4 C4:0.5 D4 D4:0.5 E4:1.5 C4:1.5 C4 C4:0.5 D4 "
           "D4:0.5 E4:0.5 G4:0.5 E4:0.5 C4:1.5 A4:1.5 D4 F4:0.5 E4:1.5 C4:1.5"),
        _m("minuet_in_g", "Minuet in G (BWV Anh. 114)",
           "Christian Petzold, Notebook for Anna Magdalena Bach (1725)", 1725,
           "graceful, dancing, classical",
           "G4 C4:0.5 D4:0.5 E4:0.5 F4:0.5 G4 C4 C4 A4 F4:0.5 G4:0.5 A4:0.5 B4:0.5 C5 C4 C4 "
           "F4 G4:0.5 F4:0.5 E4:0.5 D4:0.5 E4 F4:0.5 E4:0.5 D4:0.5 C4:0.5 B3 C4:0.5 D4:0.5 E4:0.5 C4:0.5 D4:3"),
        _m("eine_kleine_nachtmusik", "Eine kleine Nachtmusik (opening theme)",
           "Wolfgang Amadeus Mozart, Serenade No. 13, K. 525 (1787)", 1787,
           "lively, sparkling, classical",
           "C5:1.5 G4:0.5 C5:1.5 G4:0.5 C5:0.5 G4:0.5 C5:0.5 E5:0.5 G5:2 F5:1.5 D5:0.5 F5:1.5 D5:0.5 F5:0.5 "
           "D5:0.5 B4:0.5 D5:0.5 G4:2"),
        _m("fur_elise", "Fur Elise (opening)", "Ludwig van Beethoven (1810)", 1810,
           "gentle, wistful, piano-like",
           "E5:0.5 D#5:0.5 E5:0.5 D#5:0.5 E5:0.5 B4:0.5 D5:0.5 C5:0.5 A4:1.5 C4:0.5 E4:0.5 A4:0.5 B4:1.5 "
           "E4:0.5 G#4:0.5 B4:0.5 C5:1.5 E4:0.5 E5:0.5 D#5:0.5 E5:0.5 D#5:0.5 E5:0.5 B4:0.5 D5:0.5 C5:0.5 "
           "A4:1.5 C4:0.5 E4:0.5 A4:0.5 B4:1.5 E4:0.5 C5:0.5 B4:0.5 A4:2",
           tonic="A4", mode="harmonic_minor"),
        _m("pachelbel_canon", "Canon in D (theme)", "Johann Pachelbel (c. 1700)", 1700,
           "calm, flowing, wedding-sweet",
           "E5:2 D5:2 C5:2 B4:2 A4:2 G4:2 A4:2 B4:2 C5:2 B4:2 A4:2 G4:2 F4:2 E4:2 F4:2 D4:2 "
           "C4 E4 G4 F4 E4 C4 E4 D4 C4 A3 C4 G4 F4 A4 G4 F4"),
    )
}

# Public-domain compositions whose famous *recordings* are registered in Content ID so often that our own synthesised
# arrangement can be falsely matched. The planner does not pick them; a false claim on a long compilation can block
# or demonetise it until a dispute is resolved.
CONTENT_ID_RISK = frozenset({"ode_to_joy", "brahms_lullaby", "jingle_bells", "eine_kleine_nachtmusik",
                             "fur_elise", "pachelbel_canon"})

# Titles that must never be added: still under copyright in the USA or trademark-heavy. Checked by the tests.
BANNED_TITLES = ("wheels on the bus", "happy birthday", "baby shark", "if you're happy", "let it go",
                 "twinkle twinkle little star remix", "johny johny", "cocomelon")


@dataclass(frozen=True)
class Scale:
    key: str
    intervals: tuple[int, ...]
    mood: str
    minor: bool = False


SCALES: dict[str, Scale] = {
    s.key: s
    for s in (
        Scale("major_pentatonic", (0, 2, 4, 7, 9), "always consonant, cheerful (default)"),
        Scale("major", (0, 2, 4, 5, 7, 9, 11), "happy, full do-re-mi"),
        Scale("major_triad", (0, 4, 7), "arpeggio steps, fanfare-like"),
        Scale("lydian", (0, 2, 4, 6, 7, 9, 11), "dreamy, floating, magical"),
        Scale("mixolydian", (0, 2, 4, 5, 7, 9, 10), "sunny, folky"),
        Scale("suspended_pentatonic", (0, 2, 5, 7, 10), "open, airy, calm"),
        Scale("minor_pentatonic", (0, 3, 5, 7, 10), "soft, mellow, a little mysterious", minor=True),
        Scale("dorian", (0, 2, 3, 5, 7, 9, 10), "gentle, thoughtful", minor=True),
    )
}


def scale_walk(scale_key: str, root_midi: int) -> list[int]:
    """One up-and-down cycle over about an octave and a half: root ... root+19 ... back toward the root."""
    try:
        scale = SCALES[scale_key]
    except KeyError:
        raise ValueError(f"unknown scale {scale_key!r}; choose one of {sorted(SCALES)}") from None
    notes = [root_midi + 12 * o + iv for o in range(3) for iv in scale.intervals if 12 * o + iv <= 19]
    return notes + notes[-2:0:-1]


def get_melody(key: str) -> Melody:
    try:
        return MELODIES[key]
    except KeyError:
        raise ValueError(f"unknown melody {key!r}; choose one of {sorted(MELODIES)}") from None


def harmony_mode(audio: AudioSpec) -> str:
    """'major', 'minor' or 'harmonic_minor': what chords fit the notes this spec will play."""
    if audio.melody:
        return get_melody(audio.melody).mode
    scale = SCALES.get(audio.scale)
    return "minor" if scale is not None and scale.minor else "major"


def assign_note_pitches(events: Sequence[AudioEvent], audio: AudioSpec) -> list[tuple[AudioEvent, int]]:
    """Pitch for every NOTE event, in time order (see the module docstring for the rule)."""
    notes = sorted((e for e in events if e.kind == NOTE), key=lambda e: e.t)
    seq = get_melody(audio.melody).pitches(audio.root_midi) if audio.melody else scale_walk(audio.scale, audio.root_midi)
    out: list[tuple[AudioEvent, int]] = []
    k = 0
    last = -1e9  # when the tune last moved on
    for e in notes:
        if e.pitch is not None:
            out.append((e, int(e.pitch)))
        elif k and e.t - last < MIN_MELODY_STEP_S - 1e-9:
            out.append((e, seq[(k - 1) % len(seq)]))  # too soon for the next note: re-strike the current one
        else:
            out.append((e, seq[k % len(seq)]))
            k += 1
            last = e.t
    return out
