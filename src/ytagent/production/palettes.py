"""Named colour palettes for kid-friendly satisfying videos.

Each palette names its colours in plain words a 3-10 year old knows ("red", "sky blue"), because the learning layer
says and shows them. Object colours are chosen to stay distinct from each other and readable on the background.
"""

from __future__ import annotations

from ytagent.production.spec import Palette


def _p(name: str, bg: list[str], cols: list[tuple[str, str]], accent: str = "#FFFFFF", text: str = "#FFFFFF",
       ) -> Palette:
    return Palette(name=name, background=bg, colors=[c for c, _ in cols], color_names=[n for _, n in cols],
                   accent=accent, text=text)


PALETTES: dict[str, Palette] = {p.name: p for p in [
    _p("rainbow_night", ["#1B2250", "#0B0F24"], [
        ("#FF4D4D", "red"), ("#FF9F1C", "orange"), ("#FFE14D", "yellow"), ("#3DDC84", "green"),
        ("#4D9DFF", "blue"), ("#A66CFF", "purple")]),
    _p("candy_pastel", ["#3B2A5C", "#22183A"], [
        ("#FF8FC7", "pink"), ("#7FE0C2", "mint green"), ("#FFE27A", "yellow"), ("#C3A6FF", "lilac"),
        ("#8FD3FF", "sky blue")], accent="#FFE9F3"),
    _p("ocean", ["#0E3B5C", "#06213A"], [
        ("#3FE0D0", "turquoise"), ("#FF7F6B", "coral"), ("#FFD447", "yellow"), ("#9CF2C4", "sea green"),
        ("#F5FBFF", "white")], accent="#BDEBFF"),
    _p("sunset", ["#2B1B47", "#5A2A5E", "#74304F"], [
        ("#FFC93C", "gold"), ("#FF9A52", "orange"), ("#FF85A1", "pink"), ("#C79BFF", "purple"),
        ("#FFF1D6", "cream")], accent="#FFE3C2"),
    _p("fruit_basket", ["#12281E", "#0A1A12"], [
        ("#FF4F5E", "red"), ("#A8E05F", "lime green"), ("#FFE066", "yellow"), ("#5B7CFA", "blue"),
        ("#B565E0", "purple")], accent="#E8FFE0"),
    _p("primary", ["#1D1D2C", "#101018"], [
        ("#F94144", "red"), ("#FFD23F", "yellow"), ("#3A86FF", "blue"), ("#43AA8B", "green")]),
    _p("galaxy", ["#0B0420", "#1A0B3D"], [
        ("#FF6EC7", "pink"), ("#2EE6F6", "cyan"), ("#B6FF4D", "lime green"), ("#FFA23A", "orange"),
        ("#FFFFFF", "white")], accent="#D9C8FF"),
    _p("neon", ["#07070F", "#121226"], [
        ("#39FF14", "green"), ("#FF2E97", "pink"), ("#1F8BFF", "blue"), ("#FFF01F", "yellow"),
        ("#FF7A00", "orange")]),
    _p("ice_cream", ["#FFF4E6", "#FFE1EC"], [
        ("#FF5C8A", "pink"), ("#22B39A", "mint green"), ("#8B5A3C", "brown"), ("#4F6BDE", "blue"),
        ("#F2B705", "yellow")], accent="#6B4E71", text="#3A2E5C"),
    _p("kinetic_sand", ["#F6EBDD", "#E7D5BF"], [
        ("#F28FAD", "pink"), ("#6FB7E0", "blue"), ("#6DBF3A", "green"), ("#E8B800", "yellow"),
        ("#B497D6", "purple")], accent="#8A6F55", text="#4A3B2C"),
    _p("slime_lab", ["#2C2A4A", "#1B1A33"], [
        ("#7CF7E8", "aqua"), ("#FF9CEE", "pink"), ("#B8FF8C", "green"), ("#FFF38C", "yellow"),
        ("#B9A8FF", "purple")], accent="#E6E1FF"),
    _p("autumn", ["#3A2618", "#21150C"], [
        ("#F2862E", "orange"), ("#F5CF4A", "gold"), ("#E8384F", "red"), ("#8DBF5E", "green")],
       accent="#FFE8CC"),
]}


def get_palette(name: str) -> Palette:
    try:
        return PALETTES[name].model_copy(deep=True)
    except KeyError:
        raise KeyError(f"unknown palette {name!r}; known: {sorted(PALETTES)}") from None


def light_background(p: Palette) -> bool:
    from ytagent.production.draw import relative_luminance

    return sum(relative_luminance(c) for c in p.background) / len(p.background) > 0.4
