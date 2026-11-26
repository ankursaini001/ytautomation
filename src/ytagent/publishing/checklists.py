"""Human checklists for the steps the APIs can't do.

* ``studio_checklist`` – the one-minute YouTube Studio pass after upload: end screens and pinned comments are
  not exposed by the YouTube Data API, and the disclosure / Made for Kids toggles are worth a visual check.
* ``manual_upload_checklist`` – the full CHECKLIST.md for the manual-upload fallback used while Google's API
  compliance audit is pending (unaudited API projects can only upload private videos).
"""

from __future__ import annotations

from collections.abc import Mapping

from ytagent.db.models import Video, VideoFormat

__all__ = [
    "MFK_NO",
    "MFK_YES",
    "SYNTHETIC_NO",
    "SYNTHETIC_YES",
    "manual_upload_checklist",
    "mfk_label",
    "studio_checklist",
    "synthetic_label",
]

# Exact Studio wording, so the human picks the right radio button without interpretation.
MFK_YES = "Yes, it's made for kids"
MFK_NO = "No, it's not made for kids"
SYNTHETIC_YES = "Yes"
SYNTHETIC_NO = "No"


def mfk_label(video: Video) -> str:
    """'yes' / 'no' for Made for Kids. Raises if undecided: the human must decide explicitly first."""
    if video.made_for_kids is None:
        raise ValueError(f"video {video.id}: Made for Kids has not been decided")
    return "yes" if video.made_for_kids else "no"


def synthetic_label(video: Video) -> str:
    """'yes' / 'no' for the altered-or-synthetic-content disclosure. Raises if undecided."""
    if video.contains_synthetic_media is None:
        raise ValueError(f"video {video.id}: synthetic-media disclosure has not been decided")
    return "yes" if video.contains_synthetic_media else "no"


def _studio_url(video: Video) -> str:
    if video.youtube_video_id:
        return f"https://studio.youtube.com/video/{video.youtube_video_id}/edit"
    return "https://studio.youtube.com/"


def _related_target(video: Video, parent: Video | None) -> str:
    """Describe where the end screen / related-video link should point."""
    if video.format == VideoFormat.SHORT and video.parent_video_id:
        if parent is not None and parent.youtube_video_id:
            return f'the full video "{parent.title}" (https://youtu.be/{parent.youtube_video_id})'
        return f"the full video this Short was cut from (video #{video.parent_video_id})"
    if video.playlist_id:
        return f"the next video in this series playlist ({video.playlist_id}) or 'Best for viewer'"
    return "the next video in this series (or 'Best for viewer' if there is none yet)"


def _pinned_comment_suggestion(video: Video) -> str:
    if video.citations:
        return "Sources for everything in this video are in the description. What should we cover next?"
    return "What should we cover next? Tell us below."


def studio_checklist(video: Video, parent: Video | None = None) -> str:
    """Markdown checklist for the one-minute YouTube Studio pass after the video is uploaded.

    Args:
        video: the uploaded video.
        parent: for a Short, the long video it links to (used for the related-video target).
    """
    mfk = video.made_for_kids
    syn = video.contains_synthetic_media
    lines = [
        f"## YouTube Studio checklist (about one minute) - video #{video.id}",
        "",
        f"Open: {_studio_url(video)}",
        "",
        "The YouTube Data API can't set end screens or pinned comments, so do these by hand:",
        "",
    ]
    if video.format == VideoFormat.SHORT:
        lines.append(f"- [ ] **Related video**: link this Short to {_related_target(video, parent)}.")
    else:
        lines.append(
            f"- [ ] **End screen** (Editor -> End screen): add 'Video' pointing to {_related_target(video, parent)}, "
            "plus a Subscribe element."
        )
    lines += [
        f"- [ ] **Pinned comment**: post and pin a comment, e.g. \"{_pinned_comment_suggestion(video)}\"",
        "- [ ] **Verify disclosure**: Details -> Show more -> 'Altered or synthetic content' is "
        f"**{SYNTHETIC_YES if syn else SYNTHETIC_NO if syn is False else 'UNDECIDED - stop and decide'}**.",
        "- [ ] **Verify Made for Kids**: Audience is "
        f"**{MFK_YES if mfk else MFK_NO if mfk is False else 'UNDECIDED - stop and decide'}**.",
    ]
    if video.playlist_id:
        lines.append(f"- [ ] **Playlist**: video is in playlist `{video.playlist_id}`.")
    lines.append("")
    return "\n".join(lines)


def manual_upload_checklist(
    video: Video,
    files: Mapping[str, str],
    *,
    suggested_slot_text: str | None = None,
    parent: Video | None = None,
    cli_name: str = "ytagent",
) -> str:
    """CHECKLIST.md for the manual-upload fallback.

    Args:
        video: the approved video.
        files: logical name -> file name inside the package (keys: media, title, description, tags,
            thumbnail, captions; missing keys are skipped).
        suggested_slot_text: human-readable suggested publish time, if one was found.
        parent: for a Short, the long video it links to.
        cli_name: the CLI executable name used in the commands.
    """
    mfk_answer = MFK_YES if mfk_label(video) == "yes" else MFK_NO
    syn_answer = SYNTHETIC_YES if synthetic_label(video) == "yes" else SYNTHETIC_NO
    is_short = video.format == VideoFormat.SHORT
    media = files.get("media", "(media file)")

    steps: list[str] = [
        f"Open YouTube Studio -> **Create -> Upload videos** and select `{media}`"
        + (" (vertical, under 3 minutes: YouTube files it as a Short)." if is_short else "."),
        f"**Title**: paste the contents of `{files.get('title', 'title.txt')}` exactly.",
        f"**Description**: paste the contents of `{files.get('description', 'description.txt')}` exactly "
        "(keep the source links).",
    ]
    if "thumbnail" in files:
        steps.append(f"**Thumbnail**: upload `{files['thumbnail']}`.")
    steps.append(
        f"**Playlist**: add to playlist `{video.playlist_id}`." if video.playlist_id else "**Playlist**: none."
    )
    steps += [
        f"**Audience -> Made for Kids**: choose exactly **\"{mfk_answer}\"** (Made for Kids = {mfk_label(video)}).",
        "**Show more -> Altered or synthetic content**: choose exactly "
        f"**\"{syn_answer}\"** (\"Altered or synthetic content\" = {synthetic_label(video)}).",
        f"**Show more -> Tags**: paste `{files.get('tags', 'tags.txt')}`. "
        f"**Language**: `{video.language}`. **Category id**: `{video.category_id}`.",
    ]
    if "captions" in files:
        steps.append(
            f"**Subtitles**: Add language `{video.language}` -> Upload file -> *With timing* -> `{files['captions']}`."
        )
    steps += [
        "**Visibility**: choose **Private** and click Save. Do NOT choose Public or Schedule yet.",
        "Wait on the Checks step until **Copyright: No issues found** (this can take a few minutes). "
        "If a claim appears, stop and record a failed check in the dashboard.",
        f"Copy the video id from the Studio URL and run: `{cli_name} publish record-manual {video.id} <youtube_id>`.",
        "Open the dashboard and **confirm the copyright check** result for this video.",
        "In the dashboard, **record the manual schedule** (publish time) so the daily cap is checked; then in "
        "Studio set Visibility -> **Schedule** to exactly the same time.",
    ]
    out = [
        f"# Manual upload checklist - video #{video.id}",
        "",
        f"**{video.title}**",
        "",
        "Google's API audit is still pending, so uploads through the API would be locked to private. "
        "Upload this video by hand, following every step in order.",
        "",
    ]
    if suggested_slot_text:
        out += [f"Suggested publish slot: **{suggested_slot_text}**", ""]
    out += [f"{i}. [ ] {s}" for i, s in enumerate(steps, 1)]
    out += ["", "After it is scheduled:", "", studio_checklist(video, parent)]
    return "\n".join(out)
