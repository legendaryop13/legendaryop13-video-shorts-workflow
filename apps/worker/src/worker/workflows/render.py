"""ffmpeg filter-graph and subtitle helpers for clip rendering.

Framing rule: tracked crop only when the ranking pass was confident about
where the subject sits; otherwise the full image is preserved on a blurred
background instead of cropping blindly.
"""

from __future__ import annotations

from pathlib import Path

from worker.workflows.ranking import TranscriptSegment


def output_dimensions(ratio: float) -> tuple[int, int]:
    if ratio < 0.99:
        width, height = 1080, 1080 / ratio
    elif ratio > 1.01:
        width, height = 1920, 1920 / ratio
    else:
        width, height = 1080, 1080
    return int(width) // 2 * 2, int(height) // 2 * 2


def build_filter_graph(
    framing_mode: str,
    ratio: float,
    source_width: int,
    source_height: int,
    subject_center: float | None,
    ass_path: str | None,
) -> str:
    """Return the -filter_complex chain, ending in the [vout] label."""

    out_w, out_h = output_dimensions(ratio)
    source_ratio = (
        source_width / source_height if source_width and source_height else ratio
    )

    if framing_mode == "tracked" and ratio < source_ratio and source_height:
        crop_w = int(source_height * ratio) // 2 * 2
        center = subject_center if subject_center is not None else 0.5
        x_expr = f"clip({center:.4f}*iw-{crop_w // 2},0,iw-{crop_w})"
        video = f"[0:v]crop={crop_w}:ih:{x_expr}:0,scale={out_w}:{out_h}"
    elif framing_mode == "tracked" and ratio >= source_ratio and source_width:
        crop_h = int(source_width / ratio) // 2 * 2
        video = f"[0:v]crop=iw:{crop_h}:0:(ih-{crop_h})/2,scale={out_w}:{out_h}"
    else:
        video = (
            f"[0:v]split=2[bgsrc][fgsrc];"
            f"[bgsrc]scale={out_w}:{out_h}:force_original_aspect_ratio=increase,"
            f"crop={out_w}:{out_h},gblur=sigma=24[bg];"
            f"[fgsrc]scale={out_w}:{out_h}:force_original_aspect_ratio=decrease[fg];"
            f"[bg][fg]overlay=(W-w)/2:(H-h)/2"
        )

    label = "[vout]"
    if ass_path:
        video += f",ass={_escape_filter_path(ass_path)}"
    video += label
    return video


def _escape_filter_path(path: str) -> str:
    escaped = path.replace("\\", "/").replace(":", "\\:").replace("'", "\\'")
    return f"'{escaped}'"


def _format_ass_time(seconds: float) -> str:
    seconds = max(seconds, 0.0)
    hours = int(seconds // 3600)
    minutes = int((seconds % 3600) // 60)
    rest = seconds % 60
    return f"{hours}:{minutes:02d}:{rest:05.2f}"


def write_subtitle_file(
    path: Path, segments: list[TranscriptSegment], res_x: int = 1080, res_y: int = 1920
) -> None:
    """Write a minimal bottom-centered ASS subtitle file for one clip."""

    lines = [
        "[Script Info]",
        "ScriptType: v4.00+",
        "WrapStyle: 0",
        f"PlayResX: {res_x}",
        f"PlayResY: {res_y}",
        "",
        "[V4+ Styles]",
        "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding",
        "Style: Default,DejaVu Sans,54,&H00FFFFFF,&H00FFFFFF,&H00101010,&H80000000,-1,0,0,0,100,100,0,0,1,3,1,2,60,60,150,1",
        "",
        "[Events]",
        "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text",
    ]
    for segment in segments:
        text = segment.text.strip().replace("\n", " ")
        if not text:
            continue
        lines.append(
            f"Dialogue: 0,{_format_ass_time(segment.start)},{_format_ass_time(segment.end)},"
            f"Default,,0,0,0,,{text}"
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
