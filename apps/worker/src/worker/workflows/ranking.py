"""Scoring and selection algorithm for video shorts.

Pure, deterministic logic: no I/O, no clocks, no randomness. Kept separate from
the workflow so it can be unit-tested and re-weighted as engagement data arrives.

The ranking estimates hook strength and usefulness from content signals only.
It does not know the audience's preferences without engagement data: every
dimension starts from a neutral weight of 1.0, and `EngagementWeights` (fed
from real performance data) is the only thing that shifts the ranking toward
what a particular audience actually watches.
"""

from __future__ import annotations

from pydantic import BaseModel, Field


class EngagementWeights(BaseModel):
    """Multipliers per ranking dimension, learned from real engagement data.

    All 1.0 by default: with no engagement data the ranking is content-driven
    only. Push a dimension above 1.0 when your audience rewards it (for example
    `hook=1.4, emotion=1.2` after watching retention/performance stats).
    """

    hook: float = Field(default=1.0, ge=0.0, le=3.0)
    usefulness: float = Field(default=1.0, ge=0.0, le=3.0)
    emotion: float = Field(default=1.0, ge=0.0, le=3.0)
    curiosity: float = Field(default=1.0, ge=0.0, le=3.0)
    visual: float = Field(default=1.0, ge=0.0, le=3.0)


class ContentScores(BaseModel):
    """Estimated content quality of a moment, each dimension 0.0-10.0.

    These are estimates from transcript and visual analysis, not measurements
    of audience preference.
    """

    hook: float = 5.0
    usefulness: float = 5.0
    emotion: float = 5.0
    curiosity: float = 5.0
    visual: float = 5.0


class TranscriptSegment(BaseModel):
    text: str
    start: float
    end: float


class Candidate(BaseModel):
    """A proposed moment, before final window fitting."""

    start: float
    end: float
    title: str = ""
    clip_type: str = "story"
    quote: str = ""
    scores: ContentScores = Field(default_factory=ContentScores)
    energy: float = 0.5
    tracking_confidence: float = 0.0
    subject_boxes: list[list[float]] = Field(default_factory=list)
    source: str = "llm"


class ScoreBreakdown(BaseModel):
    hook: float
    usefulness: float
    emotion: float
    curiosity: float
    visual: float
    energy: float
    composite: float
    engagement_applied: bool


class SelectedClip(BaseModel):
    rank: int
    title: str
    clip_type: str
    start: float
    end: float
    duration: float
    framing_mode: str
    subject_center: float | None = None
    caption_segments: list[TranscriptSegment] = Field(default_factory=list)
    breakdown: ScoreBreakdown


NEUTRAL_NOTE = (
    "Ranking estimated hook strength and usefulness from content signals only. "
    "No engagement data was provided, so audience preferences were not applied: "
    "all ranking weights are neutral. Feed real performance data back through "
    "`engagement_weights` to personalize the ranking."
)
ENGAGED_NOTE = "Ranking applied engagement weights learned from your performance data."

_TRACKING_CONFIDENT_THRESHOLD = 0.6
_SUBJECT_FILL_MAX = 0.8


def composite_score(
    scores: ContentScores,
    energy: float,
    weights: EngagementWeights,
) -> ScoreBreakdown:
    total_weight = (
        weights.hook
        + weights.usefulness
        + weights.emotion
        + weights.curiosity
        + weights.visual
    )
    if total_weight <= 0:
        weighted = 5.0
    else:
        weighted = (
            scores.hook * weights.hook
            + scores.usefulness * weights.usefulness
            + scores.emotion * weights.emotion
            + scores.curiosity * weights.curiosity
            + scores.visual * weights.visual
        ) / total_weight
    energy_clamped = min(max(energy, 0.0), 1.0)
    adjusted = weighted * (0.85 + 0.3 * energy_clamped)
    return ScoreBreakdown(
        hook=scores.hook,
        usefulness=scores.usefulness,
        emotion=scores.emotion,
        curiosity=scores.curiosity,
        visual=scores.visual,
        energy=energy_clamped,
        composite=round(adjusted, 3),
        engagement_applied=weights != EngagementWeights(),
    )


def _sentence_boundaries(segments: list[TranscriptSegment]) -> list[float]:
    boundaries: list[float] = []
    for segment in segments:
        text = segment.text.strip()
        if not text:
            continue
        if text[-1] in ".!?…。！？":
            boundaries.append(segment.end)
    return boundaries


def fit_window(
    candidate: Candidate,
    segments: list[TranscriptSegment],
    min_duration: float,
    max_duration: float,
    video_duration: float,
) -> tuple[float, float]:
    """Snap a candidate to sentence boundaries, honoring the clip type.

    Punchy clips stay short (closer to the minimum); story or explainer clips
    stretch toward the middle of the range when the surrounding sentences carry
    the payoff. Never crosses the video's start or end.
    """

    if candidate.clip_type == "punchline":
        target = min_duration + 5.0
    else:
        target = (min_duration + max_duration) / 2.0
    target = min(max(target, min_duration), max_duration)

    start = max(0.0, candidate.start)
    end = min(video_duration, max(candidate.end, start + min_duration))

    boundaries = _sentence_boundaries(segments)
    if boundaries:
        best_start = min(boundaries + [start], key=lambda b: abs(b - start))
        if abs(best_start - start) <= 3.0:
            start = best_start

        end_candidates = [
            b
            for b in boundaries
            if start + min_duration <= b <= min(start + max_duration, video_duration)
        ]
        if end_candidates:
            end = min(end_candidates, key=lambda b: abs(b - target))
        else:
            end = min(start + target, video_duration)
    else:
        end = min(start + target, video_duration)

    if end - start < min_duration:
        end = min(video_duration, start + min_duration)
    if end - start > max_duration:
        end = start + max_duration
    return start, end


def framing_mode_for(
    tracking_confidence: float, subject_boxes: list[list[float]]
) -> str:
    """Decide tracked-crop vs full-frame preservation.

    Mixed content must not be cropped blindly: when tracking is uncertain, or
    the subject fills most of the frame so a vertical crop would cut content,
    the full image is preserved (scaled into the vertical canvas over a blurred
    background) instead.
    """

    if tracking_confidence < _TRACKING_CONFIDENT_THRESHOLD:
        return "preserve"
    usable = [box for box in subject_boxes if len(box) >= 4]
    if not usable:
        return "preserve"
    for box in usable:
        if box[2] > _SUBJECT_FILL_MAX or box[3] > _SUBJECT_FILL_MAX:
            return "preserve"
    return "tracked"


def subject_center_from(boxes: list[list[float]]) -> float | None:
    centers = [box[0] + box[2] / 2.0 for box in boxes if len(box) >= 4]
    if not centers:
        return None
    return round(sum(centers) / len(centers), 4)


def captions_for_window(
    segments: list[TranscriptSegment],
    start: float,
    end: float,
) -> list[TranscriptSegment]:
    clipped: list[TranscriptSegment] = []
    for segment in segments:
        if segment.end <= start or segment.start >= end:
            continue
        clipped.append(
            TranscriptSegment(
                text=segment.text,
                start=max(segment.start - start, 0.0),
                end=min(segment.end - start, end - start),
            )
        )
    return clipped


def select_clips(
    candidates: list[Candidate],
    segments: list[TranscriptSegment],
    weights: EngagementWeights,
    max_clips: int,
    min_duration: float,
    max_duration: float,
    video_duration: float,
    min_gap: float = 45.0,
) -> list[SelectedClip]:
    """Greedy non-overlapping selection with a minimum separation between clips."""

    scored = [
        (composite_score(candidate.scores, candidate.energy, weights), candidate)
        for candidate in candidates
    ]
    scored.sort(key=lambda item: item[0].composite, reverse=True)

    chosen: list[SelectedClip] = []
    occupied: list[tuple[float, float]] = []
    for breakdown, candidate in scored:
        if len(chosen) >= max_clips:
            break
        start, end = fit_window(
            candidate, segments, min_duration, max_duration, video_duration
        )
        if end - start < min_duration - 0.5:
            continue
        if any(
            start < other_end + min_gap and other_start - min_gap < end
            for other_start, other_end in occupied
        ):
            continue
        occupied.append((start, end))
        mode = framing_mode_for(candidate.tracking_confidence, candidate.subject_boxes)
        center = (
            subject_center_from(candidate.subject_boxes) if mode == "tracked" else None
        )
        chosen.append(
            SelectedClip(
                rank=len(chosen) + 1,
                title=candidate.title or f"Clip {len(chosen) + 1}",
                clip_type=candidate.clip_type,
                start=round(start, 2),
                end=round(end, 2),
                duration=round(end - start, 2),
                framing_mode=mode,
                subject_center=center,
                caption_segments=captions_for_window(segments, start, end),
                breakdown=breakdown,
            )
        )

    chosen.sort(key=lambda clip: clip.start)
    for index, clip in enumerate(chosen, start=1):
        clip.rank = index
    return chosen
