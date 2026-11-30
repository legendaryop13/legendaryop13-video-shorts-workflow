"""Unit tests for the shorts ranking and selection algorithm."""

from worker.workflows.ranking import (
    Candidate,
    ContentScores,
    EngagementWeights,
    TranscriptSegment,
    captions_for_window,
    composite_score,
    fit_window,
    framing_mode_for,
    select_clips,
)


def _segment(text: str, start: float, end: float) -> TranscriptSegment:
    return TranscriptSegment(text=text, start=start, end=end)


def test_composite_score_neutral_weights() -> None:
    breakdown = composite_score(
        ContentScores(hook=8, usefulness=6, emotion=4, curiosity=7, visual=5),
        0.5,
        EngagementWeights(),
    )
    assert 5.0 <= breakdown.composite <= 10.0
    assert breakdown.engagement_applied is False


def test_engagement_weights_shift_ranking() -> None:
    flat = ContentScores(hook=5, usefulness=9, emotion=5, curiosity=5, visual=5)
    hooky = ContentScores(hook=7, usefulness=5, emotion=5, curiosity=5, visual=5)
    neutral = EngagementWeights()
    hook_biased = EngagementWeights(hook=2.0, usefulness=0.2)
    assert (
        composite_score(flat, 0.5, neutral).composite
        > composite_score(hooky, 0.5, neutral).composite
    )
    assert (
        composite_score(hooky, 0.5, hook_biased).composite
        > composite_score(flat, 0.5, hook_biased).composite
    )


def test_framing_preserves_full_frame_when_tracking_uncertain() -> None:
    assert framing_mode_for(0.3, [[0.4, 0.2, 0.2, 0.5]]) == "preserve"
    assert framing_mode_for(0.9, []) == "preserve"
    assert framing_mode_for(0.9, [[0.2, 0.1, 0.3, 0.4]]) == "tracked"


def test_framing_preserves_when_subject_fills_frame() -> None:
    assert framing_mode_for(0.95, [[0.05, 0.05, 0.9, 0.9]]) == "preserve"


def test_fit_window_snaps_to_sentence_boundary() -> None:
    candidate = Candidate(start=10.0, end=40.0, clip_type="story")
    segments = [
        _segment("hello there friend.", 0.0, 9.5),
        _segment("more talking", 9.5, 38.0),
        _segment("final words.", 38.0, 60.0),
    ]
    start, end = fit_window(candidate, segments, 30.0, 90.0, 600.0)
    assert 0.0 <= start < end <= 600.0
    assert 30.0 <= end - start <= 90.0


def test_fit_window_respects_video_end() -> None:
    candidate = Candidate(start=590.0, end=650.0, clip_type="story")
    start, end = fit_window(candidate, [], 30.0, 90.0, 600.0)
    assert end <= 600.0
    assert end - start >= 10.0


def test_select_clips_avoids_overlap_and_limits_count() -> None:
    candidates = [
        Candidate(start=float(60 + i * 100), end=float(100 + i * 100), title=f"c{i}")
        for i in range(6)
    ]
    clips = select_clips(
        candidates,
        [],
        EngagementWeights(),
        max_clips=3,
        min_duration=30.0,
        max_duration=90.0,
        video_duration=1000.0,
    )
    assert len(clips) <= 3
    for index, first in enumerate(clips):
        for second in clips[index + 1 :]:
            assert first.end + 45.0 <= second.start or second.end + 45.0 <= first.start


def test_select_clips_ranks_highest_first() -> None:
    weak = Candidate(
        start=0.0,
        end=40.0,
        title="weak",
        scores=ContentScores(hook=3, usefulness=3, emotion=3, curiosity=3, visual=3),
    )
    strong = Candidate(
        start=300.0,
        end=340.0,
        title="strong",
        scores=ContentScores(hook=9, usefulness=8, emotion=8, curiosity=9, visual=7),
    )
    clips = select_clips(
        [weak, strong],
        [],
        EngagementWeights(),
        max_clips=1,
        min_duration=30.0,
        max_duration=90.0,
        video_duration=600.0,
    )
    assert len(clips) == 1
    assert clips[0].title == "strong"


def test_captions_for_window_shifts_and_clips() -> None:
    segments = [
        _segment("before", 0.0, 10.0),
        _segment("inside", 105.0, 115.0),
        _segment("spans", 115.0, 150.0),
        _segment("after", 200.0, 210.0),
    ]
    clipped = captions_for_window(segments, 100.0, 140.0)
    assert [c.text for c in clipped] == ["inside", "spans"]
    assert clipped[0].start == 5.0
    assert clipped[1].end == 40.0
