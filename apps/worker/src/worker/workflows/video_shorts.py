"""Video → shorts workflow.

Accepts a source video of any length (10 minutes to 10+ hours, any language),
finds the strongest moments, and renders 30-90 second vertical shorts with
optional burned-in captions and downloadable delivery.

Pipeline: probe → transcribe → media signals → LLM moment proposals →
visual analysis → ranking & selection → render → upload for download.
All heavy or non-deterministic work lives in activities; the workflow body
only orchestrates.
"""

from __future__ import annotations

from datetime import timedelta
from typing import Literal

from mistralai import workflows
from mistralai.workflows.plugins.mistralai import get_mistral_client
from pydantic import BaseModel, Field

from worker.workflows.ranking import (
    ENGAGED_NOTE,
    NEUTRAL_NOTE,
    Candidate,
    ContentScores,
    EngagementWeights,
    ScoreBreakdown,
    SelectedClip,
    TranscriptSegment,
    select_clips,
)

TRANSCRIBE_MODEL_DEFAULT = "voxtral-mini-latest"
VISION_MODEL_DEFAULT = "pixtral-large-latest"
TEXT_MODEL_DEFAULT = "mistral-medium-latest"
AUDIO_CHUNK_SECONDS = 600
TRANSCRIPT_WINDOW_SECONDS = 1800
SHORTLIST_FACTOR = 3

ASPECT_RATIOS: dict[str, float] = {"9:16": 9 / 16, "1:1": 1.0, "16:9": 16 / 9}


class VideoShortsInput(BaseModel):
    video_url: str = Field(
        description="Direct URL to the source video (public or presigned)."
    )
    captions: bool = Field(
        default=True,
        description="Burn basic captions from the transcript into the clips.",
    )
    deliver_clips: bool = Field(
        default=True, description="Upload rendered clips and return download URLs."
    )
    dry_run: bool = Field(
        default=False, description="Rank and select only; no rendering or upload."
    )
    max_clips: int = Field(default=5, ge=1, le=10)
    clip_min_seconds: float = Field(default=30.0, ge=10.0, le=60.0)
    clip_max_seconds: float = Field(default=90.0, ge=30.0, le=180.0)
    aspect: Literal["9:16", "1:1", "16:9"] = "9:16"
    transcription_model: str = TRANSCRIBE_MODEL_DEFAULT
    vision_model: str = VISION_MODEL_DEFAULT
    text_model: str = TEXT_MODEL_DEFAULT
    engagement_weights: EngagementWeights | None = Field(
        default=None,
        description="Optional multipliers learned from your audience's real engagement data.",
    )


class ProbeResult(BaseModel):
    run_id: str
    duration: float
    width: int
    height: int
    fps: float
    has_audio: bool
    size_bytes: int
    source_path: str


class TranscriptResult(BaseModel):
    language: str | None
    segments: list[TranscriptSegment]


class MediaSignals(BaseModel):
    scene_times: list[float]
    loudness_by_second: list[float]


class LlmCandidate(BaseModel):
    start: float
    end: float
    title: str
    clip_type: Literal["punchline", "story"] = "story"
    quote: str = ""
    hook: float = Field(default=5.0, ge=0.0, le=10.0)
    usefulness: float = Field(default=5.0, ge=0.0, le=10.0)
    emotion: float = Field(default=5.0, ge=0.0, le=10.0)
    curiosity: float = Field(default=5.0, ge=0.0, le=10.0)


class ProposalBatch(BaseModel):
    candidates: list[LlmCandidate] = Field(default_factory=list)


class VisualAnalysis(BaseModel):
    visual: float = Field(default=5.0, ge=0.0, le=10.0)
    subject_boxes: list[list[float]] = Field(default_factory=list)
    tracking_confidence: float = Field(default=0.0, ge=0.0, le=1.0)


class SelectionResult(BaseModel):
    clips: list[SelectedClip]
    audience_note: str


class RenderedClip(BaseModel):
    index: int
    title: str
    start: float
    end: float
    duration: float
    framing_mode: str
    captions_burned: bool
    path: str
    breakdown: ScoreBreakdown


class ClipOutput(BaseModel):
    rank: int
    title: str
    start: float
    end: float
    duration: float
    framing_mode: str
    captions_burned: bool
    file_id: str | None = None
    download_url: str | None = None
    breakdown: ScoreBreakdown


class VideoShortsOutput(BaseModel):
    video_duration: float
    language: str | None
    clips: list[ClipOutput]
    ranked_preview: list[SelectedClip] = Field(default_factory=list)
    audience_note: str


async def _run_command(args: list[str]) -> str:
    import asyncio

    proc = await asyncio.create_subprocess_exec(
        *args,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    stdout, stderr = await proc.communicate()
    if proc.returncode != 0:
        raise RuntimeError(
            f"command failed ({proc.returncode}): {args[:3]}: {stderr.decode()[-2000:]}"
        )
    return stdout.decode()


@workflows.activity(
    sticky_to_worker=True,
    start_to_close_timeout=timedelta(hours=4),
    heartbeat_timeout=timedelta(minutes=5),
)
async def probe_source(params: VideoShortsInput, run_id: str) -> ProbeResult:
    """Download the source video (idempotent) and probe it with ffprobe."""

    import json
    import os
    from pathlib import Path

    import httpx

    workdir = Path("/tmp/shorts") / run_id
    workdir.mkdir(parents=True, exist_ok=True)
    suffix = os.path.splitext(params.video_url.split("?")[0])[1] or ".mp4"
    source = workdir / f"source{suffix}"

    if not source.exists():
        async with (
            httpx.AsyncClient(follow_redirects=True, timeout=None) as client,
            client.stream("GET", params.video_url) as response,
        ):
            response.raise_for_status()
            total = 0
            with source.open("wb") as handle:
                async for chunk in response.aiter_bytes(1024 * 1024):
                    handle.write(chunk)
                    total += len(chunk)
                    if total % (256 * 1024 * 1024) < 1024 * 1024:
                        workflows.activity_heartbeat(
                            {"stage": "download", "bytes": total}
                        )

    info = json.loads(
        await _run_command(
            [
                "ffprobe",
                "-v",
                "quiet",
                "-print_format",
                "json",
                "-show_format",
                "-show_streams",
                str(source),
            ]
        )
    )
    video_stream = next(
        (s for s in info.get("streams", []) if s.get("codec_type") == "video"), {}
    )
    audio_streams = [
        s for s in info.get("streams", []) if s.get("codec_type") == "audio"
    ]
    fps = 0.0
    if video_stream.get("avg_frame_rate"):
        num, _, den = video_stream["avg_frame_rate"].partition("/")
        if den and int(den):
            fps = int(num) / int(den)
    return ProbeResult(
        run_id=run_id,
        duration=float(info.get("format", {}).get("duration", 0.0)),
        width=int(video_stream.get("width", 0)),
        height=int(video_stream.get("height", 0)),
        fps=round(fps, 3),
        has_audio=bool(audio_streams),
        size_bytes=source.stat().st_size,
        source_path=str(source),
    )


@workflows.activity(
    sticky_to_worker=True,
    start_to_close_timeout=timedelta(hours=6),
    heartbeat_timeout=timedelta(minutes=10),
)
async def extract_transcript(
    params: VideoShortsInput, probe: ProbeResult
) -> TranscriptResult:
    """Extract audio, chunk it, and transcribe every chunk with timestamps."""

    from pathlib import Path

    from mistralai.client.models import File

    workdir = Path(probe.source_path).parent
    audio_dir = workdir / "audio"
    audio_dir.mkdir(exist_ok=True)

    if not probe.has_audio:
        return TranscriptResult(language=None, segments=[])

    await _run_command(
        [
            "ffmpeg",
            "-y",
            "-v",
            "error",
            "-i",
            probe.source_path,
            "-vn",
            "-ac",
            "1",
            "-ar",
            "16000",
            "-c:a",
            "libmp3lame",
            "-b:a",
            "64k",
            "-f",
            "segment",
            "-segment_time",
            str(AUDIO_CHUNK_SECONDS),
            str(audio_dir / "chunk_%04d.mp3"),
        ]
    )

    client = get_mistral_client()
    chunks = sorted(audio_dir.glob("chunk_*.mp3"))
    segments: list[TranscriptSegment] = []
    language: str | None = None
    for index, chunk in enumerate(chunks):
        offset = index * AUDIO_CHUNK_SECONDS
        with chunk.open("rb") as handle:
            response = await client.audio.transcriptions.complete_async(
                model=params.transcription_model,
                file=File(
                    file_name=chunk.name,
                    content=handle.read(),
                    content_type="audio/mpeg",
                ),
                timestamp_granularities=["segment"],
            )
        if response.language:
            language = response.language
        for seg in response.segments or []:
            text = (seg.text or "").strip()
            if not text:
                continue
            segments.append(
                TranscriptSegment(
                    text=text,
                    start=offset + float(seg.start or 0.0),
                    end=offset + float(seg.end or 0.0),
                )
            )
        workflows.activity_heartbeat(
            {"stage": "transcribe", "chunk": index + 1, "total": len(chunks)}
        )

    return TranscriptResult(language=language, segments=segments)


@workflows.activity(
    sticky_to_worker=True,
    start_to_close_timeout=timedelta(hours=8),
    heartbeat_timeout=timedelta(minutes=10),
)
async def compute_media_signals(
    params: VideoShortsInput, probe: ProbeResult
) -> MediaSignals:
    """Audio loudness per second and scene-change timestamps from the source."""

    import asyncio
    import re

    pts_re = re.compile(r"pts_time:([0-9.]+)")
    value_re = re.compile(r"RMS_level=(-?[0-9.]+|-inf)")

    loudness: list[float] = []
    proc = await asyncio.create_subprocess_exec(
        "ffmpeg",
        "-v",
        "info",
        "-i",
        probe.source_path,
        "-map",
        "a:0?",
        "-af",
        "aresample=8000,astats=metadata=1:reset=8000,ametadata=print:key=lavfi.astats.Overall.RMS_level:file=-",
        "-f",
        "null",
        "-",
        stdout=asyncio.subprocess.DEVNULL,
        stderr=asyncio.subprocess.PIPE,
    )
    pending_second: int | None = None
    assert proc.stderr is not None
    async for raw_line in proc.stderr:
        line = raw_line.decode(errors="replace")
        pts_match = pts_re.search(line)
        if pts_match:
            pending_second = int(float(pts_match.group(1)))
            continue
        value_match = value_re.search(line)
        if value_match and pending_second is not None:
            db = (
                -90.0 if value_match.group(1) == "-inf" else float(value_match.group(1))
            )
            while len(loudness) <= pending_second:
                loudness.append(-90.0)
            loudness[pending_second] = db
            pending_second = None
            if len(loudness) % 300 == 0:
                workflows.activity_heartbeat(
                    {"stage": "loudness", "second": len(loudness)}
                )
    await proc.wait()
    if proc.returncode != 0:
        loudness = []

    scenes: list[float] = []
    scene_re = re.compile(r"lavfi\.scene_score=([0-9.]+)")
    proc = await asyncio.create_subprocess_exec(
        "ffmpeg",
        "-v",
        "info",
        "-i",
        probe.source_path,
        "-an",
        "-vf",
        "scale=320:-2,select='gt(scene,0.30)',metadata=print:file=-",
        "-f",
        "null",
        "-",
        stdout=asyncio.subprocess.DEVNULL,
        stderr=asyncio.subprocess.PIPE,
    )
    pending_time: float | None = None
    assert proc.stderr is not None
    async for raw_line in proc.stderr:
        line = raw_line.decode(errors="replace")
        pts_match = pts_re.search(line)
        if pts_match:
            pending_time = float(pts_match.group(1))
            continue
        if scene_re.search(line) and pending_time is not None:
            scenes.append(pending_time)
            pending_time = None
            if len(scenes) % 200 == 0:
                workflows.activity_heartbeat({"stage": "scenes", "count": len(scenes)})
    await proc.wait()
    if proc.returncode != 0:
        scenes = []

    return MediaSignals(scene_times=scenes, loudness_by_second=loudness)


def _transcript_chunks(segments: list[TranscriptSegment]) -> list[str]:
    chunks: list[str] = []
    current: list[str] = []
    current_start = segments[0].start if segments else 0.0
    for segment in segments:
        if segment.start - current_start >= TRANSCRIPT_WINDOW_SECONDS and current:
            chunks.append("\n".join(current))
            current = []
            current_start = segment.start
        stamp = int(segment.start)
        current.append(f"[{stamp // 60:02d}:{stamp % 60:02d}] {segment.text}")
    if current:
        chunks.append("\n".join(current))
    return chunks


@workflows.activity(
    start_to_close_timeout=timedelta(minutes=60), heartbeat_timeout=timedelta(minutes=5)
)
async def propose_candidate_moments(
    params: VideoShortsInput, transcript: TranscriptResult
) -> list[Candidate]:
    """LLM pass over the transcript proposing candidate moments with estimated scores."""

    from mistralai.workflows.plugins.mistralai import (
        ChatCompletionRequest,
        UserMessage,
        chat_parse_to_model,
    )

    chunks = _transcript_chunks(transcript.segments)
    if not chunks:
        return []
    base_prompt = (
        "You are a short-form video editor. Below is a timestamped transcript part "
        "from a longer video (it may be in any language; respond in English).\n"
        "Pick up to 3 strongest short-form moments. clip_type 'punchline' means a self-contained "
        "punchy moment (target 30-45s); 'story' means a story or explanation with a payoff "
        "(target 60-90s). Score each dimension 0-10: hook (does the first 3 seconds grab a "
        "stranger scrolling by?), usefulness (information density, self-containedness), "
        "emotion (intensity of feeling expressed), curiosity (open loops, surprise).\n"
        "start/end are seconds within the FULL video and must not cut mid-sentence.\n\n"
        "TRANSCRIPT:\n"
    )
    candidates: list[Candidate] = []
    for index, chunk in enumerate(chunks):
        request = ChatCompletionRequest(
            model=params.text_model,
            messages=[
                UserMessage(
                    content=f"{base_prompt}(part {index + 1}/{len(chunks)})\n{chunk}"
                )
            ],
            temperature=0.2,
        )
        parsed = await chat_parse_to_model(ProposalBatch, request)
        for item in parsed.candidates:
            candidates.append(
                Candidate(
                    start=max(item.start, 0.0),
                    end=item.end,
                    title=item.title,
                    clip_type=item.clip_type,
                    quote=item.quote,
                    scores=ContentScores(
                        hook=item.hook,
                        usefulness=item.usefulness,
                        emotion=item.emotion,
                        curiosity=item.curiosity,
                        visual=5.0,
                    ),
                    source="llm",
                )
            )
        workflows.activity_heartbeat(
            {"stage": "propose", "chunk": index + 1, "total": len(chunks)}
        )
    return candidates


@workflows.activity(
    sticky_to_worker=True,
    start_to_close_timeout=timedelta(minutes=60),
    heartbeat_timeout=timedelta(minutes=5),
)
async def analyze_visual_interest(
    params: VideoShortsInput,
    probe: ProbeResult,
    candidates: list[Candidate],
) -> list[Candidate]:
    """Frame-sampling pass: visual scores plus subject tracking confidence.

    tracking_confidence is the algorithm's certainty that it knows where the
    subject sits in the frame; low confidence later forces full-frame
    preservation instead of a blind crop.
    """

    import base64
    from pathlib import Path

    from mistralai.client.models import ImageURLChunk, TextChunk
    from mistralai.workflows.plugins.mistralai import (
        ChatCompletionRequest,
        UserMessage,
        chat_parse_to_model,
    )

    workdir = Path(probe.source_path).parent
    frames_dir = workdir / "frames"
    frames_dir.mkdir(exist_ok=True)
    shortlist = sorted(
        candidates,
        key=lambda c: c.scores.hook + c.scores.usefulness,
        reverse=True,
    )[: max(params.max_clips * SHORTLIST_FACTOR, 9)]

    client = get_mistral_client()
    updated_by_key: dict[tuple[float, float], Candidate] = {}
    for index, candidate in enumerate(shortlist):
        duration = max(candidate.end - candidate.start, 1.0)
        stamps = [candidate.start + duration * factor for factor in (0.2, 0.5, 0.8)]
        content: list[ImageURLChunk | TextChunk] = [
            TextChunk(
                text=(
                    "These are frames sampled from one candidate short-form clip. "
                    "Score visual 0-10 (visual interest: faces, action, motion, on-screen text, "
                    "scene changes). Report the main subject bounding boxes in each frame as "
                    "normalized [x, y, w, h] in 0-1 coordinates (empty list if no clear subject), "
                    "and tracking_confidence 0-1: how certain are you that the same subject can be "
                    "followed across frames? Be conservative: mixed content, multiple subjects, "
                    "wide shots, or graphics-filled frames must score low confidence."
                )
            )
        ]
        for frame_index, stamp in enumerate(stamps):
            frame_path = frames_dir / f"cand_{index}_{frame_index}.jpg"
            await _run_command(
                [
                    "ffmpeg",
                    "-y",
                    "-v",
                    "error",
                    "-ss",
                    f"{stamp:.2f}",
                    "-i",
                    probe.source_path,
                    "-frames:v",
                    "1",
                    "-vf",
                    "scale=512:-2",
                    "-q:v",
                    "7",
                    str(frame_path),
                ]
            )
            encoded = base64.b64encode(frame_path.read_bytes()).decode()
            content.append(ImageURLChunk(image_url=f"data:image/jpeg;base64,{encoded}"))
        request = ChatCompletionRequest(
            model=params.vision_model,
            messages=[UserMessage(content=content)],
            temperature=0.2,
        )
        parsed = await chat_parse_to_model(VisualAnalysis, request)
        key = (round(candidate.start, 2), round(candidate.end, 2))
        updated_by_key[key] = candidate.model_copy(
            update={
                "scores": candidate.scores.model_copy(update={"visual": parsed.visual}),
                "subject_boxes": parsed.subject_boxes,
                "tracking_confidence": parsed.tracking_confidence,
                "source": "vision",
            }
        )
        workflows.activity_heartbeat(
            {"stage": "visual", "candidate": index + 1, "total": len(shortlist)}
        )

    _ = client
    return [
        updated_by_key.get((round(c.start, 2), round(c.end, 2)), c) for c in candidates
    ]


@workflows.activity(start_to_close_timeout=timedelta(minutes=10))
async def rank_and_select_clips(
    params: VideoShortsInput,
    probe: ProbeResult,
    candidates: list[Candidate],
    transcript: TranscriptResult,
    signals: MediaSignals,
) -> SelectionResult:
    """Weighted ranking and greedy selection; engagement weights apply only if provided."""

    weights = params.engagement_weights or EngagementWeights()
    for candidate in candidates:
        second = int(candidate.start)
        window = signals.loudness_by_second[second : second + 30]
        audible = [db for db in window if db > -60.0]
        if audible:
            candidate.energy = min(
                max((sum(audible) / len(audible) + 60.0) / 45.0, 0.0), 1.0
            )

    clips = select_clips(
        candidates,
        transcript.segments,
        weights,
        params.max_clips,
        params.clip_min_seconds,
        params.clip_max_seconds,
        probe.duration,
    )
    return SelectionResult(
        clips=clips,
        audience_note=ENGAGED_NOTE if params.engagement_weights else NEUTRAL_NOTE,
    )


@workflows.activity(
    sticky_to_worker=True,
    start_to_close_timeout=timedelta(hours=3),
    heartbeat_timeout=timedelta(minutes=5),
)
async def render_clips(
    params: VideoShortsInput,
    probe: ProbeResult,
    selection: SelectionResult,
) -> list[RenderedClip]:
    """Cut, reframe, and optionally caption each selected clip with ffmpeg."""

    from pathlib import Path

    from worker.workflows.render import (
        build_filter_graph,
        output_dimensions,
        write_subtitle_file,
    )

    workdir = Path(probe.source_path).parent
    out_dir = workdir / "clips"
    out_dir.mkdir(exist_ok=True)
    ratio = ASPECT_RATIOS.get(params.aspect, 9 / 16)

    rendered: list[RenderedClip] = []
    for clip in selection.clips:
        index = clip.rank
        clip_path = out_dir / f"clip_{index}.mp4"
        ass_path: Path | None = None
        out_w, out_h = output_dimensions(ratio)
        if params.captions and clip.caption_segments:
            ass_path = out_dir / f"clip_{index}.ass"
            write_subtitle_file(ass_path, clip.caption_segments, out_w, out_h)

        graph = build_filter_graph(
            framing_mode=clip.framing_mode,
            ratio=ratio,
            source_width=probe.width,
            source_height=probe.height,
            subject_center=clip.subject_center,
            ass_path=ass_path.name if ass_path else None,
        )
        await _run_command(
            [
                "ffmpeg",
                "-y",
                "-v",
                "error",
                "-ss",
                f"{clip.start:.3f}",
                "-t",
                f"{clip.duration:.3f}",
                "-i",
                probe.source_path,
                "-filter_complex",
                graph,
                "-map",
                "[vout]",
                "-map",
                "0:a?",
                "-c:v",
                "libx264",
                "-preset",
                "veryfast",
                "-crf",
                "23",
                "-c:a",
                "aac",
                "-b:a",
                "128k",
                "-movflags",
                "+faststart",
                str(clip_path),
            ]
        )
        rendered.append(
            RenderedClip(
                index=index,
                title=clip.title,
                start=clip.start,
                end=clip.end,
                duration=clip.duration,
                framing_mode=clip.framing_mode,
                captions_burned=ass_path is not None,
                path=str(clip_path),
                breakdown=clip.breakdown,
            )
        )
        workflows.activity_heartbeat(
            {"stage": "render", "clip": index, "of": len(selection.clips)}
        )
    return rendered


@workflows.activity(
    start_to_close_timeout=timedelta(minutes=30), retry_policy_max_attempts=2
)
async def upload_clips(
    params: VideoShortsInput, rendered: list[RenderedClip]
) -> list[ClipOutput]:
    """Upload rendered clips to Mistral Files and return signed download URLs."""

    from pathlib import Path

    from mistralai.client.models import File

    client = get_mistral_client()
    outputs: list[ClipOutput] = []
    for clip in rendered:
        file_id: str | None = None
        download_url: str | None = None
        if params.deliver_clips:
            path = Path(clip.path)
            uploaded = await client.files.upload_async(
                file=File(
                    file_name=path.name,
                    content=path.read_bytes(),
                    content_type="video/mp4",
                ),
            )
            file_id = uploaded.id
            signed = await client.files.get_signed_url_async(
                file_id=file_id, expiry=168
            )
            download_url = signed.url
        outputs.append(
            ClipOutput(
                rank=clip.index,
                title=clip.title,
                start=clip.start,
                end=clip.end,
                duration=clip.duration,
                framing_mode=clip.framing_mode,
                captions_burned=clip.captions_burned,
                file_id=file_id,
                download_url=download_url,
                breakdown=clip.breakdown,
            )
        )
        workflows.activity_heartbeat({"stage": "upload", "clip": clip.index})
    return outputs


@workflows.activity(
    start_to_close_timeout=timedelta(minutes=5), retry_policy_max_attempts=1
)
async def cleanup_workspace(run_id: str) -> None:
    import shutil
    from pathlib import Path

    shutil.rmtree(Path("/tmp/shorts") / run_id, ignore_errors=True)


@workflows.workflow.define(name="video_shorts", execution_timeout=timedelta(hours=24))
class VideoShortsWorkflow:
    """Turn a long video in any language into ranked, downloadable shorts."""

    @workflows.workflow.entrypoint
    async def run(self, params: VideoShortsInput) -> VideoShortsOutput:
        run_id = str(workflows.workflow.uuid4())

        probe = await probe_source(params, run_id)
        if probe.duration < params.clip_min_seconds:
            raise workflows.WorkflowError(
                f"Video is {probe.duration:.0f}s long, shorter than the minimum clip length "
                f"of {params.clip_min_seconds:.0f}s."
            )

        transcript = await extract_transcript(params, probe)
        signals = await compute_media_signals(params, probe)
        candidates = await propose_candidate_moments(params, transcript)
        if not candidates:
            candidates = _fallback_candidates(probe.duration, params.max_clips)
        candidates = await analyze_visual_interest(params, probe, candidates)

        selection = await rank_and_select_clips(
            params, probe, candidates, transcript, signals
        )
        if params.dry_run:
            await cleanup_workspace(run_id)
            return VideoShortsOutput(
                video_duration=probe.duration,
                language=transcript.language,
                clips=[],
                ranked_preview=selection.clips,
                audience_note=selection.audience_note,
            )

        rendered = await render_clips(params, probe, selection)
        clips = await upload_clips(params, rendered)
        await cleanup_workspace(run_id)
        return VideoShortsOutput(
            video_duration=probe.duration,
            language=transcript.language,
            clips=clips,
            ranked_preview=[],
            audience_note=selection.audience_note,
        )


def _fallback_candidates(duration: float, max_clips: int) -> list[Candidate]:
    """Distribute evenly spaced candidates when the transcript yields nothing."""

    span = max(duration - 120.0, 60.0)
    step = span / max(max_clips + 1, 1)
    return [
        Candidate(
            start=60.0 + i * step,
            end=60.0 + i * step + 60.0,
            title=f"Segment {i + 1}",
            clip_type="story",
            source="fallback",
        )
        for i in range(max_clips)
    ]
