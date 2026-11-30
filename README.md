# video-shorts-workflow

A Mistral Workflow that turns any long video (10 minutes to 10+ hours, in any
language) into short, ranked, downloadable clips (30-90 seconds) with optional
burned-in captions.

## The workflow: `video_shorts`

Pipeline:

1. **Probe** — downloads the source video and reads its duration, resolution,
   and audio streams with ffprobe.
2. **Transcribe** — extracts the audio track, chunks it, and transcribes each
   chunk with Mistral audio transcription (language auto-detected), keeping
   segment timestamps.
3. **Media signals** — per-second audio loudness and scene-change timestamps
   via ffmpeg.
4. **Moment proposals** — an LLM pass over timestamped transcript windows
   proposes candidate moments and estimates `hook`, `usefulness`, `emotion`,
   and `curiosity` (0-10 each).
5. **Visual analysis** — samples frames for shortlisted candidates with a
   vision model, which scores visual interest and reports subject bounding
   boxes plus a conservative `tracking_confidence`.
6. **Ranking & selection** — a weighted, greedy algorithm picks non-overlapping
   windows (30-90s), snaps cuts to sentence boundaries, and picks the clip type
   (punchline vs story).
7. **Render** — ffmpeg cuts and reframes each clip to the target aspect.
8. **Deliver** — uploads clips and returns signed download URLs (when
   `deliver_clips` is on).

### Framing rule: never crop blindly

Framing tracks the subject only when tracking is confident. On mixed content —
several subjects, wide shots, graphics, or a subject filling most of the frame —
the full image is preserved (scaled over a blurred background) instead of being
cropped. See `apps/worker/src/worker/workflows/ranking.py::framing_mode_for`.

### Ranking and engagement data

The ranking estimates hook strength and usefulness from content signals only.
It does **not** know the audience's preferences without engagement data: all
weights start neutral, and the output states this explicitly. Feed real
performance data back through `engagement_weights` to personalize the ranking:

```json
{"engagement_weights": {"hook": 1.4, "emotion": 1.2}}
```

## Input

```json
{
  "video_url": "https://example.com/video.mp4",
  "captions": true,
  "deliver_clips": true,
  "dry_run": false,
  "max_clips": 5,
  "clip_min_seconds": 30,
  "clip_max_seconds": 90,
  "aspect": "9:16",
  "engagement_weights": null
}
```

With `dry_run: true` the workflow returns the ranked selection (titles, time
ranges, score breakdowns) without rendering or uploading anything — a free
preview of what would be cut.

## Output

Each clip carries its rank, title, time range, framing mode (`tracked` or
`preserve`), whether captions were burned in, the full score breakdown, and a
signed `download_url` (valid 7 days) when delivered.

## Local development

```bash
uv sync --all-packages
cd apps/worker && uv run --all-packages pytest tests/test_ranking.py tests/test_discovery.py
```

The worker image installs ffmpeg from `deploy/docker/worker-packages/video-shorts.txt`.
