import logging
import time
import shutil
import subprocess
import sys

from .settings import POLL_MINUTES, CFG, GEMINI_API_KEY
from . import db
from .youtube import configured_videos
from .clip_only import prepare_sections, download_section
from .analyzer import analyze, CATEGORIES, Segment
from .clipper import make_clip, format_timestamp
from .semantic import classify
from .gemini_judge import judge as gemini_judge, service_unavailable as gemini_service_unavailable

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)


def transcript_for_window(transcript, start, end):
    return " ".join(
        s["text"] for s in transcript
        if s["end"] >= start and s["start"] <= end
    )


def media_duration(path):
    raw = subprocess.check_output([
        "ffprobe", "-v", "error", "-show_entries", "format=duration",
        "-of", "default=noprint_wrappers=1:nokey=1", str(path)
    ], text=True)
    return float(raw.strip())


def _context_segment(candidate, section_duration, is_stream):
    cfg = CFG.get("clip", {})
    if is_stream:
        target = float(cfg.get("stream_output_seconds", 240))
        target = max(180.0, min(300.0, target))
    else:
        target = float(cfg.get("video_output_seconds", 40))
        target = max(15.0, min(60.0, target))

    center = (candidate.start + candidate.end) / 2.0
    start = max(0.0, center - target / 2.0)
    end = min(section_duration, start + target)
    if end - start < target:
        start = max(0.0, end - target)
    return Segment(
        start=start,
        end=end,
        category=candidate.category,
        score=candidate.score,
        reason=candidate.reason,
    )


def process_video(video):
    if GEMINI_API_KEY and gemini_service_unavailable():
        logging.warning("Skipping source because Gemini is temporarily unavailable; source remains eligible for a later run.")
        return
    if not db.begin_attempt(video):
        logging.info("Already processed; skipping: %s | %s", video["channel_name"], video["title"])
        return

    logging.info(
        "Processing %s | views=%s | %s | %s",
        video["source_type"], f'{video.get("view_count", 0):,}',
        video["channel_name"], video["title"],
    )

    windows, status = prepare_sections(video, CATEGORIES)
    if status == "no_captions":
        db.update_attempt(video["id"], "no_captions", "No usable captions; full source was not downloaded")
        return
    if not windows:
        db.update_attempt(video["id"], "no_moments", "No caption seed windows passed the event-signal threshold")
        return

    created = 0
    is_stream = video.get("source_type") == "live_replay"
    max_clips = max(1, int(CFG.get("clip", {}).get("clips_per_video", 5)))

    for index, window in enumerate(windows, 1):
        if created >= max_clips:
            break
        temp_dir = None
        try:
            section, temp_dir = download_section(video, window["start"], window["end"], index)
            section_duration = media_duration(section)
            logging.info(
                "Analyzing section %d/%d (%.1f minutes)", index, len(windows), section_duration / 60
            )
            candidates, transcript = analyze(section, transcript_hint=window.get("captions"))

            # If YouTube supplied a Most Replayed peak, make that exact viewer-
            # engagement peak a first-class candidate. This prevents the local
            # speech/motion detector from replacing a proven audience-interest
            # signal with a boring keyword match.
            if window.get("heatmap_center") is not None:
                center = float(window["heatmap_center"]) - float(window["start"])
                target = 35.0
                start = max(0.0, center - target / 2.0)
                end = min(section_duration, start + target)
                if end - start < target:
                    start = max(0.0, end - target)
                heat_candidate = Segment(
                    start=start,
                    end=end,
                    category="epic",
                    score=20.0 + float(window.get("heatmap_value", 0.0)) * 10.0,
                    reason=f"YouTube Most Replayed peak (engagement={float(window.get('heatmap_value', 0.0)):.2f})",
                )
                candidates = [heat_candidate] + [
                    c for c in candidates
                    if abs(((c.start + c.end) / 2.0) - center) > 20.0
                ]

            if not candidates:
                logging.info("Section %d had no high-confidence moments; discarding it.", index)
                continue

            # Local detector creates candidates; Gemini is the final editor when
            # GEMINI_API_KEY is configured. It sees frames + transcript and can
            # reject routine driving/talking that keyword heuristics cannot.
            gemini = gemini_judge(section, candidates, transcript)

            # Quality gate: when Gemini is configured, never publish a clip
            # using the heuristic-only fallback after a Gemini/API failure.
            # Keyword/audio spikes can identify candidate moments, but cannot
            # reliably confirm that the gameplay itself is worth watching.
            if GEMINI_API_KEY and gemini is None:
                logging.warning(
                    "Gemini did not return a verdict for section %d; rejecting this section "
                    "instead of using the local-only fallback. It can be retried next run.",
                    index,
                )
                break

            if gemini and gemini.get("reject"):
                logging.info("Gemini rejected all candidates in section %d (confidence %.1f); discarding section.", index, gemini.get("confidence", 0))
                continue
            if gemini:
                best = candidates[gemini["index"]]
                best.category = gemini["category"]
                best.score = gemini["confidence"]
                best.reason = "Gemini visual/text judge: " + gemini["reason"]
                logging.info("Gemini selected candidate %d/%d: %s", gemini["index"] + 1, len(candidates), gemini["reason"])
            else:
                best = candidates[0]

            text = transcript_for_window(transcript, best.start, best.end)
            category, score, reason = classify(section, best, text)
            if gemini:
                category, score, reason = best.category, best.score, best.reason
            export_segment = _context_segment(best, section_duration, is_stream)
            export_segment.category = category
            export_segment.score = score
            export_segment.reason = f"{reason}; source section: {window.get('reason', '')}"

            out, meta = make_clip(
                section, video, export_segment, text,
                source_offset=float(window["start"]),
            )
            db.add_clip(
                video["id"],
                float(window["start"]) + export_segment.start,
                float(window["start"]) + export_segment.end,
                category, score, str(out), str(meta),
            )
            created += 1
            logging.info(
                "Created AI-centered clip %d/%d: %s | event=%s-%s | output=%s-%s",
                created, max_clips, out,
                format_timestamp(float(window["start"]) + best.start),
                format_timestamp(float(window["start"]) + best.end),
                format_timestamp(float(window["start"]) + export_segment.start),
                format_timestamp(float(window["start"]) + export_segment.end),
            )
        except Exception as exc:
            logging.exception("Selected section %d failed for %s; continuing", index, video["id"])
            # Section-level failures are temporary/partial failures. Keep the
            # source eligible for a later retry unless another section succeeds.
            continue
        finally:
            if temp_dir:
                shutil.rmtree(temp_dir, ignore_errors=True)

    if created == 0:
        db.update_attempt(video["id"], "failed", "No clips were created; source will be eligible for a later retry")
        logging.info("No suitable moments found for %s; leaving source retryable", video["title"])
        return

    db.mark_video(video)
    logging.info("Finished %s | %s | clips=%d", video["channel_name"], video["title"], created)

def cycle():
    videos = configured_videos()
    if not videos:
        logging.info("No new matching videos/replays in the configured channels.")
        return
    logging.info("Discovered %d eligible sources across all configured creators", len(videos))

    # Work in creator-interleaved priority order. We stop before the GitHub
    # Actions step timeout so the database/artifacts have time to be saved.
    max_sources = max(1, int(CFG.get("worker", {}).get("max_source_videos_per_cycle", 20)))
    max_cycle_seconds = max(30, int(CFG.get("worker", {}).get("max_cycle_minutes", 135))) * 60
    cycle_started = time.monotonic()
    for video in videos[:max_sources]:
        if time.monotonic() - cycle_started >= max_cycle_seconds:
            logging.info("Cycle time budget reached; remaining sources will be picked up next run.")
            break
        try:
            process_video(video)
        except Exception as exc:
            # Do not permanently consume a source because of a transient
            # downloader/FFmpeg/Gemini/programming failure. The attempt row
            # remains as a record, but begin_attempt() can retry it next cycle.
            db.update_attempt(video["id"], "failed", str(exc)[:1000])
            logging.exception("Failed source (recorded; will retry on a later cycle): %s", video["url"])


if __name__ == "__main__":
    logging.info("GTA6 Auto Clipper started.")

    if "--once" in sys.argv:
        logging.info("Running one cycle for GitHub Actions.")
        try:
            cycle()
        except Exception:
            logging.exception("Worker cycle failed.")
        logging.info("One-cycle run completed. Exiting.")
    else:
        logging.info("Poll interval: %s minutes", POLL_MINUTES)
        while True:
            try:
                cycle()
            except Exception:
                logging.exception("Worker cycle failed; retrying next cycle.")
            time.sleep(POLL_MINUTES * 60)
