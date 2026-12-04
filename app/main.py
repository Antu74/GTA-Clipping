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
from .gemini_judge import judge as gemini_judge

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
        db.update_attempt(video["id"], "no_moments", "No caption/heatmap windows passed the event-signal threshold")
        return

    is_stream = video.get("source_type") == "live_replay"
    max_clips = max(1, int(CFG.get("clip", {}).get("clips_per_video", 5)))
    max_candidates = max(max_clips, int(CFG.get("detector", {}).get("gemini_max_candidates", 10)))
    sections = []
    review_items = []

    try:
        # Download and locally screen the selected windows first. Keep each
        # section available until one single video-level Gemini review finishes.
        for index, window in enumerate(windows, 1):
            temp_dir = None
            try:
                section, temp_dir = download_section(video, window["start"], window["end"], index)
                section_duration = media_duration(section)
                logging.info(
                    "Screening section %d/%d (%.1f minutes)",
                    index, len(windows), section_duration / 60
                )
                candidates, transcript = analyze(section, transcript_hint=window.get("captions"))

                if window.get("heatmap_center") is not None:
                    center = float(window["heatmap_center"]) - float(window["start"])
                    target = 35.0
                    start = max(0.0, center - target / 2.0)
                    end = min(section_duration, start + target)
                    if end - start < target:
                        start = max(0.0, end - target)
                    candidates.append(Segment(
                        start=start,
                        end=end,
                        category="epic",
                        score=20.0 + float(window.get("heatmap_value", 0.0)) * 10.0,
                        reason=f"YouTube Most Replayed peak (engagement={float(window.get('heatmap_value', 0.0)):.2f})",
                    ))

                # Keep up to two distinct local candidates per section. Gemini
                # then compares candidates across the whole source video.
                local = sorted(candidates, key=lambda c: c.score, reverse=True)
                distinct = []
                for candidate in local:
                    center = (candidate.start + candidate.end) / 2.0
                    if any(abs(center - (x.start + x.end) / 2.0) < 18 for x in distinct):
                        continue
                    distinct.append(candidate)
                    if len(distinct) >= 2:
                        break

                sections.append({
                    "path": section,
                    "temp_dir": temp_dir,
                    "duration": section_duration,
                    "window": window,
                    "transcript": transcript,
                })
                temp_dir = None  # ownership transferred to sections

                for candidate in distinct:
                    review_items.append({
                        "video": section,
                        "candidate": candidate,
                        "transcript": transcript,
                        "source_offset": float(window["start"]),
                        "section_duration": section_duration,
                        "window_reason": window.get("reason", ""),
                    })
            except Exception:
                logging.exception("Section %d failed during screening for %s", index, video["id"])
            finally:
                if temp_dir:
                    shutil.rmtree(temp_dir, ignore_errors=True)

        if not review_items:
            db.update_attempt(video["id"], "failed", "No candidate moments survived local screening; source remains retryable")
            logging.info("No candidates to review for %s", video["title"])
            return

        # One multimodal Gemini request compares candidates from all downloaded
        # sections. It returns several independently approved moments, not just
        # one winner per section.
        review_items = sorted(
            review_items,
            key=lambda item: item["candidate"].score,
            reverse=True
        )[:max_candidates]

        logging.info(
            "Video-level review: sending %d candidates from %d sections to Gemini in one request",
            len(review_items), len(sections)
        )
        gemini = gemini_judge(review_items)

        if gemini is not None:
            if gemini.get("error"):
                db.update_attempt(video["id"], "failed", "Gemini review failed; no clips exported to avoid unverified selections")
                logging.error("Gemini review failed; refusing unverified clips for %s", video["title"])
                return
            selected_indices = gemini.get("selected_indices", [])
            if not selected_indices:
                db.update_attempt(video["id"], "no_clips", "Gemini rejected all candidates as insufficiently entertaining")
                logging.info("Gemini rejected all candidates for %s", video["title"])
                return
        elif GEMINI_API_KEY:
            db.update_attempt(video["id"], "failed", "Gemini was configured but unavailable; no unverified clips exported")
            logging.error("Gemini unavailable; refusing unverified clips for %s", video["title"])
            return
        else:
            # Explicit local-only fallback when no Gemini key is configured.
            selected_indices = list(range(min(max_clips, len(review_items))))
            logging.warning("GEMINI_API_KEY is absent; using local ranking fallback")

        created = 0
        for candidate_index in selected_indices:
            if created >= max_clips:
                break
            if candidate_index < 0 or candidate_index >= len(review_items):
                continue

            item = review_items[candidate_index]
            candidate = item["candidate"]
            section = item["video"]
            transcript = item["transcript"]
            text = transcript_for_window(transcript, candidate.start, candidate.end)

            result = (gemini.get("results", {}).get(str(candidate_index), {}) if gemini else {})
            category = result.get("category", candidate.category)
            score = float(result.get("confidence", candidate.score))
            reason = result.get("reason", candidate.reason)
            if gemini:
                candidate.category = category
                candidate.score = score
                candidate.reason = "Gemini video-level review: " + reason
            else:
                category, score, reason = classify(section, candidate, text)

            export_segment = _context_segment(candidate, item["section_duration"], is_stream)
            export_segment.category = category
            export_segment.score = score
            export_segment.reason = f"{reason}; source section: {item['window_reason']}"

            out, meta = make_clip(
                section, video, export_segment, text,
                source_offset=item["source_offset"],
            )
            db.add_clip(
                video["id"],
                item["source_offset"] + export_segment.start,
                item["source_offset"] + export_segment.end,
                category, score, str(out), str(meta),
            )
            created += 1
            logging.info(
                "Created approved clip %d/%d: %s | event=%s-%s | output=%s-%s",
                created, max_clips, out,
                format_timestamp(item["source_offset"] + candidate.start),
                format_timestamp(item["source_offset"] + candidate.end),
                format_timestamp(item["source_offset"] + export_segment.start),
                format_timestamp(item["source_offset"] + export_segment.end),
            )

        if created == 0:
            db.update_attempt(video["id"], "no_clips", "No candidate passed the final quality review")
            return

        db.mark_video(video)
        logging.info("Finished %s | %s | clips=%d", video["channel_name"], video["title"], created)
    finally:
        for section in sections:
            if section.get("temp_dir"):
                shutil.rmtree(section["temp_dir"], ignore_errors=True)


def cycle():
    videos = configured_videos()
    if not videos:
        logging.info("No new matching videos/replays in the configured channels.")
        return
    logging.info("Discovered %d eligible sources across all configured creators", len(videos))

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
