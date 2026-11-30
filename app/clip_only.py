
from pathlib import Path
import html
import logging
import re
import shutil
import tempfile

import yt_dlp
from yt_dlp.utils import download_range_func
from yt_dlp.networking.impersonate import ImpersonateTarget

from .settings import DOWNLOADS, CFG, YOUTUBE_COOKIES_FILE


_TIME = re.compile(
    r"(?:(\d{2,}):)?(\d{2}):(\d{2})[.,](\d{3})"
)


def _seconds(value):
    m = _TIME.search(value.strip())
    if not m:
        return None

    return (
        int(m.group(1) or 0) * 3600
        + int(m.group(2)) * 60
        + int(m.group(3))
        + int(m.group(4)) / 1000.0
    )


def _read_vtt(path):
    cues = []
    raw = path.read_text(encoding="utf-8", errors="ignore")

    for block in re.split(r"\n\s*\n", raw):
        lines = [x.strip() for x in block.splitlines() if x.strip()]

        idx = next(
            (i for i, line in enumerate(lines) if "-->" in line),
            None
        )

        if idx is None:
            continue

        timing = lines[idx].split("-->")

        if len(timing) != 2:
            continue

        start = _seconds(timing[0])
        end = _seconds(timing[1].split()[0])

        if start is None or end is None or end <= start:
            continue

        text = " ".join(lines[idx + 1:])
        text = re.sub(r"<[^>]+>", " ", text)
        text = html.unescape(re.sub(r"\s+", " ", text)).strip()

        if text:
            cues.append({
                "start": start,
                "end": end,
                "text": text
            })

    return cues


def _fetch_captions(video):
    # Captions are analysis input, not output.
    # Keep them in a temporary folder.
    temp_root = Path(
        tempfile.mkdtemp(
            prefix=f"captions_{video['id']}_",
            dir=str(DOWNLOADS)
        )
    )

    try:
        opts = {
            "skip_download": True,
            "writesubtitles": True,
            "writeautomaticsub": True,
            "subtitleslangs": ["en.*", "hi.*", "en", "hi"],
            "subtitlesformat": "vtt/best",
            "outtmpl": str(
                temp_root / "%(id)s.%(language)s.%(ext)s"
            ),
            "quiet": True,
            "no_warnings": True,
            "ignoreerrors": True,
            "noplaylist": True,
            "socket_timeout": 90,
            "retries": 5,
            "extractor_retries": 5,
            "js_runtimes": {"deno": {}},
        }

        if YOUTUBE_COOKIES_FILE:
            opts["cookiefile"] = YOUTUBE_COOKIES_FILE

        opts["impersonate"] = ImpersonateTarget.from_str("chrome")

        with yt_dlp.YoutubeDL(opts) as ydl:
            ydl.download([video["url"]])
        cues = []
        for path in sorted(temp_root.glob("*.vtt")):
            cues.extend(_read_vtt(path))
        unique = {}

        for cue in cues:
            key = (
                round(cue["start"], 1),
                round(cue["end"], 1),
                cue["text"].lower()
            )
            unique[key] = cue

        return sorted(
            unique.values(),
            key=lambda c: c["start"]
        )

    finally:
        shutil.rmtree(temp_root, ignore_errors=True)


def _cue_score(text, categories):
    low = text.lower()

    # Strong phrases only; generic words are intentionally excluded.
    score, hits = 0.0, []

    for category, words in categories.items():
        found = [word for word in words if word in low]

        if found:
            score += sum(
                2.4 if len(w.split()) > 1 else 1.0
                for w in found
            )
            hits.append((category, found))

    return score, hits


def _select_windows(cues, duration, is_stream, categories, heatmap=None):
    cfg = CFG.get("clip", {})

    count = max(
        1,
        int(cfg.get("clips_per_video", 3))
    )

    window = int(
        CFG.get("download", {}).get(
            "stream_section_seconds" if is_stream
            else "video_section_seconds",
            240 if is_stream else 40
        )
    )

    window = (
        max(180, min(window, 300))
        if is_stream
        else max(30, min(window, 60))
    )

    detector = CFG.get("detector", {})

    seed_threshold = float(
        detector.get("caption_seed_score", 2.4)
    )

    # YouTube's "Most Replayed" heatmap is a strong engagement signal.
    # It is not a view-count metric: it shows where viewers rewatched parts of
    # the video. Prefer those peaks, then use captions/audio/visual analysis
    # inside the downloaded window to decide whether the moment is actually
    # clip-worthy.
    heat_candidates = []
    if heatmap:
        points = []
        for point in heatmap:
            try:
                start_time = float(point.get("start_time", 0))
                end_time = float(point.get("end_time", start_time))
                value = float(point.get("value", 0))
            except (AttributeError, TypeError, ValueError):
                continue
            if end_time > start_time and value > 0:
                points.append((start_time, end_time, value))

        for start_time, end_time, value in sorted(points, key=lambda x: x[2], reverse=True):
            center = (start_time + end_time) / 2.0
            start = max(0.0, min(max(0.0, duration - window), center - window / 2))
            end = min(duration, start + window)
            if any(
                abs(((start + end) / 2) - ((old["start"] + old["end"]) / 2)) < window * 0.65
                for old in heat_candidates
            ):
                continue

            local_cues = [
                c for c in cues
                if c["end"] >= start and c["start"] <= end
            ]
            local_text = " ".join(c["text"] for c in local_cues)
            text_score, hits = _cue_score(local_text, categories)
            heat_score = 7.0 + min(5.0, value * 5.0)
            combined_score = heat_score + min(5.0, text_score)

            reason = f"YouTube Most Replayed engagement={value:.2f}"
            if hits:
                reason += "; captions: " + "; ".join(
                    f"{cat}: {', '.join(words[:2])}" for cat, words in hits
                )

            heat_candidates.append({
                "start": start,
                "end": end,
                "score": combined_score,
                "reason": reason,
                "heatmap_center": center,
                "heatmap_value": value,
                "captions": [
                    {
                        "start": max(0.0, float(c["start"]) - start),
                        "end": max(0.0, float(c["end"]) - start),
                        "text": c["text"],
                    }
                    for c in local_cues
                ],
            })

            if len(heat_candidates) >= count * 2:
                break

    scored = []

    for cue in cues:
        score, hits = _cue_score(cue["text"], categories)

        if score >= seed_threshold:
            labels = [
                f"{cat}: {', '.join(words[:2])}"
                for cat, words in hits
            ]

            scored.append({
                **cue,
                "score": score,
                "reason": "; ".join(labels)
            })

    if not scored and not heat_candidates:
        return []

    # Score local peaks around interesting captions.
    candidates = []
    radius = window * 0.38

    for cue in scored:
        center = (cue["start"] + cue["end"]) / 2.0

        start = max(
            0.0,
            min(
                max(0.0, duration - window),
                center - window / 2
            )
        )

        end = min(duration, start + window)

        local = []

        for x in scored:
            xcenter = (x["start"] + x["end"]) / 2.0
            dist = abs(xcenter - center)

            if x["end"] >= start and x["start"] <= end:
                weight = max(
                    0.0,
                    1.0 - dist / max(radius, 1.0)
                )

                local.append((x, weight))

        total = sum(
            x["score"] * (0.25 + 0.75 * w)
            for x, w in local
        )

        # Reward strong local peaks.
        peak = max(
            (x["score"] for x, _ in local),
            default=0.0
        )

        nearby_count = sum(
            1 for _, w in local if w >= 0.35
        )

        total += peak * 1.5 + min(nearby_count, 4) * 0.5

        reason = "; ".join(
            dict.fromkeys(
                x["reason"]
                for x, w in local
                if w >= 0.2
            )
        )

        candidates.append({
            "start": start,
            "end": end,
            "score": total,
            "reason": reason
        })

    # Heatmap candidates are the primary queue because they are based on
    # actual viewer rewatch behavior. Caption candidates remain useful when
    # YouTube has no heatmap or when a strong spoken event complements a peak.
    candidates.extend(heat_candidates)

    ranked = sorted(
        candidates,
        key=lambda x: x["score"],
        reverse=True
    )

    selected = []

    for item in ranked:
        # Prevent overlapping selections.
        if any(
            abs(
                ((item["start"] + item["end"]) / 2)
                - ((old["start"] + old["end"]) / 2)
            ) < window * 0.65
            for old in selected
        ):
            continue

        # Carry the already-downloaded YouTube captions into the selected
        # window so the analyzer can skip a second Whisper transcription.
        item_start = float(item["start"])
        item_end = float(item["end"])
        item["captions"] = [
            {
                "start": max(0.0, float(c["start"]) - item_start),
                "end": max(0.0, float(c["end"]) - item_start),
                "text": c["text"],
            }
            for c in cues
            if c["end"] >= item_start and c["start"] <= item_end
        ]
        selected.append(item)

        if len(selected) >= count:
            break

    return selected


def download_section(video, start, end, section_index):
    temp_dir = Path(
        tempfile.mkdtemp(
            prefix=f"gta6_{video['id']}_",
            dir=str(DOWNLOADS)
        )
    )

    try:
        max_height = int(
            CFG.get("download", {}).get("max_height", 720)
        )

        opts = {
            "format": (
                f"bestvideo[height<={max_height}]"
                f"+bestaudio/best[height<={max_height}]"
            ),
            "outtmpl": str(temp_dir / "section.%(ext)s"),
            "noplaylist": True,
            "quiet": True,
            "no_warnings": False,
            "retries": 2,
            "fragment_retries": 2,
            "continuedl": True,
            "socket_timeout": 30,
            "download_ranges": download_range_func(
                None,
                [(float(start), float(end))]
            ),
            "force_keyframes_at_cuts": True,
            "merge_output_format": "mp4",
            "js_runtimes": {"deno": {}},
        }

        if YOUTUBE_COOKIES_FILE:
            opts["cookiefile"] = YOUTUBE_COOKIES_FILE

        logging.info(
            "Downloading selected section %d only: %s (%s-%s)",
            section_index,
            video["title"],
            _stamp(start),
            _stamp(end)
        )

        with yt_dlp.YoutubeDL(opts) as ydl:
            result = ydl.download([video["url"]])

        if result not in (None, 0):
            raise RuntimeError(
                f"yt-dlp failed for selected section of {video['id']}"
            )

        files = [
            p for p in temp_dir.iterdir()
            if p.is_file()
            and p.suffix.lower() in {".mp4", ".mkv", ".webm"}
        ]

        if not files:
            raise RuntimeError(
                "yt-dlp did not produce a selected-section media file"
            )

        files.sort(
            key=lambda p: p.stat().st_size,
            reverse=True
        )

        return files[0], temp_dir

    except Exception:
        shutil.rmtree(temp_dir, ignore_errors=True)
        raise


def _stamp(seconds):
    value = int(seconds)

    h, rem = divmod(value, 3600)
    m, s = divmod(rem, 60)

    return f"{h:02d}:{m:02d}:{s:02d}"


def prepare_sections(video, categories):
    cues = _fetch_captions(video)

    if not cues:
        logging.warning(
            "No usable captions for %s; skipping without downloading full source.",
            video["title"]
        )
        return [], "no_captions"

    opts = {
        "quiet": True,
        "no_warnings": True,
        "skip_download": True,
        "noplaylist": True,
        "js_runtimes": {"deno": {}},
    }

    if YOUTUBE_COOKIES_FILE:
        opts["cookiefile"] = YOUTUBE_COOKIES_FILE

    with yt_dlp.YoutubeDL(opts) as ydl:
        info = ydl.extract_info(
            video["url"],
            download=False
        )

    duration = float(
        info.get("duration")
        or max(c["end"] for c in cues)
    )

    is_stream = video.get("source_type") == "live_replay"

    heatmap = info.get("heatmap") or []
    logging.info(
        "YouTube Most Replayed heatmap: %d engagement points available for %s",
        len(heatmap), video["title"]
    )

    return (
        _select_windows(
            cues,
            duration,
            is_stream,
            categories,
            heatmap=heatmap
        ),
        "ok"
    )
