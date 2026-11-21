from pathlib import Path
import json
import re
import subprocess
from datetime import datetime, timezone

from .settings import CLIPS, CFG


def slug(s):
    s = re.sub(r"[^a-zA-Z0-9]+", "-", s).strip("-").lower()
    return s[:70] or "clip"


def make_clip(source, video, segment, transcript_text="", source_offset=0.0):
    day = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    category_dir = slug(segment.category)
    out_dir = CLIPS / day / category_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    absolute_start = float(source_offset) + float(segment.start)
    absolute_end = float(source_offset) + float(segment.end)
    stamp = int(absolute_start)
    base = f"{segment.category}_{slug(video['channel_name'])}_{video['id']}_{stamp}s"
    out = out_dir / f"{base}.mp4"
    meta = out_dir / f"{base}.json"

    probe = subprocess.check_output([
        "ffprobe", "-v", "error", "-select_streams", "v:0",
        "-show_entries", "stream=width,height",
        "-of", "json", str(source),
    ], text=True)
    stream = json.loads(probe)["streams"][0]
    src_h = int(stream["height"])
    # Never upscale a lower-resolution source; this keeps section exports faster.
    target_h = min(1080, src_h)
    target_w = int(round(target_h * 16 / 9))

    vf = (
        f"scale={target_w}:{target_h}:force_original_aspect_ratio=decrease,"
        f"pad={target_w}:{target_h}:(ow-iw)/2:(oh-ih)/2"
    )

    duration = max(0.1, segment.end - segment.start)
    audio_bitrate = CFG["clip"].get("audio_bitrate", "192k")
    crf = str(CFG["clip"].get("video_crf", 18))

    cmd = [
        "ffmpeg", "-y",
        "-ss", f"{segment.start:.3f}",
        "-i", str(source),
        "-t", f"{duration:.3f}",
        "-vf", vf,
        "-c:v", "libx264",
        "-preset", "veryfast",
        "-threads", "2",
        "-crf", crf,
        "-c:a", "aac",
        "-b:a", audio_bitrate,
        "-movflags", "+faststart",
        str(out),
    ]
    subprocess.run(cmd, check=True)

    metadata = {
        "source": {
            "video_id": video["id"],
            "url": video["url"],
            "title": video["title"],
            "creator": video["channel_name"],
            "channel_id": video["channel_id"],
            "source_type": video.get("source_type", "video"),
            "published_at": video.get("published_at"),
            "live_start": video.get("live_start"),
            "live_end": video.get("live_end"),
        },
        "clip": {
            "category": segment.category,
            "score": round(float(segment.score), 3),
            "start_seconds": round(absolute_start, 3),
            "end_seconds": round(absolute_end, 3),
            "timestamp": format_timestamp(absolute_start),
            "reason": segment.reason,
            "transcript_excerpt": transcript_text[:2000],
        },
        "output": {
            "file": out.name,
            "target_aspect_ratio": "16:9",
            "target_resolution": f"{target_w}x{target_h}",
            "audio": "AAC from source, 192k target",
        },
    }
    meta.write_text(json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8")
    return out, meta


def format_timestamp(seconds):
    s = int(seconds)
    h, s = divmod(s, 3600)
    m, s = divmod(s, 60)
    return f"{h:02d}:{m:02d}:{s:02d}"
