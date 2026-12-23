import base64
import json
import logging
import subprocess
import tempfile
import time
from pathlib import Path

from .settings import CFG, GEMINI_API_KEY, GEMINI_MODEL

_client = None
_service_unavailable = False

def service_unavailable():
    """True after Gemini has failed for this process; avoid repeated doomed calls."""
    return _service_unavailable

if GEMINI_API_KEY:
    try:
        from google import genai
        _client = genai.Client(api_key=GEMINI_API_KEY)
    except Exception as exc:
        _service_unavailable = True
        logging.warning("Gemini SDK unavailable: %s", exc)


def _frames(video, candidate, n=4):
    out = []
    start, end = float(candidate.start), float(candidate.end)
    if end <= start:
        return out

    with tempfile.TemporaryDirectory(prefix="gemini_frames_") as td:
        td = Path(td)
        times = [
            start + (end - start) * (i / max(1, n - 1))
            for i in range(n)
        ]
        paths = [td / f"frame_{i}.jpg" for i in range(n)]

        # Open the source once per requested timestamp, but run FFmpeg only
        # once for the whole candidate. Input-side seeking keeps each seek fast.
        command = ["ffmpeg", "-y", "-loglevel", "error"]
        for timestamp in times:
            command.extend(["-ss", f"{timestamp:.3f}", "-i", str(video)])
        for index, path in enumerate(paths):
            command.extend([
                "-map", f"{index}:v:0",
                "-frames:v", "1",
                "-vf", "scale=640:-2",
                str(path),
            ])

        try:
            subprocess.run(
                command,
                check=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
        except (subprocess.CalledProcessError, OSError) as exc:
            logging.debug("Batch frame extraction failed; using individual seeks: %s", exc)

        # Keep every successfully extracted frame. If a batch output is
        # missing, retry only that timestamp with the previous single-frame
        # method so one bad frame cannot discard the candidate.
        for index, (timestamp, path) in enumerate(zip(times, paths)):
            if not path.exists() or path.stat().st_size == 0:
                try:
                    subprocess.run([
                        "ffmpeg", "-y", "-loglevel", "error",
                        "-ss", f"{timestamp:.3f}", "-i", str(video),
                        "-frames:v", "1", "-vf", "scale=640:-2", str(path)
                    ], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                except (subprocess.CalledProcessError, OSError) as exc:
                    logging.debug("Skipping unextractable Gemini frame at %.3fs: %s", timestamp, exc)
                    continue
            if path.exists() and path.stat().st_size > 0:
                out.append((timestamp, path.read_bytes()))

    return out

def judge(video, candidates, transcript):
    """Use one Gemini call to reject filler and rank a small set of local candidates.

    The API is optional. Without GEMINI_API_KEY the local detector may be used;
    when Gemini is configured, API failures are rejected by the caller.
    """
    global _service_unavailable
    if not _client or not candidates or _service_unavailable:
        return None

    model = GEMINI_MODEL
    max_candidates = min(len(candidates), int(CFG.get("detector", {}).get("gemini_max_candidates", 5)))
    candidates = candidates[:max_candidates]

    parts = []
    extracted_frames = 0
    prompt = [
        "You are the final editor for a multi-game gaming highlights channel.",
        "Identify the ONE strongest genuinely watchable moment for a short-form gaming highlights channel, regardless of which game is being played.",
        "Recognize game-specific moments across open-world games, sandbox games, shooters, battle royale, survival horror, sports, racing, and role-playing games. Judge what is visible in the supplied footage rather than assuming it is GTA.",
        "Do NOT reward ordinary driving, walking, menu navigation, routine missions, normal conversation, introductions, explanations, or generic streamer talk.",
        "Strongly prefer visible events with a clear payoff: unexpected physics or NPC behavior, builds and creations, rare discoveries, survival close calls, clutch plays, impressive skill, boss fights, escapes, funny fails, glitches, stunts, crashes, surprising twists, or unusual scenes. Prefer a moment that would make a viewer stop scrolling and understand why it is interesting without the full video.",
        "Do NOT choose a moment just because the streamer says 'insane', 'no way', 'bro', laughs, or gets excited. The gameplay itself must contain something worth watching.",
        "Look at the supplied frames AND transcript. Do not assume that a keyword means something interesting happened. Penalize ordinary travel, resource gathering, inventory or menu management, setup, routine mission progress, repetitive combat, explanations, and filler conversation unless an unusually interesting event is visible.",
        "Return ONLY JSON with: best_index (0-based), confidence (0-10), event_score (0-10), boring (true/false), category, reason, reject_indices.",
        "Category must be one of: funny, weird, strange, chaotic, glitch, beautiful, trick, stunt, clutch, fail, police_chase, rage, troll, speedrun, jumpscare, easter_egg, cinematic, epic.",
    ]

    for i, c in enumerate(candidates):
        text = " ".join(
            s["text"] for s in transcript
            if s["end"] >= c.start and s["start"] <= c.end
        )[:1800]
        prompt.append(
            f"\nCANDIDATE {i}: local time {c.start:.1f}-{c.end:.1f}s; detector score {c.score:.2f}; "
            f"detector reason: {c.reason}; transcript: {text or '[no speech]'}"
        )
        frames = _frames(video, c, n=4)
        extracted_frames += len(frames)
        for j, (t, data) in enumerate(frames):
            parts.append({"type": "text", "text": f"Candidate {i}, frame {j}, timestamp {t:.1f}s"})
            parts.append({
                "type": "image",
                "data": base64.b64encode(data).decode("ascii"),
                "mime_type": "image/jpeg",
            })

    if extracted_frames == 0:
        logging.warning("Gemini judge skipped: FFmpeg could not extract any candidate frames; using local detector")
        return None

    parts.insert(0, {"type": "text", "text": "\n".join(prompt)})
    try:
        from google.genai import types
        gemini_parts = []
        for part in parts:
            if part.get("type") == "text":
                gemini_parts.append(types.Part.from_text(text=part["text"]))
            else:
                gemini_parts.append(types.Part.from_bytes(
                    data=base64.b64decode(part["data"]),
                    mime_type=part["mime_type"],
                ))
        request_contents = [types.Content(role="user", parts=gemini_parts)]
        request_config = types.GenerateContentConfig(
            temperature=0,
            response_mime_type="application/json",
        )
        retry_delays = CFG.get("detector", {}).get("gemini_retry_delays_seconds", [15, 30, 60])
        response = None
        for attempt in range(len(retry_delays) + 1):
            try:
                response = _client.models.generate_content(
                    model=model,
                    contents=request_contents,
                    config=request_config,
                )
                break
            except Exception as request_exc:
                status = getattr(request_exc, "code", None) or getattr(request_exc, "status_code", None)
                if status not in (429, 500, 502, 503, 504) or attempt >= len(retry_delays):
                    raise
                delay = max(1, int(retry_delays[attempt]))
                logging.warning(
                    "Gemini temporary HTTP %s (attempt %d/%d); retrying in %ds",
                    status, attempt + 1, len(retry_delays) + 1, delay
                )
                time.sleep(delay)
        if response is None:
            raise RuntimeError("Gemini returned no response after retries")
        raw = response.text or "{}"
        data = json.loads(raw)
        idx = int(data.get("best_index", 0))
        if idx < 0 or idx >= len(candidates):
            idx = 0
        return {
            "index": idx,
            "confidence": float(data.get("confidence", 0)),
            "category": str(data.get("category", candidates[idx].category)),
            "reason": str(data.get("reason", candidates[idx].reason)),
            "event_score": float(data.get("event_score", data.get("confidence", 0))),
            "boring": bool(data.get("boring", False)),
            "reject_indices": [int(x) for x in data.get("reject_indices", []) if str(x).lstrip("-").isdigit()],
            "reject": (
                bool(data.get("boring", False))
                or float(data.get("confidence", 0)) < float(CFG.get("detector", {}).get("gemini_min_confidence", 7.0))
                or float(data.get("event_score", data.get("confidence", 0))) < float(CFG.get("detector", {}).get("gemini_min_event_score", 7.0))
            ),
        }
    except Exception as exc:
        status = getattr(exc, "code", None) or getattr(exc, "status_code", None)
        if status in (429, 500, 502, 503, 504) or any(
            token in str(exc).upper() for token in ("429", "500", "502", "503", "504", "UNAVAILABLE")
        ):
            _service_unavailable = True
        logging.warning("Gemini judge failed; candidate rejected (no local-only quality fallback): %s", exc)
        return None
