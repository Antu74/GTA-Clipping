import base64
import json
import logging
import subprocess
import tempfile
import time
from pathlib import Path

from .settings import CFG, GEMINI_API_KEY, GEMINI_MODEL

_client = None
if GEMINI_API_KEY:
    try:
        from google import genai
        _client = genai.Client(api_key=GEMINI_API_KEY)
    except Exception as exc:
        logging.warning("Gemini SDK unavailable: %s", exc)


def _frames(video, candidate, n=5):
    """Extract a small, evenly spaced visual storyboard for one candidate."""
    out = []
    start, end = float(candidate.start), float(candidate.end)
    if end <= start:
        return out
    with tempfile.TemporaryDirectory(prefix="gemini_frames_") as td:
        td = Path(td)
        for i in range(n):
            t = start + (end - start) * (i / max(1, n - 1))
            p = td / f"frame_{i}.jpg"
            try:
                subprocess.run([
                    "ffmpeg", "-y", "-loglevel", "error", "-ss", f"{t:.3f}", "-i", str(video),
                    "-frames:v", "1", "-vf", "scale=640:-2", str(p)
                ], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                if p.exists() and p.stat().st_size > 0:
                    out.append((t, p.read_bytes()))
            except (subprocess.CalledProcessError, OSError) as exc:
                logging.debug("Skipping unextractable Gemini frame at %.3fs: %s", t, exc)
    return out


def judge(items):
    """Compare moments from one source video in a single multimodal Gemini request."""
    if not items:
        return None
    if not _client:
        return None

    max_candidates = max(1, int(CFG.get("detector", {}).get("gemini_max_candidates", 10)))
    items = items[:max_candidates]
    max_selected = max(1, int(CFG.get("clip", {}).get("clips_per_video", 5)))
    min_conf = float(CFG.get("detector", {}).get("gemini_min_confidence", 7.0))
    min_event = float(CFG.get("detector", {}).get("gemini_min_event_score", 7.0))

    prompt = [
        "You are a strict senior editor selecting GTA gameplay highlights for a short-form channel.",
        "Compare all candidates and approve up to " + str(max_selected) + " genuinely entertaining, distinct moments. Return fewer if fewer deserve publication.",
        "A clip must show a concrete, visible or clearly audible event with a setup and payoff. It must be understandable without the full source video.",
        "Strongly prefer unexpected NPC behavior, funny physics, crashes, near misses, police chaos, stunts, glitches, fails, clutch escapes, surprising discoveries, rare interactions, impressive gameplay, or a visually spectacular scene.",
        "Reject ordinary driving, walking, menus, routine missions, repetitive combat, travel between objectives, setup, explanations, filler conversation, and generic streamer reactions without an interesting gameplay event.",
        "Never infer an event from a keyword, loud voice, laugh, title, or Most Replayed peak alone. Verify it in the supplied sequence of frames and transcript.",
        "Most Replayed is only a prioritization hint, not proof of quality. A peak with boring visuals must be rejected.",
        "Avoid selecting overlapping or near-duplicate moments. Prefer different events and maximize variety.",
        "Return ONLY valid JSON with selected_indices (array of candidate indices, strongest first) and results (object keyed by candidate index; each value has confidence 0-10, event_score 0-10, boring boolean, category, reason).",
        "Only approve candidates with confidence >= " + str(min_conf) + " and event_score >= " + str(min_event) + ".",
        "Allowed categories: funny, weird, strange, chaotic, glitch, beautiful, trick, stunt, clutch, fail, police_chase, rage, troll, speedrun, jumpscare, easter_egg, cinematic, epic.",
    ]

    parts = []
    extracted_frames = 0
    for i, item in enumerate(items):
        candidate = item["candidate"]
        transcript = item["transcript"]
        text = " ".join(
            s["text"] for s in transcript
            if s["end"] >= candidate.start and s["start"] <= candidate.end
        )[:1200]
        prompt.append(
            f"CANDIDATE {i}: source timestamp "
            f"{float(item.get('source_offset', 0)) + candidate.start:.1f}-"
            f"{float(item.get('source_offset', 0)) + candidate.end:.1f}s; "
            f"local detector score {candidate.score:.2f}; reason: {candidate.reason}; "
            f"transcript: {text or '[no speech]'}"
        )
        frames = _frames(item["video"], candidate, n=4)
        extracted_frames += len(frames)
        for j, (t, data) in enumerate(frames):
            parts.append({"type": "text", "text": f"Candidate {i}, frame {j}, source timestamp {float(item.get('source_offset', 0)) + t:.1f}s"})
            parts.append({
                "type": "image",
                "data": base64.b64encode(data).decode("ascii"),
                "mime_type": "image/jpeg",
            })

    if extracted_frames == 0:
        logging.error("Gemini review failed: no candidate frames could be extracted")
        return {"selected_indices": [], "results": {}, "error": True}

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
        request_content = [types.Content(role="user", parts=gemini_parts)]
        request_config = types.GenerateContentConfig(
            temperature=0,
            response_mime_type="application/json",
        )

        # Gemini can return transient 429/5xx capacity errors. Retry the same
        # fully prepared request without re-extracting frames or weakening review.
        retry_delays = CFG.get("detector", {}).get("gemini_retry_delays_seconds", [20, 45, 90])
        response = None
        for attempt in range(len(retry_delays) + 1):
            try:
                response = _client.models.generate_content(
                    model=GEMINI_MODEL,
                    contents=request_content,
                    config=request_config,
                )
                break
            except Exception as request_exc:
                status = (
                    getattr(request_exc, "code", None)
                    or getattr(request_exc, "status_code", None)
                )
                if status not in (429, 500, 502, 503, 504) or attempt >= len(retry_delays):
                    raise
                delay = max(1, int(retry_delays[attempt]))
                logging.warning(
                    "Gemini returned transient HTTP %s (attempt %d/%d); retrying in %ds",
                    status, attempt + 1, len(retry_delays) + 1, delay
                )
                time.sleep(delay)

        if response is None:
            raise RuntimeError("Gemini returned no response after retry attempts")
        data = json.loads(response.text or "{}")
        raw_results = data.get("results", {})
        results = {}
        for key, value in raw_results.items():
            try:
                idx = int(key)
                confidence = float(value.get("confidence", 0))
                event_score = float(value.get("event_score", 0))
                if 0 <= idx < len(items):
                    results[str(idx)] = {
                        "confidence": confidence,
                        "event_score": event_score,
                        "category": str(value.get("category", items[idx]["candidate"].category)),
                        "reason": str(value.get("reason", items[idx]["candidate"].reason)),
                    }
            except (TypeError, ValueError, AttributeError):
                continue

        selected = []
        for raw_idx in data.get("selected_indices", []):
            try:
                idx = int(raw_idx)
            except (TypeError, ValueError):
                continue
            result = results.get(str(idx))
            if (
                0 <= idx < len(items)
                and result
                and result["confidence"] >= min_conf
                and result["event_score"] >= min_event
                and idx not in selected
            ):
                selected.append(idx)
            if len(selected) >= max_selected:
                break

        logging.info(
            "Gemini approved %d/%d candidates (minimum confidence %.1f, event score %.1f)",
            len(selected), len(items), min_conf, min_event
        )
        return {"selected_indices": selected, "results": results, "error": False}
    except Exception as exc:
        logging.exception("Gemini video-level review failed: %s", exc)
        return {"selected_indices": [], "results": {}, "error": True}
