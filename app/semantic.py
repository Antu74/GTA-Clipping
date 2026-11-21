"""
Optional semantic scorer.

If OPENAI_API_KEY is present, sample a few frames around a candidate and ask a
vision-capable model to classify the moment. This is intentionally optional:
the pipeline still works without the API.
"""
import base64
import json
import subprocess
from pathlib import Path
from openai import OpenAI

from .settings import OPENAI_API_KEY, CFG

client = OpenAI(api_key=OPENAI_API_KEY) if OPENAI_API_KEY else None

def extract_frames(video, start, end, out_dir):
    out_dir.mkdir(parents=True, exist_ok=True)
    n = int(CFG.get("detector", {}).get("semantic_sample_frames", 6))
    times = [start + (end-start)*i/max(n-1, 1) for i in range(n)]
    paths = []
    for i, t in enumerate(times):
        p = out_dir / f"{i:02d}.jpg"
        subprocess.run([
            "ffmpeg", "-y", "-ss", str(t), "-i", str(video),
            "-frames:v", "1", "-vf", "scale=640:-2", str(p)
        ], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        paths.append(p)
    return paths

def classify(video, candidate, transcript_text):
    if not client:
        return candidate.category, candidate.score, candidate.reason

    frame_dir = Path(video).parent / "semantic_frames"
    frames = extract_frames(video, candidate.start, candidate.end, frame_dir)

    content = [{
        "type": "text",
        "text": (
            "Classify this GTA gameplay moment. Choose one category only: "
            "funny, weird, strange, chaotic, glitch, beautiful, trick, stunt. "
            "Return JSON: {category, score_0_to_10, reason}. "
            f"Transcript: {transcript_text[:1200]}"
        )
    }]

    for p in frames:
        b64 = base64.b64encode(p.read_bytes()).decode("utf-8")
        content.append({
            "type": "image_url",
            "image_url": {"url": f"data:image/jpeg;base64,{b64}"}
        })

    resp = client.chat.completions.create(
        model="gpt-4.1-mini",
        temperature=0,
        response_format={"type": "json_object"},
        messages=[{"role": "user", "content": content}]
    )
    data = json.loads(resp.choices[0].message.content)
    return (
        data.get("category", candidate.category),
        float(data.get("score_0_to_10", candidate.score)),
        data.get("reason", candidate.reason)
    )
