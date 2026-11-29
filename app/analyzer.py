from dataclasses import dataclass
from pathlib import Path
import subprocess
import logging
import re
import numpy as np
import cv2
import soundfile as sf
from faster_whisper import WhisperModel

from .settings import CFG

_MODEL = None

# Phrases that are useful signals in streamer/gameplay speech.  These are
# deliberately more specific than generic words such as "what" or "fast".
CATEGORIES = {
    "funny": ["laugh", "lmao", "lol", "haha", "hilarious", "no way", "oh my god", "wtf", "bro what"],
    "weird": ["weird", "strange", "what is happening", "what the hell", "npc", "cursed", "never seen this"],
    "chaotic": ["chaos", "chaotic", "everyone run", "explosion", "mayhem", "this is crazy", "insane"],
    "glitch": ["glitch", "bug", "broken", "floating", "stuck", "teleport", "disappeared", "physics broken"],
    "beautiful": ["beautiful", "look at this", "sunset", "gorgeous", "amazing view", "cinematic"],
    "trick": ["tip", "trick", "how to", "secret", "shortcut", "did you know"],
    "stunt": ["stunt", "jump", "jumping", "flip", "landed it", "ramp", "drift", "wheelie", "crazy jump"],
    "clutch": ["clutch", "one hp", "1 hp", "barely survived", "close call", "last second", "saved it"],
    "fail": ["fail", "failed", "wasted", "crashed", "ruined", "instant karma", "messed up", "my bad", "worst"],
    "police_chase": ["police", "cops", "chase", "wanted", "five stars", "5 stars", "swat", "sirens", "busted", "escape", "helicopter", "roadblock"],
    "rage": ["rage", "angry", "mad", "hate this game", "bullshit", "rigged", "unfair", "screaming", "are you kidding me"],
    "troll": ["troll", "trolling", "prank", "tricked", "baited", "got him", "messing with", "grief"],
    "speedrun": ["speedrun", "world record", "fastest", "shortcut", "skip", "time save", "personal best", "optimize"],
    "jumpscare": ["scare", "jump scare", "what is that", "creepy", "scary", "didn't see that", "ambush", "jumped me"],
    "easter_egg": ["easter egg", "secret", "reference", "hidden", "detail", "discovered", "developer", "found this"],
    "cinematic": ["cinematic", "movie shot", "camera angle", "aesthetic", "sunset", "lighting"],
    "epic": ["epic", "legendary", "unbelievable", "god tier", "clean", "smooth", "pro", "masterpiece"],
}

# Generic words that used to create lots of false positives.
BORING_PHRASES = [
    "let's go", "go over there", "come on", "all right", "okay guys", "guys today",
    "we're gonna", "i'm gonna", "let's see", "look", "right now", "you know", "basically",
    "today we're", "welcome back", "so guys", "as you can see", "let me", "i think",
]

@dataclass
class Segment:
    start: float
    end: float
    category: str
    score: float
    reason: str


def _clean(text):
    return re.sub(r"\s+", " ", (text or "").lower()).strip()


def rms_spikes(path, block_seconds=1.0):
    """Return (time, z-score) loudness spikes without loading the whole WAV."""
    wav = Path(path).with_suffix('.analysis.wav')
    if not wav.exists():
        subprocess.run([
            'ffmpeg', '-y', '-i', str(path), '-vn', '-ac', '1',
            '-ar', '16000', '-c:a', 'pcm_s16le', str(wav)
        ], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    values, times = [], []
    with sf.SoundFile(str(wav)) as audio:
        sr = audio.samplerate
        block = max(1, int(sr * block_seconds))
        index = 0
        while True:
            samples = audio.read(block, dtype='float32', always_2d=False)
            if len(samples) == 0:
                break
            values.append(float(np.sqrt(np.mean(np.square(samples)))))
            times.append(index / sr)
            index += len(samples)
    try:
        wav.unlink()
    except OSError:
        pass
    if len(values) < 3:
        return []
    arr = np.asarray(values, dtype=np.float32)
    mean, std = float(arr.mean()), float(arr.std())
    if std < 1e-6:
        return []
    z = (arr - mean) / std
    threshold = float(CFG.get('detector', {}).get('audio_z_threshold', 2.0))
    return [(t, float(v)) for t, v in zip(times, z) if v >= threshold]


def transcribe(path):
    global _MODEL
    model_name = CFG.get("detector", {}).get("whisper_model", "base")
    if _MODEL is None:
        _MODEL = WhisperModel(model_name, device="cpu", compute_type="int8")
    segments, _ = _MODEL.transcribe(
        str(path), vad_filter=True, beam_size=1, condition_on_previous_text=False
    )
    return [
        {"start": float(s.start), "end": float(s.end), "text": s.text.strip()}
        for s in segments if s.text and s.text.strip()
    ]


def motion_spikes(path, sample_every=4.0):
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    duration = frames / fps if fps else 0
    prev = None
    scores = []
    t = 0.0
    while t < duration:
        cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000)
        ok, frame = cap.read()
        if not ok:
            break
        gray = cv2.resize(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), (320, 180))
        if prev is not None:
            diff = cv2.absdiff(gray, prev).mean()
            scores.append((t, float(diff)))
        prev = gray
        t += sample_every
    cap.release()
    if len(scores) < 3:
        return []
    values = np.asarray([v for _, v in scores], dtype=np.float32)
    std = float(values.std())
    if std < 1e-6:
        return []
    z = (values - float(values.mean())) / std
    threshold = float(CFG.get('detector', {}).get('motion_z_threshold', 1.5))
    return [(t, float(v)) for (t, _), v in zip(scores, z) if v >= threshold]


def keyword_hits(transcript, t0, t1):
    text = _clean(" ".join(s["text"] for s in transcript if s["end"] >= t0 and s["start"] <= t1))
    hits = []
    for cat, words in CATEGORIES.items():
        found = [w for w in words if w in text]
        if found:
            hits.append((cat, found))
    return hits


def _text_score(text):
    low = _clean(text)
    if not low:
        return 0.0, []
    category_scores = {c: 0.0 for c in CATEGORIES}
    reasons = {c: [] for c in CATEGORIES}
    for cat, words in CATEGORIES.items():
        for word in words:
            if word in low:
                # Multi-word/event phrases are stronger than one generic word.
                weight = 2.4 if len(word.split()) > 1 else 1.0
                category_scores[cat] += weight
                reasons[cat].append(word)
    boring = sum(1 for phrase in BORING_PHRASES if phrase in low)
    if boring:
        for cat in category_scores:
            category_scores[cat] -= min(2.0, boring * 0.25)
    return max(category_scores.values(), default=0.0), [(c, reasons[c]) for c in category_scores if category_scores[c] > 0]


def build_candidates(duration, transcript, audio_spikes, motion_spikes):
    cfg = CFG.get("clip", {})
    min_s = float(cfg.get("moment_min_seconds", 12))
    max_s = float(cfg.get("moment_max_seconds", 35))
    pre = float(cfg.get("pre_roll_seconds", 8))
    post = float(cfg.get("post_roll_seconds", 12))

    # Candidate anchors come from independent signals. A transcript event alone
    # is allowed, but it must be a strong phrase; generic speech is ignored.
    anchors = []
    for t, z in audio_spikes:
        anchors.append((t, min(3.0, z), "audio spike"))
    for t, z in motion_spikes:
        anchors.append((t, min(2.5, z), "visual motion spike"))

    for s in transcript:
        strength, hits = _text_score(s["text"])
        if strength >= float(CFG.get('detector', {}).get('min_text_signal', 2.0)):
            anchors.append((s["start"], min(5.0, strength), "reaction/event speech"))

    # If there are no meaningful anchors, do not manufacture clips from random
    # sections of the stream. This is a major false-positive reduction.
    if not anchors:
        return []

    candidates = []
    for anchor, signal_strength, signal_name in anchors:
        start = max(0.0, anchor - pre)
        end = min(duration, max(start + min_s, anchor + post))
        if end - start > max_s:
            end = min(duration, start + max_s)
        text = " ".join(s["text"] for s in transcript if s["end"] >= start and s["start"] <= end)
        text_strength, hits = _text_score(text)

        # Independent-signal bonus: moments with a reaction + loudness/motion
        # are much more likely to be genuinely interesting than narration alone.
        nearby_audio = max((z for t, z in audio_spikes if abs(t - anchor) <= 8), default=0.0)
        nearby_motion = max((z for t, z in motion_spikes if abs(t - anchor) <= 8), default=0.0)
        independent = int(nearby_audio >= 2.0) + int(nearby_motion >= 1.5)

        if text_strength < 1.0 and signal_strength < 2.0:
            continue

        category_scores = {c: 0.0 for c in CATEGORIES}
        for cat, words in hits:
            category_scores[cat] += min(8.0, 2.0 * len(words))
        cat, cat_score = max(category_scores.items(), key=lambda kv: kv[1])
        if cat_score <= 0:
            # Audio/motion alone can be interesting, but only when both are strong.
            if independent < 2:
                continue
            cat = "chaotic"
            cat_score = 2.0

        score = cat_score + signal_strength + min(3.0, nearby_audio) + min(2.0, nearby_motion) + independent * 2.0
        if independent == 0:
            score -= 2.0
        if score < float(CFG.get('detector', {}).get('min_candidate_score', 5.0)):
            continue

        reason_bits = [signal_name]
        if nearby_audio >= 2.0:
            reason_bits.append(f"audio reaction z={nearby_audio:.1f}")
        if nearby_motion >= 1.5:
            reason_bits.append(f"visual activity z={nearby_motion:.1f}")
        if hits:
            reason_bits.append("speech: " + ", ".join(w for _, ws in hits for w in ws[:2]))
        candidates.append(Segment(start, end, cat, score, "; ".join(reason_bits)))

    return candidates


def dedupe(candidates):
    candidates = sorted(candidates, key=lambda x: x.score, reverse=True)
    chosen = []
    min_gap = float(CFG.get("detector", {}).get("dedupe_gap_seconds", 20))
    for c in candidates:
        if any(max(c.start, x.start) < min(c.end, x.end) or abs(c.start - x.start) < min_gap for x in chosen):
            continue
        chosen.append(c)
    return chosen


def analyze(path, transcript_hint=None):
    duration = float(subprocess.check_output([
        "ffprobe", "-v", "error", "-show_entries", "format=duration",
        "-of", "default=noprint_wrappers=1:nokey=1", str(path)
    ], text=True).strip())

    if transcript_hint:
        transcript = transcript_hint
        logging.info('Using YouTube captions for selected section: %d transcript segments (fast path)', len(transcript))
    else:
        logging.info('Analysing %.1f-minute selected section: Whisper speech recognition', duration / 60)
        transcript = transcribe(path)
        logging.info('Speech recognition complete: %d transcript segments', len(transcript))
    logging.info('Analysing audio reaction spikes')
    audio = rms_spikes(path)
    logging.info('Audio analysis complete: %d spikes', len(audio))
    logging.info('Analysing visual activity')
    motion = motion_spikes(path, sample_every=float(CFG.get('detector', {}).get('motion_sample_seconds', 4)))
    logging.info('Visual analysis complete: %d activity spikes', len(motion))

    candidates = dedupe(build_candidates(duration, transcript, audio, motion))
    selected = candidates[:10]
    logging.info('Moment detector selected %d high-confidence moments', len(selected))
    return selected, transcript
