# GTA 6 Auto Clipper — V3

Automated clip detection for YouTube channels/content the operator is authorized to download and reuse.

## What changed in V3

- Processes **every creator** in `config.yaml`; a bad/private/removed channel is logged and skipped instead of stopping the entire queue.
- Checks the newest **10** uploads/replays per creator by default.
- Captions are used only as analysis input and are stored in a temporary directory that is deleted immediately after reading, so `.vtt` garbage is not left in `data/downloads`.
- The detector now combines **Whisper speech signals + audio reaction spikes + visual motion spikes** and rejects weak/generic speech signals.
- The old pipeline exported the whole 4-minute section after finding a keyword. V3 instead finds the strongest moment **inside** the section and centers the final 4-minute livestream clip around that moment.
- Normal videos produce a centered ~40-second clip by default.
- No full source-video fallback is used.
- The worker runs immediately, then every 360 minutes (4 runs/day) by default.
- GitHub stores code/config only. `data/`, `models/`, `.env`, videos, clips and captions are ignored.

## Directory layout

```text
GTA-Clipping/
├── app/
├── config.yaml
├── requirements.txt
├── Dockerfile
├── docker-compose.yml
├── .dockerignore
├── .gitignore
└── .env.example
```

Runtime data stays outside Git:

```text
data/
├── clips/
└── state.sqlite3
models/
└── Hugging Face / faster-whisper cache
```

## Configuration

Add only channels/content you are authorized to download and reuse, or content for which your use is otherwise permitted.

```yaml
channels:
  - id: "UCxxxxxxxxxxxxxxxxxxxxxx"
    name: "Creator One"
  - id: "UCyyyyyyyyyyyyyyyyyyyyyy"
    name: "Creator Two"

sources:
  include_videos: true
  include_live_replays: true
  include_active_live: false
  lookback_per_channel: 10

worker:
  poll_minutes: 360
```

For completed livestreams, the default final clip is 240 seconds. It is centered on the highest-confidence moment found inside the selected section.

## Detection model

V4 uses a two-stage detector:

1. YouTube captions seed likely event regions without downloading the whole source.
2. The local detector uses Faster-Whisper, audio spikes and visual motion.
3. Candidate windows are scored by **local event density**, so a few strong moments beat a four-minute block containing lots of ordinary conversation.
4. If `GEMINI_API_KEY` is configured, Gemini 2.5 Flash acts as a final editor. It receives up to three candidates, several frames from each candidate, and the local transcript, then rejects routine driving/talking and selects the strongest candidate.
5. If Gemini confidence is below the configured threshold, the section is discarded instead of forcing a bad clip.
6. The final clip is centered around the selected moment.

Gemini is optional. Without it, the local detector still runs, but the recommended setup for better quality is to add a Gemini API key. Google currently lists Gemini 2.5 Flash as having a free tier for text/image/video input and output; free-tier content may be used to improve Google products, so review Google's current terms before enabling it.

The older OpenAI vision hook remains only for compatibility; V4 does not require an OpenAI API key.

## Run locally

Create `.env` from `.env.example`, then:

```bash
docker compose up --build -d
```

Logs:

```bash
docker compose logs -f
```

Stop:

```bash
docker compose down
```

## Oracle / always-on deployment

Run this Compose project on an always-on cloud VM. The local PC can be off. Keep these runtime locations on persistent disk:

- `./data` — clips and SQLite processing history
- `./models` — Whisper model cache
- `.env` — API secrets; never commit it

The container starts one scan immediately and then repeats every 360 minutes. Change `POLL_MINUTES` in `.env` if you want a different cadence.

## Important storage rule

Do **not** upload generated MP4 clips or downloaded source media to GitHub. GitHub is the code repository; the Oracle VM's disk is the runtime storage.

## Current limitations

- Active live streams are intentionally not clipped in real time; completed replays are processed after the stream ends.
- Free local detection is heuristic/multi-signal AI-assisted detection, not a perfect understanding of gameplay. It is designed to reject obvious filler and improve ranking without requiring a paid vision API.
- YouTube caption availability varies by video. Videos without usable captions are skipped rather than downloading the entire source.
