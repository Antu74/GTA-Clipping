import requests
import logging
from .settings import CFG, YOUTUBE_API_KEY

API = "https://www.googleapis.com/youtube/v3"


def _get(path, params):
    if not YOUTUBE_API_KEY:
        raise RuntimeError("YOUTUBE_API_KEY is missing. Put it in .env")
    params = {**params, "key": YOUTUBE_API_KEY}
    r = requests.get(f"{API}/{path}", params=params, timeout=30)
    r.raise_for_status()
    return r.json()


def channel_upload_playlist(channel_id):
    data = _get("channels", {
        "part": "contentDetails,snippet",
        "id": channel_id,
    })
    items = data.get("items", [])
    if not items:
        raise RuntimeError(f"Channel not found: {channel_id}")
    return items[0]["contentDetails"]["relatedPlaylists"]["uploads"]


def latest_video_ids(channel_id, limit=50):
    playlist = channel_upload_playlist(channel_id)
    data = _get("playlistItems", {
        "part": "contentDetails,snippet",
        "playlistId": playlist,
        "maxResults": min(limit, 50),
    })
    return [item["contentDetails"]["videoId"] for item in data.get("items", [])]


def get_video_details(video_ids):
    if not video_ids:
        return []
    data = _get("videos", {
        "part": "snippet,contentDetails,liveStreamingDetails,status,statistics",
        "id": ",".join(video_ids),
    })
    return data.get("items", [])


def _is_live_replay(item):
    return bool(item.get("liveStreamingDetails", {}).get("actualEndTime"))


def _is_active_live(item):
    live = item.get("liveStreamingDetails") or {}
    return bool(live.get("actualStartTime")) and not bool(live.get("actualEndTime"))


def _matches_keywords(title, description, keywords):
    if not keywords:
        return True
    haystack = f"{title}\n{description}".lower()
    return any(k.lower() in haystack for k in keywords)


def configured_videos():
    """Return a sequential queue of new permitted source videos.

    Includes ordinary uploads and completed live-stream replays according to
    config. Active live streams are discovered but deliberately not downloaded
    by the normal worker because a live download can remain open indefinitely.
    """
    keywords = CFG.get("keywords", [])
    source_cfg = CFG.get("sources", {})
    include_uploads = bool(source_cfg.get("include_videos", True))
    include_live_replays = bool(source_cfg.get("include_live_replays", True))
    include_active_live = bool(source_cfg.get("include_active_live", False))
    # Only inspect the newest N entries in each creator's uploads playlist.
    # YouTube's uploads playlist includes normal uploads and archived streams.
    lookback_per_channel = max(1, min(int(source_cfg.get("lookback_per_channel", 3)), 50))

    results = []

    for channel in CFG.get("channels", []):
        channel_id = channel["id"]
        try:
            ids = latest_video_ids(channel_id, lookback_per_channel)
            details = get_video_details(ids)
        except Exception as exc:
            # One bad/removed/private channel must never stop every other
            # configured creator from being discovered.
            logging.exception("Skipping creator %s (%s): %s", channel.get("name", "Unknown"), channel_id, exc)
            continue

        for item in details:
            snippet = item.get("snippet", {})
            status = item.get("status", {})
            title = snippet.get("title", "")
            description = snippet.get("description", "")
            live = item.get("liveStreamingDetails") or {}
            is_replay = _is_live_replay(item)
            is_active = _is_active_live(item)

            if status.get("privacyStatus") not in {"public", "unlisted"}:
                continue
            if not _matches_keywords(title, description, keywords):
                continue

            if is_active:
                if not include_active_live:
                    continue
                # The standard worker intentionally does not download an
                # unbounded live stream. It will pick up the replay after it ends.
                continue

            if is_replay:
                if not include_live_replays:
                    continue
                source_type = "live_replay"
            else:
                if not include_uploads:
                    continue
                source_type = "video"

            results.append({
                "id": item["id"],
                "title": title,
                "description": description,
                "channel_id": channel_id,
                "channel_name": channel.get("name") or snippet.get("channelTitle", "Unknown"),
                "url": f"https://www.youtube.com/watch?v={item['id']}",
                "published_at": snippet.get("publishedAt"),
                # YouTube returns viewCount in statistics for videos where it is available.
                # Missing/hidden counts are treated as zero for queue ordering.
                "view_count": int((item.get("statistics") or {}).get("viewCount", 0) or 0),
                "source_type": source_type,
                "live_start": live.get("actualStartTime"),
                "live_end": live.get("actualEndTime"),
            })

    # Sort each creator's queue by views, then interleave creators. This keeps
    # a prolific first-listed creator from monopolizing the worker's per-cycle
    # source limit and makes multi-creator processing visible in practice.
    grouped = {}
    for video in results:
        grouped.setdefault(video["channel_id"], []).append(video)
    for queue in grouped.values():
        queue.sort(key=lambda video: (video.get("view_count", 0), video.get("published_at") or ""), reverse=True)

    interleaved = []
    while grouped:
        for channel_id in list(grouped.keys()):
            queue = grouped[channel_id]
            if queue:
                interleaved.append(queue.pop(0))
            if not queue:
                grouped.pop(channel_id, None)
    return interleaved
