from pathlib import Path
import json
import logging
import subprocess
import yt_dlp

from .settings import DOWNLOADS, CFG, YOUTUBE_COOKIES_FILE

def _progress_hook(data):
    status = data.get('status')
    if status == 'downloading':
        total = data.get('total_bytes') or data.get('total_bytes_estimate')
        done = data.get('downloaded_bytes', 0)
        if total:
            pct = int(done * 100 / total)
            # Log only at 10% boundaries to keep Docker logs readable.
            last = data.get('_gta_last_pct', -10)
            if pct >= last + 10:
                logging.info('Download progress: %d%% (%s / %s)', pct, done, total)
                data['_gta_last_pct'] = pct
    elif status == 'finished':
        logging.info('Download finished; merging audio/video if needed.')


def download_source(video):
    out_dir = DOWNLOADS / video['id']
    out_dir.mkdir(parents=True, exist_ok=True)
    final = out_dir / 'source.mp4'

    if final.exists() and final.stat().st_size > 10_000_000:
        logging.info('Using cached source: %s (%d MB)', final, final.stat().st_size // 1_000_000)
        return final
    if final.exists():
        final.unlink()

    max_height = int(CFG.get('download', {}).get('max_height', 1080))
    opts = {
        'format': f'bestvideo[height<={max_height}]+bestaudio/best[height<={max_height}]',
        'merge_output_format': 'mp4',
        'outtmpl': str(out_dir / 'source.%(ext)s'),
        'noplaylist': True,
        'quiet': True,
        'no_warnings': False,
        'writethumbnail': False,
        'writeinfojson': False,
        "retries": 5,
	"fragment_retries": 5,
	"extractor_retries": 5,
        'continuedl': True,
        'socket_timeout': 90,
        'progress_hooks': [_progress_hook],
        'concurrent_fragment_downloads': 2,
	'js_runtimes': {'deno': {}},
    }

    if YOUTUBE_COOKIES_FILE:
        opts["cookiefile"] = YOUTUBE_COOKIES_FILE

    logging.info('Starting source download (maximum %sp): %s', max_height, video['url'])
    with yt_dlp.YoutubeDL(opts) as ydl:
        result = ydl.download([video['url']])
    if result not in (None, 0):
        raise RuntimeError(f'yt-dlp returned status {result} for {video["url"]}')

    mp4s = sorted(out_dir.glob('source*.mp4'), key=lambda p: p.stat().st_mtime, reverse=True)
    if not mp4s:
        raise RuntimeError(f'No MP4 produced for {video["url"]}; inspect yt-dlp logs above')

    source = mp4s[0]
    if source != final:
        if final.exists():
            final.unlink()
        source.replace(final)
    if final.stat().st_size < 1_000_000:
        raise RuntimeError(f'Downloaded file is unexpectedly small: {final.stat().st_size} bytes')
    logging.info('Source ready: %s (%d MB)', final, final.stat().st_size // 1_000_000)
    return final


def probe(path):
    cmd = [
        'ffprobe', '-v', 'error',
        '-show_entries', 'format=duration:stream=index,codec_type,width,height,r_frame_rate',
        '-of', 'json', str(path),
    ]
    data = subprocess.check_output(cmd, text=True)
    return json.loads(data)
