"""Transcribe YouTube videos.

Uses the video's own captions when it has any (fast, no AI involved).
Only if a video has no captions at all does it download the audio and run
Whisper locally on the GPU.

Usage:
    transcribe <url> [<url> ...]          # videos or playlists
    transcribe                            # interactive: paste links one at a time
Options:
    --timestamps     include [hh:mm:ss] timestamps in the .txt
    --lang en,de     preferred caption languages (default: en)
    --whisper        skip captions and always use Whisper
    --model NAME     Whisper model (default: large-v3)
    --out DIR        output folder (default: ./transcripts next to this script)
"""

import argparse
import os
import re
import sys
import tempfile
from pathlib import Path

import yt_dlp
from youtube_transcript_api import YouTubeTranscriptApi
from youtube_transcript_api._errors import (
    NoTranscriptFound,
    TranscriptsDisabled,
)

DEFAULT_OUT = Path(__file__).resolve().parent / "transcripts"


# ---------------------------------------------------------------- helpers

def ts(seconds: float) -> str:
    s = int(seconds)
    return f"{s // 3600:02d}:{s % 3600 // 60:02d}:{s % 60:02d}"


def safe_name(name: str) -> str:
    name = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "", name).strip().rstrip(".")
    return name[:150] or "untitled"


def expand_urls(urls):
    """Resolve each URL (video or playlist) to (video_id, title) pairs."""
    opts = {"quiet": True, "no_warnings": True, "extract_flat": "in_playlist", "skip_download": True}
    with yt_dlp.YoutubeDL(opts) as ydl:
        for url in urls:
            try:
                info = ydl.extract_info(url, download=False)
            except Exception as e:
                print(f"  ! could not read {url}: {e}")
                continue
            if info.get("_type") == "playlist":
                entries = [e for e in info.get("entries") or [] if e]
                print(f"Playlist: {info.get('title')} ({len(entries)} videos)")
                for e in entries:
                    yield e["id"], e.get("title") or e["id"]
            else:
                yield info["id"], info.get("title") or info["id"]


# ---------------------------------------------------------------- captions

def get_captions(video_id: str, langs):
    """Return (segments, description) from YouTube captions, or None if the video has none.

    Preference: manual captions in a preferred language, auto captions in a
    preferred language, then any manual, then any auto (original language).
    """
    api = YouTubeTranscriptApi()
    try:
        tlist = api.list(video_id)
    except (TranscriptsDisabled, NoTranscriptFound):
        return None

    transcripts = list(tlist)
    if not transcripts:
        return None

    def pick():
        for finder in (tlist.find_manually_created_transcript, tlist.find_generated_transcript):
            try:
                return finder(langs)
            except NoTranscriptFound:
                pass
        manual = [t for t in transcripts if not t.is_generated]
        return (manual or transcripts)[0]

    t = pick()
    fetched = t.fetch()
    segments = [(s.start, s.text) for s in fetched]
    kind = "auto-generated" if t.is_generated else "manual"
    return segments, f"YouTube captions ({kind}, {t.language})"


# ---------------------------------------------------------------- whisper

_model = None


def _add_cuda_dll_dirs():
    """faster-whisper needs cuBLAS/cuDNN; pip installs them under site-packages/nvidia/*/bin."""
    import site
    roots = site.getsitepackages() + [site.getusersitepackages()]
    for root in roots:
        nv = Path(root) / "nvidia"
        if nv.is_dir():
            for bin_dir in nv.glob("*/bin"):
                os.add_dll_directory(str(bin_dir))
                os.environ["PATH"] = str(bin_dir) + os.pathsep + os.environ["PATH"]


def whisper_transcribe(video_id: str, model_name: str):
    global _model
    try:
        from faster_whisper import WhisperModel
    except ImportError:
        raise RuntimeError("faster-whisper isn't installed: py -m pip install --user faster-whisper")

    if _model is None:
        _add_cuda_dll_dirs()
        print(f"  loading Whisper '{model_name}' (first run downloads the model)...")
        try:
            _model = WhisperModel(model_name, device="cuda", compute_type="float16")
        except Exception as e:
            print(f"  ! GPU unavailable ({e}); falling back to CPU (slow)")
            _model = WhisperModel(model_name, device="cpu", compute_type="int8")

    with tempfile.TemporaryDirectory() as tmp:
        print("  downloading audio...")
        opts = {
            "quiet": True, "no_warnings": True, "noprogress": True,
            "format": "bestaudio/best",
            "outtmpl": os.path.join(tmp, "audio.%(ext)s"),
        }
        with yt_dlp.YoutubeDL(opts) as ydl:
            ydl.download([f"https://www.youtube.com/watch?v={video_id}"])
        audio = next(Path(tmp).iterdir())

        print("  transcribing with Whisper...")
        seg_iter, info = _model.transcribe(str(audio), vad_filter=True, beam_size=5)
        segments = []
        for seg in seg_iter:
            segments.append((seg.start, seg.text.strip()))
            print(f"\r  ...{ts(seg.end)} / {ts(info.duration)}", end="", flush=True)
        print()
    return segments, f"Whisper {model_name} (language: {info.language})"


# ---------------------------------------------------------------- main

def transcribe_one(video_id, title, args, out_dir: Path):
    print(f"\n> {title}  [{video_id}]")
    result = None
    if not args.whisper:
        try:
            result = get_captions(video_id, args.lang)
        except Exception as e:
            print(f"  ! couldn't fetch captions: {e}")
        if result is None:
            print("  no captions on this video -> using Whisper")
    if result is None:
        result = whisper_transcribe(video_id, args.model)

    segments, source = result
    print(f"  source: {source}")

    if args.timestamps:
        body = "\n".join(f"[{ts(start)}] {text}" for start, text in segments)
    else:
        body = " ".join(text.replace("\n", " ") for _, text in segments)
        body = re.sub(r"\s+", " ", body).strip()

    header = f"{title}\nhttps://www.youtube.com/watch?v={video_id}\nSource: {source}\n\n"
    path = out_dir / f"{safe_name(title)} [{video_id}].txt"
    path.write_text(header + body + "\n", encoding="utf-8")
    print(f"  saved: {path}")


def main():
    p = argparse.ArgumentParser(description="Transcribe YouTube videos (captions first, Whisper as fallback).")
    p.add_argument("urls", nargs="*", help="YouTube video or playlist URLs")
    p.add_argument("--timestamps", action="store_true", help="include timestamps")
    p.add_argument("--lang", default="en", help="preferred caption languages, comma-separated (default: en)")
    p.add_argument("--whisper", action="store_true", help="always use Whisper, ignore captions")
    p.add_argument("--model", default="large-v3", help="Whisper model (default: large-v3)")
    p.add_argument("--out", type=Path, default=DEFAULT_OUT, help="output folder")
    args = p.parse_args()
    args.lang = [l.strip() for l in args.lang.split(",") if l.strip()]
    args.out.mkdir(parents=True, exist_ok=True)

    def run(urls):
        for vid, title in expand_urls(urls):
            try:
                transcribe_one(vid, title, args, args.out)
            except Exception as e:
                print(f"  ! failed: {e}")

    if args.urls:
        run(args.urls)
    else:
        print("Paste a YouTube link and press Enter (blank line to quit).")
        while True:
            try:
                url = input("\nlink> ").strip()
            except (EOFError, KeyboardInterrupt):
                break
            if not url:
                break
            run([url])


if __name__ == "__main__":
    sys.exit(main())
