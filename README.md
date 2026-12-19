# Transcribe

Turns YouTube videos and playlists into plain-text transcripts.

It uses the video's own captions when there are any (fast, no AI involved). Only when a video has
no captions at all does it download the audio and run [Whisper](https://github.com/SYSTRAN/faster-whisper)
locally, on the GPU if you have one.

## Setup

Needs Python 3.10+.

```powershell
py -3 -m pip install --user -r requirements.txt
```

`faster-whisper` is only used for videos without captions. With an NVIDIA GPU it runs on CUDA;
otherwise it falls back to the CPU, which works but is slow. The first Whisper run downloads the
model (about 3 GB for `large-v3`).

## Use

Double-click `transcribe.bat` and paste links one at a time, or pass them on the command line:

```powershell
transcribe.bat https://www.youtube.com/watch?v=jNQXAC9IVRw
transcribe.bat <playlist-url> --timestamps
```

Each video becomes `transcripts\<title> [<video id>].txt`, with the title, link and caption source
at the top.

| Option | What it does |
|---|---|
| `--timestamps` | Put `[hh:mm:ss]` before each line |
| `--lang en,de` | Preferred caption languages, in order (default `en`) |
| `--whisper` | Ignore captions and always use Whisper |
| `--model NAME` | Whisper model, e.g. `medium` or `small` for speed (default `large-v3`) |
| `--out DIR` | Output folder (default `transcripts` next to the script) |

Caption preference: manual captions in your language, then auto-generated in your language, then
any manual captions, then any auto-generated ones.

Transcripts are of other people's videos, so the `transcripts` folder is kept out of git.

## License

MIT. See [LICENSE](LICENSE).
