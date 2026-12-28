# calls-ai-summary

[![CI](https://github.com/luckynick/calls-ai-summary/actions/workflows/ci.yml/badge.svg)](https://github.com/luckynick/calls-ai-summary/actions/workflows/ci.yml)

Turn a call recording from any platform into a transcript with timecodes, then into a summary driven by your own prompt.

**English** | [Українська](README.uk.md)

- **Your prompt, your structure.** A prompt is a plain Markdown file. Sales, discovery and status calls are included.
- **Timecodes you can check.** The model cites replies and the script inserts the times, so it does not make them up.
- **About 100 languages,** and each side of the call can speak its own. The summary language is set separately.
- **Transcription on your computer.** Whisper runs locally, so the audio does not leave it by default.
- **No API key.** Summaries run through [Claude Code](https://code.claude.com/docs/en/setup) on your Claude subscription.

## What you get

Part of a real summary of an invented call from [the tests](tests/e2e), where one person spoke English and the other Spanish:

```markdown
## Decisions
- Picnic is set for Saturday morning, proposed by Sam and agreed by Alex [00:04-00:12].
- The music will be decided on Thursday, proposed by Sam and agreed by Alex [00:22-00:30].

## Tasks

| Who | What | Due | Timecode |
|---|---|---|---|
| Sam | Bring the tables and chairs | Saturday morning (picnic) | [00:13] |
| Alex | Bring the sandwiches and lemonade | Saturday morning (picnic) | [00:18] |
| Sam and Alex | Decide on the music | Thursday | [00:22-00:30] |
```

## Install

You need Python 3.10+, ffmpeg, and [Claude Code](https://code.claude.com/docs/en/setup) with a Claude subscription. On a Mac:

```bash
brew install ffmpeg pipx
pipx install git+https://github.com/luckynick/calls-ai-summary.git
claude auth login      # once, with your claude.ai account
```

Or run it from source:

```bash
git clone https://github.com/luckynick/calls-ai-summary.git
cd calls-ai-summary
python3 -m venv .venv && source .venv/bin/activate
pip install -e .
```

## Usage

1. Make a folder for the call, for example `calls/demo`, and put the recording in it.
2. Add a `call.yaml` next to it:

   ```yaml
   language: en            # or de, es, fr..., or auto
   summary_language: en
   prompt: sales
   tracks:
     - {file: call.mkv, stream: 0, speaker: Me}
     - {file: call.mkv, stream: 1, speaker: Client, language: es}
   ```

3. Run:

   ```bash
   callnotes transcribe calls/demo
   callnotes summarize  calls/demo
   callnotes summarize  calls/demo --prompt status --lang es
   ```

Run `transcribe` once per call. Run `summarize` as often as you like: each prompt and language gets its own file, such as `summary-status-es.md`.

The first local transcription downloads the Whisper model, about 1.6 GB.

### Options in call.yaml

| Option | Default | Meaning |
|---|---|---|
| `asr` | `local` | `local` is Whisper on your computer. `elevenlabs` is a cloud service that can tell speakers apart |
| `language` | `auto` | Language of the recording, also per track: a code such as `de`, a list to choose from such as `[es, pt, en]`, or `auto`. The narrower, the more reliable |
| `summary_language` | `en` | Language of the summary. `--lang` overrides it |
| `prompt` | `sales` | Prompt name or path. `--prompt` overrides it |
| `tracks` | required | Who is recorded where: `file`, `stream`, `speaker` or `diarize: true`, `offset` |
| `names` | none | Renames speakers without transcribing again |
| `llm_model` | `sonnet` | Claude model, for example `opus` |
| `asr_model` | per `asr` | Another Whisper or ElevenLabs model |

[calls/example/call.yaml](calls/example/call.yaml) covers the common cases: OBS, several people on one side, one mixed file, and one Zoom file per participant.

## Your own prompt

Create `prompts/hr.md` in the folder you run the command from and use `--prompt hr`. Describe what you need and in what structure, in plain words and any language. Your file wins over an included prompt with the same name. You do not need to mention timecodes.

The included ones are in [prompts/](prompts).

## Recording two tracks in OBS

Separate tracks tell the script who is speaking without any guessing.

1. Add two sources: your microphone and macOS Audio Capture (system audio).
2. Edit → Advanced Audio Properties: leave only Track 1 for the microphone and only Track 2 for system audio.
3. Settings → Output → Advanced → Recording: tick Audio Tracks 1 and 2, format mkv.
4. Wear headphones. Without them the microphone hears the other side and the transcript gets messy.

In `call.yaml`, Track 1 is `stream: 0` and Track 2 is `stream: 1`.

## Privacy

- With `asr: local` the audio stays on your computer. With `asr: elevenlabs` it is sent to ElevenLabs.
- `summarize` always sends the transcript text to Claude.
- In a clone of this repository, `calls/` is ignored by git except for the example config. Anywhere else, keep recordings out of git yourself.
- Many places require consent before you record a call. Ask first.

## Limits

- This is an early version, developed on macOS. Windows has not been tried.
- `asr: local` expects one person and one language per track. For several people on a track, use `asr: elevenlabs` with `diarize: true`. It needs `ELEVENLABS_API_KEY` and has not been tested against the real service yet.
- Summaries count toward the limits of your Claude subscription. API keys in your environment are ignored on purpose.
- Languages are the ones Whisper knows, listed in `LANGUAGES` in [callnotes.py](callnotes.py). Quality varies by language, so try a short recording first.
- Speech recognition and summaries make mistakes. The script warns about replies that do not exist, times the model wrote itself, and echo between tracks. Check anything important against the recording.

## Contributing

Bug reports, prompts and pull requests are welcome. Start with [CONTRIBUTING.md](CONTRIBUTING.md), and never attach real recordings or transcripts.

## License

[MIT](LICENSE)
