# Contributing

Thanks for helping. Issues and pull requests are welcome.

**Never post real recordings, transcripts, summaries or API keys.** Reproduce the problem with a made-up call and a synthetic voice.

## Setup

```bash
git clone https://github.com/luckynick/calls-ai-summary.git
cd calls-ai-summary
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
```

Before you open a pull request:

```bash
ruff check .
pytest
```

These tests need no Whisper model, network or Claude account. Two more sets start from real audio files:

```bash
pytest -m e2e       # audio to transcript, downloads the 1.6 GB Whisper model once
pytest -m claude    # audio to speakers and summary, uses your Claude subscription
```

CI runs the first set. Run the second one yourself when you change the prompts, `SYSTEM`, `SPEAKERS`, `LOOK` or `ask_claude()`.

The recordings in `tests/e2e/` are invented scenes with synthetic voices, built by `tests/e2e/make_audio.py`. Add a scene there if you need one. Real voices, people and conversations are never accepted, not even your own.

## Good things to work on

- **Prompts** for other kinds of calls: interviews, support, one-on-ones. Add a file to `prompts/` and say in the pull request what you tried it on.
- **Languages.** Tell us how well recognition worked in yours.
- **Reports from real setups:** Linux, Windows, other recorders, ElevenLabs.

For a larger change, open an issue first so we can agree on the approach.

## Design rules

These are deliberate. Please keep them:

- **Claude runs only through a subscription login,** never an API key. `ask_claude()` hides API variables and refuses other logins.
- **The model never writes timecodes.** It cites reply numbers and `insert_timecodes()` turns them into times.
- **Summaries are Markdown, not a JSON schema,** so a prompt can ask for any format.
- **ffmpeg decodes the audio.** Passing file paths to faster-whisper 1.2.1 crashes with PyAV 19.
- **One file must be enough.** Whatever a new option decides, `callnotes recording.m4a` has to decide by itself.
- **It stays small.** Meeting bots, realtime, a database and a web UI are out of scope for now.

By taking part you agree to the [Code of Conduct](CODE_OF_CONDUCT.md). Contributions are released under the [MIT license](LICENSE).
