# Contributing

Thanks for helping. Issues and pull requests are welcome.

**Never post real recordings, transcripts, summaries or API keys.** Reproduce the problem with a made-up call and a synthetic voice.

## Setup

```bash
git clone https://github.com/luckynick/calls-ai-summary.git
cd calls-ai-summary
uv venv --python 3.13 && source .venv/bin/activate
uv pip install -e ".[dev]"
```

Any Python from 3.10 to 3.13 will do; the speech libraries are not built for the newest ones yet. To have the `callnotes` command run your checkout, with every change you make:

```bash
uv tool install --python 3.13 --editable .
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

CI runs the first set. Run the second one yourself when you change the prompts, `SYSTEM`, `SPEAKERS`, `LOOK`, `DOCUMENTS` or `ask_claude()`.

The recordings in `tests/e2e/` are invented scenes with synthetic voices, built by `tests/e2e/make_audio.py`. Add a scene there if you need one. Real voices, people and conversations are never accepted, not even your own.

## Good things to work on

- **Prompts** for other kinds of calls: interviews, support, one-on-ones. Add a file to `prompts/` and say in the pull request what you tried it on.
- **Kinds of recordings** that need more than words: hearings, depositions, lectures. See "Extensions" below.
- **Languages.** Tell us how well recognition worked in yours.
- **Reports from real setups:** Linux, Windows, other recorders, ElevenLabs.

For a larger change, open an issue first so we can agree on the approach.

## Extensions

A use case with needs of its own is added in two parts, and the line between them is the first thing a review looks at:

- **A mistake that can happen in any recording is fixed in the engine, for everybody.** The scene `tests/e2e/board` shows that an answer of one word gets the voice of the person who talks around it. The fix, `short_replies()`, and the `(?)` mark for a guessed speaker help every call.
- **What is known about one kind of recording goes into its prompt file:** what matters there and what the result looks like. That is words, and a setting where the engine has to behave differently. Such a prompt does not have to live in this repository: the command reads `./prompts` of the folder it is run from first, so a folder of your own with the prompts of one line of work, and the tests for them, can stand on top of the engine. The included prompts have no settings; the tests bring one, `tests/prompts/record.md`.

The places where a prompt file reaches the engine:

| Step | What the prompt gives | In the code |
|---|---|---|
| Choosing | Its first sentence says when it fits (up to the first full stop or colon, 100 characters at most). The file name is letters, digits, `-` and `_`, and not `tasks`, `null` or `auto` | `prompt_titles()` |
| Names | `names: confirm` | `name_people()` |
| Notes | The task, in plain words | `summarize()` |

A setting lives in the closed list `SETTINGS`. A new one needs a finding: a run where the transcript or the notes were wrong, and a run that shows the setting puts it right. A setting never gets another meaning later, and a prompt written for a newer version still works on any version from this one on: a line that this version does not know is left out with a warning. Settings are plain `name: value` lines and are not read as YAML. A page that only begins with a rule and some text is no block of settings: the block has to hold a setting from the list, or nothing but `name: value` lines.

A prompt cannot change what is heard, how voices are compared, the texts `SPEAKERS` and `SYSTEM`, how timecodes are written or how Claude is run. It names no path, command, model or service, and it brings no code. Its first sentence is printed and sent as letters, digits and plain punctuation only. If a kind of recording ever needs code of its own, that will come through installed Python packages and never from a folder next to a recording.

## Design rules

These are deliberate. Please keep them:

- **Claude runs only through a subscription login,** never an API key. `ask_claude()` hides API variables and refuses other logins.
- **The model never writes timecodes.** It cites reply numbers and `insert_timecodes()` turns them into times.
- **Summaries are Markdown, not a JSON schema,** so a prompt can ask for any format.
- **ffmpeg decodes the audio.** Passing file paths to faster-whisper 1.2.1 crashes with PyAV 19.
- **One file must be enough.** Whatever a new option decides, `callnotes recording.m4a` has to decide by itself.
- **The answer about the speakers carries a word of the run.** `tell_speakers()` asks Claude to copy it into its JSON, so an answer that a paper or the talk holds, and that Claude only quotes, is not taken for its own.
- **It stays small.** Meeting bots, realtime, a database and a web UI are out of scope for now.
- **A folder that came with a recording cannot make a file from elsewhere a paper or a prompt.** No option holds a path to a paper: papers are the text files in the `documents` folder of a call. A path to a prompt counts only after `--prompt`, which the user typed. A link, or a second name of a file elsewhere, is not followed in either place: `own_file()` is the check for a file, and `linked_folder()` for a paper named through a folder that is a link. Three kinds of linked folders cannot have come with a recording and are followed: one that the recording is reached through too, one right in the home folder, one at the top of the disk. (`tracks` in a `call.yaml` still name the recordings, wherever they lie.)
- **Nothing is written through a link.** A call folder may have come with a recording, so `no_links()` stops the run if one of the files that callnotes writes there leads elsewhere.
- **What goes to Claude is said first.** Papers and prompts that did not come with callnotes are named before the text is sent, each one of them.

By taking part you agree to the [Code of Conduct](CODE_OF_CONDUCT.md). Contributions are released under the [MIT license](LICENSE).
