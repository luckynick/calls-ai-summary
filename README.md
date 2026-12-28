# calls-ai-summary

[![CI](https://github.com/luckynick/calls-ai-summary/actions/workflows/ci.yml/badge.svg)](https://github.com/luckynick/calls-ai-summary/actions/workflows/ci.yml)

Turn a call recording into a transcript with timecodes and a summary. One command, one file:

```bash
callnotes call.m4a
```

It works out the rest by itself: how many people talk and what their names are, which language they speak, and what kind of call it was. When it is not sure, it asks you.

- **Timecodes you can check.** The model cites replies and the script inserts the times.
- **Your prompt, your structure.** A prompt is a plain Markdown file. Four are included, and Claude picks the one that fits.
- **About 100 languages.** The summary can be in another one than the call.
- **Private by default.** Whisper runs on your computer, so the audio does not leave it. Only the text goes to Claude, and for a video also a few pictures of it.
- **No API key.** Everything runs through [Claude Code](https://code.claude.com/docs/en/setup) on your Claude subscription.

## What you get

A folder next to the recording with the transcript and the summary. This is a real one, from an [invented call](tests/e2e) where two people share one audio track:

```markdown
## Decisions
- Plant the ten tomato plants next to the fence because it is sunny there. Proposed by Robin, agreed by Kim [00:12-00:19].
- Robin waters the plants every evening this week [00:16-00:23].

## Tasks
| Who | What | Due | Timecode |
|---|---|---|---|
| Robin | Water the tomato plants every evening | This week | [00:16-00:23] |
| Kim | Buy the soil | Friday | [00:24] |
```

## Install

1. Install [Claude Code](https://code.claude.com/docs/en/setup) and log in once with your Claude subscription: `claude auth login`
2. Install [pipx](https://pipx.pypa.io/stable/installation/): `brew install pipx` on a Mac, `sudo apt install pipx` on Ubuntu or Debian
3. Install callnotes:

   ```bash
   pipx install git+https://github.com/luckynick/calls-ai-summary.git
   ```

It needs Python 3.10 or newer. The first recording also downloads the Whisper model, about 1.6 GB, and a 30 MB model that compares voices.

## Use

```bash
callnotes call.m4a                         # audio or video: m4a, mp3, wav, mp4, mkv...
callnotes call.m4a --lang es               # summary in another language
callnotes call.m4a --prompt sales          # a prompt you choose
callnotes kim.m4a robin.m4a               # one call, one file per person
callnotes call.m4a --ask                   # correct a mistake
```

Everything lands in `call-notes/`. Run the command again for another summary: the transcript is reused, so it takes seconds.

### When it is not sure

It asks right in the terminal, and only if a wrong guess would spoil the transcript: how many people talk, which language it is, whether a name belongs to this person, when a second file started. The likely answers are listed with the reason for each, the best one first, so Enter is usually enough:

```
? How many people talk in room.mp4? (Use arrow keys)
 » 3  (the talk suggests it)
   2  (by voice: Speaker 1, Tom)
   Another number...

  [00:30] Hello everybody, sorry I am late. The bus is booked.
? Who says this? (Use arrow keys)
 » Leo  (a guess from the talk)
   Max
   Not clear, leave it without a name
   Play the voice
   Another name...
```

What it can work out, it does not ask about. Two voices that sound alike are no question if the talk makes clear who both people are. Most recordings need no answers at all, and what you answer is remembered for this recording.

To correct any guess or to name the speakers, add `--ask`. It also asks which language and what kind of notes you want. The audio is not transcribed again. `--no-ask` never stops to ask and lists the doubts at the end.

### When the words are not enough

"Let us take the last one" says nothing without the screen. If the recording is a video, Claude finds such places in the transcript and gets one picture for each, 12 at most. In the summary "the last one" becomes "Old water mill, 6 km". The pictures are saved in `call-notes/frames` and shown in the transcript. `--no-frames` turns this off and saves tokens.

### Prompts

| Prompt | For |
|---|---|
| `general` | anything, also voice memos |
| `status` | decisions, tasks, blockers |
| `sales` | needs, objections, budget, next steps |
| `discovery` | how somebody works today and what hurts |

For your own, create `prompts/hr.md` in the folder you run the command from. Describe what you need in plain words and any language, then add `--prompt hr`. Without `--prompt`, Claude chooses among yours and the included ones. You do not need to mention timecodes.

### How speakers are found

With several audio tracks, people on different tracks are different speakers. Within one track a small model compares the voices on your computer. It needs no account or token. Claude then sees only the text, finds the names, and decides who said the very short lines.

In a test on three real meetings from the [AMI corpus](https://groups.inf.ed.ac.uk/ami/corpus/) (ES2004a, IS1009a, TS3003a, 14-25 minutes, 4 people each) 90-94% of the words got the right speaker, and 96-99% where only one person was talking. The settings were tuned on the first meeting only. In the third one, two people who said fewer than 50 words each were found only after the question "How many people talk?" was answered. Expect more mistakes when people talk at once, sound alike, or say very little. For more certainty:

- run with `--ask` and say how many people there are
- record each side on its own track, see [Recording in OBS](#recording-in-obs)
- or use `asr: elevenlabs`, a paid cloud service

## Options in call.yaml

You do not need this file for everyday use. The command writes it for you, and what you change there goes before your answers. You can also write it yourself, put the recording next to it and run `callnotes <folder>`. [calls/example/call.yaml](calls/example/call.yaml) shows common cases.

| Option | Default | Meaning |
|---|---|---|
| `tracks` | required | Who is recorded where: `file`, `stream`, `speaker` or `diarize: true`, `speakers`, `language`, `offset` |
| `language` | `auto` | Language of the recording: a code such as `de`, a list to choose from such as `[es, pt, en]`, or `auto` |
| `summary_language` | `auto` | Language of the summary. `auto` is the one spoken most |
| `prompt` | `auto` | Prompt name or path |
| `names` | none | Renames speakers, for example `{Speaker 1: Kim}` |
| `frames` | `true` | `false` never shows Claude pictures of the video |
| `asr` | `local` | `local` is Whisper, `elevenlabs` needs `ELEVENLABS_API_KEY` |
| `llm_model` | `sonnet` | Claude model, for example `opus` |
| `asr_model` | per `asr` | Another Whisper or ElevenLabs model |

`callnotes transcribe <folder>` and `callnotes summarize <folder>` run one step only.

## Recording in OBS

Separate tracks tell who is speaking without any guessing.

1. Add two sources: your microphone and the system audio (macOS Audio Capture on a Mac).
2. Edit → Advanced Audio Properties: leave only Track 1 for the microphone and only Track 2 for system audio.
3. Settings → Output → Advanced → Recording: tick Audio Tracks 1 and 2, format mkv.
4. Wear headphones. Without them the microphone hears the other side and the transcript gets messy.

## Privacy

- The audio stays on your computer, unless you choose `asr: elevenlabs`.
- The transcript text goes to Claude, and so do the prompts in your `prompts/` folder.
- For a video, up to 12 pictures of it go to Claude too. They can show faces, names and anything else that was on the screen. `--no-frames` prevents that.
- Voices are compared within one recording only. Nothing about them is saved.
- Many places require consent before you record a call. Ask first.
- Keep recordings out of git. In a clone of this repository, `calls/` is already ignored.

## Limits

- One track is transcribed in one language. If people mix languages, give each one a track.
- Whisper runs on the processor. On an Apple M2, an hour of audio takes roughly 10 to 15 minutes per track.
- Not tried yet: the real ElevenLabs service, and a full run on Windows.
- API keys in your environment are ignored on purpose. Summaries count toward your Claude subscription limits.
- Speech recognition, speakers and summaries can be wrong. The script warns about what it can notice. Check anything important against the recording.

## Contributing

Bug reports, prompts and pull requests are welcome. Start with [CONTRIBUTING.md](CONTRIBUTING.md), and never attach real recordings or transcripts.

## License

[MIT](LICENSE)
