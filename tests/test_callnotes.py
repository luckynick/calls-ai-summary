"""Fast tests: no Whisper model, no network, no Claude account."""
import json
import subprocess
from pathlib import Path

import numpy as np
import pytest

import callnotes
from callnotes import Word

ROOT = Path(__file__).resolve().parent.parent

REPLIES = [
    {"id": 1, "start": 0.0, "end": 4.0, "speaker": "Me", "text": "Hello"},
    {"id": 2, "start": 65.0, "end": 70.0, "speaker": "Client", "text": "Twenty people are coming"},
    {"id": 3, "start": 71.0, "end": 80.0, "speaker": "Me", "text": "Great"},
]


def make_call(folder, config, *files):
    (folder / "call.yaml").write_text(config, encoding="utf-8")
    for name in files:
        (folder / name).touch()
    return folder


# ---------- config ----------

def test_track_language_falls_back_to_call_language(tmp_path):
    make_call(tmp_path, "language: es\ntracks:\n"
              "  - {file: a.wav, speaker: A}\n"
              "  - {file: a.wav, speaker: B, language: pt}\n", "a.wav")
    assert [t["languages"] for t in callnotes.load_call(tmp_path)["tracks"]] == [["es"], ["pt"]]


@pytest.mark.parametrize("value, expected", [
    ("de", ["de"]),
    ("no", ["no"]),  # YAML turns this one into False
    ("[es, pt, no]", ["es", "pt", "no"]),
    ("auto", list(callnotes.LANGUAGES)),
])
def test_language_can_be_one_a_few_or_any(tmp_path, value, expected):
    make_call(tmp_path, f"tracks: [{{file: a.wav, speaker: A, language: {value}}}]", "a.wav")
    assert callnotes.load_call(tmp_path)["tracks"][0]["languages"] == expected


@pytest.mark.parametrize("config, message", [
    ("asr: local", "no tracks"),
    ("asr: other\ntracks: [{file: a.wav, speaker: A}]", "asr must be one of"),
    ("tracks: [{speaker: A}]", "file is not set"),
    ("tracks: [{file: missing.wav, speaker: A}]", "file not found"),
    ("tracks: [{file: a.wav, speaker: A, language: xx}]", "unknown language xx"),
    ("tracks: [{file: a.wav, speaker: A, language: []}]", "unknown language"),
    ("tracks: [{file: a.wav}]", "set speaker"),
])
def test_bad_config_is_explained(tmp_path, config, message):
    make_call(tmp_path, config, "a.wav")
    with pytest.raises(SystemExit, match=message):
        callnotes.load_call(tmp_path)


def test_example_config_is_valid(tmp_path):
    example = (ROOT / "calls/example/call.yaml").read_text(encoding="utf-8")
    make_call(tmp_path, example, "call.mkv")
    assert len(callnotes.load_call(tmp_path)["tracks"]) == 2


# ---------- languages ----------

def test_languages_are_the_ones_whisper_knows():
    from faster_whisper.tokenizer import _LANGUAGE_CODES
    assert set(callnotes.LANGUAGES) == set(_LANGUAGE_CODES)
    assert callnotes.LANGUAGES["ht"] == "Haitian Creole"


@pytest.mark.parametrize("languages, expected", [
    (["es", "pt", "en"], "es"),
    (list(callnotes.LANGUAGES), "gl"),
    (["de"], "de"),
])
def test_detection_stays_within_the_given_languages(monkeypatch, languages, expected):
    class Model:
        def detect_language(self, audio, **kwargs):
            return "gl", 0.6, [("gl", 0.6), ("es", 0.3), ("pt", 0.1)]

        def transcribe(self, audio, language, **kwargs):
            return [], language

    monkeypatch.setattr(callnotes, "whisper", lambda name: Model())
    track = {"file": "a.wav", "languages": languages, "audio": []}
    assert callnotes.asr_local(track, "fake") == ([], expected)


def test_unknown_summary_language_is_explained(tmp_path):
    make_call(tmp_path, "tracks: [{file: a.wav, speaker: Me}]", "a.wav")
    (tmp_path / "transcript.json").write_text(json.dumps({"replies": REPLIES}))
    with pytest.raises(SystemExit, match="unknown language xx"):
        callnotes.summarize(tmp_path, "status", "xx")


# ---------- words -> replies ----------

def test_replies_split_on_speaker_and_pause():
    words = [Word(0, 1, " Hi", "a"), Word(1, 2, " there", "a"),
             Word(2, 3, " Hello", "b"), Word(9, 10, " Anyone?", "b")]
    replies = callnotes.to_replies(words, str, offset=10)
    assert [(r["speaker"], r["text"]) for r in replies] == [
        ("a", "Hi there"), ("b", "Hello"), ("b", "Anyone?")]
    assert (replies[0]["start"], replies[0]["end"]) == (10, 12)


def test_diarized_speakers_are_numbered_across_tracks():
    counters = {}
    first = callnotes.speaker_namer({"speaker": "Client", "diarize": True}, counters)
    second = callnotes.speaker_namer({"speaker": "Client", "diarize": True}, counters)
    assert [first("x"), first("y"), first("x"), second("x")] == [
        "Client 1", "Client 2", "Client 1", "Client 3"]


def test_echo_is_found_only_when_tracks_overlap():
    def reply(start):
        return {"start": start, "end": start + 3, "text": "we need this by the end of March"}
    assert callnotes.find_echo([[reply(0)], [reply(0.2)]]) == 2
    assert callnotes.find_echo([[reply(0)], [reply(60)]]) == 0


def test_transcribe_merges_tracks_in_time_order(tmp_path, monkeypatch):
    make_call(tmp_path, "tracks:\n"
              "  - {file: a.wav, speaker: Sam}\n"
              "  - {file: b.wav, speaker: Alex, offset: 5}\n")
    for name in ("a.wav", "b.wav"):
        (tmp_path / name).write_text(name)
    monkeypatch.setattr(callnotes, "find_language", lambda track, model: {"en": 1})
    spoken = {"a.wav": [Word(0, 1, " Hi", None), Word(9, 10, " Bye", None)],
              "b.wav": [Word(0, 1, " Hello", None)]}
    monkeypatch.setitem(callnotes.ASR, "local", lambda track, model: (spoken[track["file"]], "en"))
    callnotes.transcribe(tmp_path)
    replies = json.loads((tmp_path / "transcript.json").read_text())["replies"]
    assert [(r["id"], r["start"], r["speaker"]) for r in replies] == [
        (1, 0, "Sam"), (2, 5, "Alex"), (3, 9, "Sam")]
    assert "**[00:05] Alex:** Hello" in (tmp_path / "transcript.md").read_text()


def test_elevenlabs_words_without_times_are_kept(monkeypatch):
    class Response:
        status_code = 200

        def json(self):
            return {"language_code": "en", "words": [
                {"type": "word", "text": "Hi", "start": 1.0, "end": 2.0, "speaker_id": "s1"},
                {"type": "spacing", "text": " "},
                {"type": "word", "text": "there"}]}

    monkeypatch.setenv("ELEVENLABS_API_KEY", "not-a-real-key")
    monkeypatch.setattr(callnotes, "ffmpeg", lambda track, out: Path(out).touch())
    monkeypatch.setattr("requests.post", lambda *args, **kwargs: Response())
    words, _ = callnotes.asr_elevenlabs({"languages": ["en"]}, "scribe_v3")
    assert words == [Word(1.0, 2.0, "Hi", None), Word(2.0, 2.0, " there", None)]


# ---------- timecodes ----------

@pytest.mark.parametrize("text, expected", [
    ("[#2]", "[01:05]"),
    ("[#1-#2]", "[00:00-01:10]"),
    ("[#2\u2013#3]", "[01:05-01:20]"),
    ("[#1, #3]", "[00:00, 01:11]"),
    ("no references", "no references"),
])
def test_references_become_timecodes(text, expected):
    assert callnotes.insert_timecodes(text, REPLIES) == (expected, [])


def test_unknown_references_are_reported():
    assert callnotes.insert_timecodes("[#99]", REPLIES) == ("[?]", [99])


def test_long_calls_show_hours():
    replies = [{"id": 1, "start": 3725, "end": 3730}]
    assert callnotes.insert_timecodes("[#1]", replies)[0] == "[1:02:05]"


# ---------- prompts ----------

def test_own_prompt_wins_over_the_bundled_one(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    assert callnotes.find_prompt("sales") == ROOT / "prompts/sales.md"
    (tmp_path / "prompts").mkdir()
    (tmp_path / "prompts/sales.md").write_text("mine")
    assert callnotes.find_prompt("sales").read_text() == "mine"


def test_missing_prompt_lists_the_available_ones():
    with pytest.raises(SystemExit, match="auto, discovery, general, sales, status"):
        callnotes.find_prompt("nope")


# ---------- audio ----------

def test_ffmpeg_reads_a_stream_and_explains_a_missing_one(tmp_path):
    wav = tmp_path / "tone.wav"
    subprocess.run([callnotes.find_ffmpeg(), "-v", "error", "-f", "lavfi",
                    "-i", "sine=duration=1", str(wav)], check=True)
    track = {"file": "tone.wav", "path": wav}
    assert len(callnotes.ffmpeg(track, "-f", "s16le", "-")) == pytest.approx(32000, abs=200)
    with pytest.raises(SystemExit, match="no audio stream: 1"):
        callnotes.ffmpeg({**track, "stream": 1}, "-f", "s16le", "-")


# ---------- Claude: subscription only ----------

@pytest.fixture
def fake_claude(monkeypatch):
    """Stands in for the claude command and records how it was called."""
    calls = []
    state = {"login": {"loggedIn": True, "authMethod": "claude.ai"},
             "answer": {"result": "Twenty guests [#2]", "stop_reason": "end_turn"},
             "calls": calls}

    def run(cmd, **kwargs):
        calls.append((cmd, kwargs))
        reply = state["login"] if cmd[1] == "auth" else state["answer"]
        return subprocess.CompletedProcess(cmd, 0, json.dumps(reply), "")

    monkeypatch.setattr(callnotes.shutil, "which", lambda name: name)
    monkeypatch.setattr(callnotes.subprocess, "run", run)
    return state


def test_api_keys_never_reach_claude(fake_claude, monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "not-a-real-key")
    monkeypatch.setenv("CLAUDE_CODE_USE_BEDROCK", "1")
    callnotes.ask_claude("system", "message", "sonnet")
    assert len(fake_claude["calls"]) == 2
    for _, kwargs in fake_claude["calls"]:
        assert not [k for k in kwargs["env"]
                    if k.startswith(("ANTHROPIC_", "CLAUDE_CODE_USE_"))]


@pytest.mark.parametrize("login, message", [
    ({"loggedIn": False}, "not logged in"),
    ({"loggedIn": True, "authMethod": "api_key"}, "not a subscription"),
])
def test_other_logins_are_refused_before_anything_is_sent(fake_claude, login, message):
    fake_claude["login"] = login
    with pytest.raises(SystemExit, match=message):
        callnotes.ask_claude("system", "message", "sonnet")
    assert len(fake_claude["calls"]) == 1


def test_without_ffmpeg_the_installed_one_is_used(monkeypatch):
    monkeypatch.setattr(callnotes.shutil, "which", lambda name: None)
    assert Path(callnotes.find_ffmpeg()).is_file()
    assert len(callnotes.streams(ROOT / "tests/e2e/picnic/call.mkv", "Audio")) == 2
    assert callnotes.streams(ROOT / "tests/e2e/picnic/call.mkv", "Video") == []


def test_cut_off_answer_is_refused(fake_claude):
    fake_claude["answer"]["stop_reason"] = "max_tokens"
    with pytest.raises(SystemExit, match="did not finish"):
        callnotes.ask_claude("system", "message", "sonnet")


def test_summarize_writes_a_summary_with_timecodes(fake_claude, tmp_path):
    make_call(tmp_path, "tracks: [{file: a.wav, speaker: Me}]\nnames: {Client: Sam}", "a.wav")
    (tmp_path / "transcript.json").write_text(json.dumps({"replies": REPLIES}))
    callnotes.summarize(tmp_path, "status", "es")
    assert (tmp_path / "summary-status-es.md").read_text() == "Twenty guests [01:05]\n"
    sent = fake_claude["calls"][-1][1]["input"]
    assert "#2 [01:05] Sam: Twenty people are coming" in sent


def test_auto_prompt_is_chosen_by_claude(fake_claude, tmp_path):
    make_call(tmp_path, "tracks: [{file: a.wav, speaker: Me}]", "a.wav")
    (tmp_path / "transcript.json").write_text(
        json.dumps({"replies": REPLIES, "main_language": "es"}))
    fake_claude["answer"]["result"] = "Task: sales\n\nTwenty guests [#2]"
    callnotes.summarize(tmp_path, None, None)
    assert (tmp_path / "summary-sales-es.md").read_text() == "Twenty guests [01:05]\n"
    fake_claude["answer"]["result"] = "Task: made-up\nTwenty guests [#2]"
    callnotes.summarize(tmp_path, None, "en")
    assert (tmp_path / "summary-general-en.md").read_text() == "Twenty guests [01:05]\n"


# ---------- who is talking ----------

def said(*texts):
    return [Word(i, i + 0.9, f" {text}", None) for i, text in enumerate(texts)]


@pytest.fixture
def heard(monkeypatch):
    """tell_speakers with these voices and this answer of Claude. Returns what Claude was sent."""
    def set_up(voices, answer):
        sent = []

        def ask(system, message, model):
            sent.append(message)
            return answer or callnotes.die("limit reached")

        monkeypatch.setattr(callnotes, "find_voices",
                            lambda audio, words, people: (voices, (False, 0)))
        monkeypatch.setattr(callnotes, "ask_claude", ask)
        return sent
    return set_up


MIXED = {"file": "a.wav", "diarize": True, "audio": None}


def test_voices_become_people(heard):
    sent = heard([0, 1, 1, 2, 0], """```json
        {"people": [{"name": "Kim", "voices": [1, 3]}, {"name": null, "voices": [2]}],
         "lines": {}}```""")
    # the voice changes in the middle of the second sentence
    words = [Word(0, 1.5, " Hi.", None), Word(2, 3.5, " Hello,", None), Word(3.5, 4, " Kim.", None),
             Word(4, 5.5, " How", None), Word(5.5, 7, " nice.", None)]
    told, doubts = callnotes.tell_speakers([MIXED], [words], "m")
    assert [w.who for w in told[0]] == ["Kim", "Speaker 1", "Speaker 1", "Kim", "Kim"]
    assert doubts == {"count": {0: (2, True, {2: "by voice: Kim, Speaker 1",
                                              3: "if two people sound alike"})}, "names": {}}
    assert "#2 (track 1, voice 2) Hello, Kim.\n#3 (track 1, voice 3) How\n" in sent[0]


def test_claude_may_change_only_unclear_lines(heard):
    sent = heard([0, 1, 0], """{"people": [{"name": null, "voices": [1]},
        {"name": null, "voices": [2]}], "lines": {"1": 2, "3": 2}}""")
    words = [Word(0, 3, " A long line.", None), Word(3, 6, " Another one.", None),
             Word(6, 6.4, " Yes.", None)]
    told, _ = callnotes.tell_speakers([MIXED], [words], "m")
    assert [w.who for w in told[0]] == ["Speaker 1", "Speaker 2", "Speaker 2"]
    assert "#1 (track 1, voice 1) A" in sent[0] and "#3 (track 1, voice 1?) Yes." in sent[0]


def test_known_speakers_are_left_alone(heard):
    sent = heard([0], """{"people": [{"name": "Me", "voices": [1]}, {"name": null, "voices": [2]}],
        "lines": {"2": 1}}""")
    tracks = [{"file": "a.wav", "speaker": "Me"},
              {**MIXED, "file": "b.wav", "speaker": "Client", "offset": 0.5}]
    words, _ = callnotes.tell_speakers(tracks, [said("Hi."), said("Hello.")], "m")
    assert [w.who for w in words[0] + words[1]] == [None, "Client 1"]
    assert "track 1: a.wav, only Me talks here" in sent[0]


@pytest.mark.parametrize("answer", ["no idea", "{}", '{"people": [], "lines": {}}', None])
def test_a_bad_answer_leaves_the_voices(heard, capsys, answer):
    heard([0, 1], answer)
    words, _ = callnotes.tell_speakers([MIXED], [said("Hi.", "Yes.")], "m")
    assert [w.who for w in words[0]] == ["Speaker 1", "Speaker 2"]
    assert "told apart by voice only" in capsys.readouterr().err


def prints_of(*people, noise=0.3):
    """Made-up voice prints: each person has a direction of their own, plus some noise."""
    prints = np.eye(64)[list(people)]
    prints = prints + np.random.default_rng(0).normal(size=prints.shape) * noise / 8
    return prints / np.linalg.norm(prints, axis=1, keepdims=True)


@pytest.mark.parametrize("people", [[0], [0, 0, 0], [0, 1], [0, 1, 0, 2, 2, 1], [0, 1, 2, 3] * 20])
def test_people_are_counted(people):
    voices = callnotes.group_voices(prints_of(*people))
    assert len(voices) == len(set(people))
    # and every print is closest to the average of its own person
    nearest = (prints_of(*people) @ voices.T).argmax(axis=1).tolist()
    assert len(set(zip(people, nearest, strict=True))) == len(set(people))


def test_noise_is_not_a_person():
    assert len(callnotes.group_voices(prints_of(*[0, 1] * 10, 2))) == 2


def test_the_number_of_people_can_be_given():
    alike = np.array([[1, 0], [1, 0.1], [0.5, 1], [0.5, 1.1]])
    alike /= np.linalg.norm(alike, axis=1, keepdims=True)
    assert len(callnotes.group_voices(alike)) == 1
    assert len(callnotes.group_voices(alike, people=2)) == 2
    assert len(callnotes.group_voices(prints_of(0, 1, 2), people=2)) == 2


def test_the_voice_may_change_in_a_sentence(monkeypatch):
    # a "recording" where the loudness says who is talking
    audio = np.repeat(np.array([1, 2, 1], dtype=np.float32), 16000 * 6)
    monkeypatch.setattr(callnotes, "voice_prints", lambda sounds: np.array(
        [[1, 0] if np.median(sound) < 1.5 else [0, 1] for sound in sounds], dtype=float))
    words = [Word(i, i + 1, " word", None) for i in range(18)]
    assert callnotes.find_voices(audio, words) == ([0] * 6 + [1] * 6 + [0] * 6, (False, 0))
    assert callnotes.find_voices(audio, words[:1]) == ([0], (False, 0))  # too short to compare


def test_doubtful_voices_are_noticed(monkeypatch):
    def doubt(*people, alike=0.0):
        directions = np.array([[1, 0], [alike, (1 - alike ** 2) ** 0.5]])
        prints = directions[list(people)]
        return callnotes.doubt_voices(prints, callnotes.group_voices(prints))
    assert doubt(0, 0, 0) == doubt(0, 1, 0, 1) == (False, 0)
    assert doubt(0, 1, 0, 1, alike=0.38) == (True, 0)  # two were found, but it may be one person
    assert doubt(0, 1, 0, 1, alike=0.5) == (False, 2)  # one was found, but it may be two people


def test_voice_features_ignore_loudness():
    sound = np.random.default_rng(0).normal(size=16000).astype(np.float32)
    features = callnotes.voice_features(sound)
    assert features.shape == (98, 80)
    assert np.allclose(features, callnotes.voice_features(sound * 10), atol=0.01)


# ---------- everything at once ----------

@pytest.fixture
def one_command(monkeypatch, tmp_path):
    """callnotes <arguments> with no Whisper and no Claude. Counts the transcriptions."""
    done, speakers = [], {"answer": '{"people": [{"name": null, "voices": [1]}], "lines": {}}'}
    monkeypatch.setattr(callnotes, "sound", lambda track: np.zeros(16000))

    def asr(track, model):
        done.append(track["file"])
        return said("Hi.", "Hello."), track["languages"][0]

    monkeypatch.setitem(callnotes.ASR, "local", asr)
    monkeypatch.setattr(callnotes, "check_claude", lambda: None)
    monkeypatch.setattr(callnotes, "voice_model", lambda: None)
    monkeypatch.setattr(callnotes, "find_language", lambda track, model: {"es": 1})
    monkeypatch.setattr(callnotes, "find_voices", lambda audio, words, people: (
        [i * (people or 1) // len(words) for i in range(len(words))], (False, 0)))
    monkeypatch.setattr(callnotes, "streams", lambda path, kind: ["one"] * (kind == "Audio"))
    monkeypatch.setattr(callnotes, "ask_claude", lambda system, *args: (
        speakers["answer"] if system == callnotes.SPEAKERS
        else go.summary))

    def go(*args):
        monkeypatch.setattr("sys.argv", ["callnotes", *map(str, args)])
        callnotes.main()
        return len(done)
    go.speakers, go.summary = speakers, "Task: status\nHi [#1]"
    return go


def test_one_file_is_enough(one_command, tmp_path):
    (tmp_path / "my call.m4a").touch()
    assert one_command(tmp_path / "my call.m4a") == 1
    folder = tmp_path / "my call-notes"
    assert (folder / "summary-status-es.md").read_text() == "Hi [00:00]\n"

    # again, by file or by folder: another summary, but no new transcription
    assert one_command(tmp_path / "my call.m4a", "--lang", "en") == 1
    assert one_command(folder, "--prompt", "sales") == 1
    assert (folder / "summary-status-en.md").exists()

    # renaming a speaker does not need one either, but other settings do
    config = folder / "call.yaml"
    config.write_text(config.read_text() + "names: {Speaker 1: Kim}\n")
    assert one_command(folder) == 1
    assert "Kim:" in (folder / "transcript.md").read_text()
    config.write_text(config.read_text().replace("language: auto", "language: pt", 1))
    assert one_command(folder) == 2

    # and an old recording may be deleted once it is transcribed
    (tmp_path / "my call.m4a").unlink()
    assert one_command(folder) == 2


def test_several_files_are_tracks_of_one_call(one_command, tmp_path):
    for name in ("a.m4a", "b.m4a"):
        (tmp_path / name).write_text(name)
    assert one_command(tmp_path / "a.m4a", tmp_path / "b.m4a") == 2


@pytest.fixture
def answers(monkeypatch):
    """A user at a terminal, who gives these answers. An empty one is the Enter key."""
    left, asked, typed = [], [], []

    def ask(question, options, other="", type_other=None):
        asked.append(question)
        ask.options.append(options)
        answer = left.pop(0)
        if not answer or answer in options:
            return answer or next(iter(options))
        typed.append(answer)
        return type_other()

    monkeypatch.setattr("sys.stdin.isatty", lambda: True, raising=False)
    monkeypatch.setattr("sys.stdout.isatty", lambda: True, raising=False)
    ask.options = []
    monkeypatch.setattr(callnotes, "type_in", lambda question, guess, **more: typed.pop())
    monkeypatch.setattr(callnotes, "suggest", ask)
    monkeypatch.setattr(callnotes, "choose", lambda question, options, guess: ask(
        question, {guess: "", **options}))
    return left, asked, ask.options


TWO = """{"people": [{"name": "Kim", "voices": [1]},
    {"name": "Jo", "sure": false, "or": ["Lee"], "voices": [2]}]}"""


def test_only_doubts_are_asked_and_only_once(one_command, answers, tmp_path):
    left, asked, options = answers
    recording = tmp_path / "call.m4a"
    recording.write_bytes(b"one")
    one_command.speakers["answer"] = """{"people": [{"name": null, "voices": [1]}],
        "count": {"1": 2}}"""
    left[:] = []
    with pytest.raises(IndexError):  # stopped at the question, as with Ctrl+C
        one_command(recording)
    left[:] = [""]  # yes, two people. Missing names are no reason to ask
    assert one_command(recording) == 1  # Whisper has not run again
    assert asked == ["How many people talk in call.m4a?"] * 2
    assert options[0] == {2: "2  (the talk suggests it)", 1: "1  (by voice: Speaker 1)"}

    asked.clear()
    (tmp_path / "call-notes/transcript.json").unlink()
    one_command.speakers["answer"] = TWO
    left[:] = ["Robin"]
    assert one_command(recording) == 1
    assert asked == ["Who says this?"]
    assert list(options[-1])[:2] == ["Jo", "Lee"]
    folder = tmp_path / "call-notes"
    assert "Kim:** Hi." in (folder / "transcript.md").read_text()
    assert "Robin:** Hello." in (folder / "transcript.md").read_text()
    assert (folder / "summary-status-es.md").exists()

    asked.clear()
    assert one_command(recording, "--lang", "en") == 1
    assert asked == []

    # a name belongs to a moment in the recording, so new numbers do not move it
    one_command.speakers["answer"] = TWO.replace("Kim", "Sam")
    left[:] = ["", "", "Alex", "", "sales", "French"]
    assert one_command(recording, "--ask") == 1
    text = (folder / "transcript.md").read_text()
    assert "Alex:** Hi." in text and "Robin:** Hello." in text
    assert (folder / "summary-sales-fr.md").exists()

    # another recording with the old name: nothing is taken from the old one
    recording.write_bytes(b"two")
    asked.clear()
    assert one_command(recording) == 2
    assert asked == []
    assert "Sam:** Hi. Hello." in (folder / "transcript.md").read_text()


def test_guesses_are_listed_when_nobody_can_answer(one_command, tmp_path, capsys):
    (tmp_path / "call.m4a").touch()
    one_command.speakers["answer"] = """{"people": [{"name": null, "voices": [1]}],
        "count": {"1": 2}}"""
    assert one_command(tmp_path / "call.m4a") == 1
    out = capsys.readouterr().out
    assert "how many people talk in call.m4a (used 1)" in out
    assert "--ask" in out
    with pytest.raises(SystemExit, match="needs a terminal"):
        one_command(tmp_path / "call.m4a", "--ask")


def test_call_yaml_goes_before_the_answers(tmp_path):
    make_call(tmp_path, "language: de\n"
              "tracks: [{file: a.wav, diarize: true, speakers: 3}]", "a.wav")
    track = callnotes.load_call(tmp_path)["tracks"][0]
    callnotes.save_answer(tmp_path, "speakers", 2, track)
    callnotes.save_answer(tmp_path, "language", "es", track)
    track = callnotes.load_call(tmp_path)["tracks"][0]
    assert (track["speakers"], track["languages"]) == (3, ["de"])
    assert {"speakers", "language"} <= track["fixed"]


def test_files_that_started_earlier_move_the_others(answers, monkeypatch, tmp_path):
    left, _, options = answers
    left[:] = ["-4,5"]
    monkeypatch.setattr(callnotes, "sound", lambda track: np.zeros(track["seconds"] * 16000))
    tracks = [{"file": name, "path": tmp_path / name, "seconds": n, "fixed": set(), "key": name}
              for name, n in (("a.ogg", 60), ("b.ogg", 70))]
    callnotes.ask_start(tmp_path, tracks, [])
    assert [track["offset"] for track in tracks] == [4.5, 0]
    assert list(options[0]) == [0, -10]


def test_a_clear_start_is_not_asked_about(answers, monkeypatch, tmp_path, capsys):
    left, asked, _ = answers
    talk = {"a.ogg": [1, 1, 1, 1, 0, 0, 1, 1], "b.ogg": [1, 1, 0, 0]}  # b fits only at the end
    monkeypatch.setattr(callnotes, "sound",
                        lambda track: np.repeat(np.array(talk[track["file"]]), 16000))
    tracks = [{"file": name, "path": tmp_path / name, "fixed": set(), "key": name} for name in talk]
    callnotes.ask_start(tmp_path, tracks, [])
    assert asked == [] and [track["offset"] for track in tracks] == [0, 4]
    assert "b.ogg starts 4.0 s after a.ogg, so that both end together" in capsys.readouterr().out


def test_only_times_in_brackets_look_like_invented_timecodes(one_command, tmp_path, capsys):
    (tmp_path / "call.m4a").touch()
    one_command.summary = "Task: status\nWe meet at 9:00 [#1]. See also [00:45]."
    one_command(tmp_path / "call.m4a")
    assert "wrote these times itself: ['00:45']" in capsys.readouterr().err


def test_the_start_where_people_do_not_talk_at_once_goes_first(monkeypatch):
    talk = {"a": [1, 1, 0, 0, 1, 1, 0, 0], "b": [0, 1, 1, 0, 0]}  # b fits 1 s later, not 3
    monkeypatch.setattr(callnotes, "sound", lambda name: np.repeat(np.array(talk[name]), 16000))
    assert [callnotes.talk_at_once("a", "b", start) for start in (0, 1, 3)] == [0.5, 0, 1]


def test_no_questions_when_the_talk_makes_similar_voices_clear(heard, monkeypatch):
    def doubts(answer, doubt=(True, 0)):
        heard([0, 1], answer)
        monkeypatch.setattr(callnotes, "find_voices", lambda *args: ([0, 1], doubt))
        words = [Word(0, 2, " Hi, Jo.", None), Word(3, 5, " Hi, Kim.", None)]
        return callnotes.tell_speakers([MIXED], [words], "m")[1]["count"][0]

    both = """{"people": [{"name": "Kim", "voices": [1]}, {"name": "Jo", "voices": [2]}]}"""
    assert doubts(both)[1]
    assert doubts(both.replace('"Jo"', "null")) == (
        2, False, {2: "by voice: Kim, Speaker 1", 1: "if two of the voices are one person"})
    assert doubts(both, (True, 4)) == (
        2, False, {2: "by voice: Kim, Jo", 4: "if some of the voices only sound alike"})


@pytest.fixture
def video(one_command, monkeypatch, tmp_path):
    """callnotes with a video where reply 1 points at the screen. Returns what Claude was sent."""
    sent = []

    def claude(system, message, model, pictures=()):
        if system == callnotes.LOOK:
            return '{"look": [{"reply": 1, "what": "the price"}]}'
        if system == callnotes.SPEAKERS:
            return one_command.speakers["answer"]
        sent.append([(caption, path.read_bytes()[:2]) for caption, path in pictures])
        return "Task: status\nHi [#1]"

    monkeypatch.setattr(callnotes, "ask_claude", claude)
    monkeypatch.setattr(callnotes, "streams", lambda path, kind: ["one"])
    path = tmp_path / "call.mp4"
    subprocess.run([callnotes.find_ffmpeg(), "-v", "error", "-f", "lavfi", "-i",
                    "color=c=white:s=64x48:d=3:r=5", str(path)], check=True)
    return lambda *args: (one_command(path, *args), sent[-1])[1]


def test_claude_sees_the_screen_where_words_are_not_enough(video, tmp_path, capsys):
    folder = tmp_path / "call-notes"
    assert video("--no-frames") == []
    assert not (folder / "frames").exists()

    assert video() == [("The screen at #1:", b"\xff\xd8")]
    assert "![the price](frames/0-00-00.jpg)" in (folder / "transcript.md").read_text()
    assert "Claude gets 1 pictures" in capsys.readouterr().out

    assert video("--lang", "en") == [("The screen at #1:", b"\xff\xd8")]
    assert "Looking for places" not in capsys.readouterr().out  # the same pictures again
    assert video("--no-frames") == []


def test_the_video_may_be_deleted_before_the_summary(video, tmp_path):
    video("--no-frames")
    (tmp_path / "call.mp4").unlink()
    callnotes.summarize(tmp_path / "call-notes", "status", "en")


def test_pictures_go_to_claude_without_tools(fake_claude, tmp_path):
    (tmp_path / "a.jpg").write_bytes(b"jpg")
    callnotes.ask_claude("system", "message", "sonnet", [("The screen at #1:", tmp_path / "a.jpg")])
    args, kwargs = fake_claude["calls"][-1]
    assert args[args.index("--tools") + 1] == ""
    content = json.loads(kwargs["input"])["message"]["content"]
    assert [part["type"] for part in content] == ["text", "text", "image"]


def test_the_same_name_with_another_ending_is_another_call(one_command, tmp_path):
    for name in ("call.m4a", "call.mp4"):
        (tmp_path / name).write_bytes(name.encode())
        one_command(tmp_path / name)
    assert one_command(tmp_path / "call.m4a") == 2
    assert {p.name for p in tmp_path.glob("*-notes")} == {"call-notes", "call.mp4-notes"}


def test_wrong_paths_are_explained(one_command, tmp_path):
    with pytest.raises(SystemExit, match="file not found"):
        one_command(tmp_path / "missing.m4a")
    with pytest.raises(SystemExit, match="Name the recording itself"):
        one_command(tmp_path)
