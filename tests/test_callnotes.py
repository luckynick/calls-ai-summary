"""Fast tests: no Whisper model, no network, no Claude account."""
import json
import subprocess
from pathlib import Path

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

    monkeypatch.setattr(callnotes, "ffmpeg", lambda *args: b"")
    track = {"file": "a.wav", "languages": languages}
    assert callnotes.asr_local(track, "fake", cache={"fake": Model()}) == ([], expected)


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
              "  - {file: b.wav, speaker: Alex, offset: 5}\n", "a.wav", "b.wav")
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
    assert callnotes.count_streams(ROOT / "tests/e2e/picnic/call.mkv") == 2
    assert callnotes.count_streams(ROOT / "README.md") == 0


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


def test_speakers_come_from_the_answer(monkeypatch):
    answer = """```json
        {"speakers": {"A": "Kim", "B": null}, "turns": [[1, "A"], [2, "B"], [4, "A"]]}```"""
    monkeypatch.setattr(callnotes, "ask_claude", lambda *args: answer)
    track = {"file": "a.wav", "diarize": True}
    words = callnotes.tell_speakers([track], [said("Hi.", "Hello.", "How are you?", "Fine.")], "m")
    assert [w.who for w in words[0]] == ["Kim", "Speaker 1", "Speaker 1", "Kim"]


def test_known_speakers_are_left_alone(monkeypatch):
    sent = []

    def answer(system, message, model):
        sent.append(message)
        return '{"speakers": {"A": null, "B": null}, "turns": [[1, "A"], [2, "B"]]}'

    monkeypatch.setattr(callnotes, "ask_claude", answer)
    tracks = [{"file": "a.wav", "speaker": "Me"},
              {"file": "b.wav", "speaker": "Client", "diarize": True, "offset": 0.5}]
    words = callnotes.tell_speakers(tracks, [said("Hi."), said("Hello.")], "m")
    assert [w.who for w in words[0] + words[1]] == [None, "Client 1"]
    assert "track 1: a.wav, only Me talks here" in sent[0]
    assert "#2 (track 2) Hello." in sent[0]


@pytest.mark.parametrize("hertz", [90, 120, 210, 300])
def test_pitch_is_measured(hertz):
    np = pytest.importorskip("numpy")
    time = np.arange(16000) / 16000
    voice = sum(np.sin(2 * np.pi * hertz * n * time) / n for n in range(1, 6)).astype(np.float32)
    assert callnotes.pitch(voice, 0, 1) == pytest.approx(hertz, rel=0.03)
    assert callnotes.pitch(voice, 0, 0.1) is None  # too short to tell
    noise = np.random.default_rng(0).normal(size=16000).astype(np.float32)
    assert callnotes.pitch(noise, 0, 1) is None


@pytest.mark.parametrize("answer", ["no idea", "{}", '{"speakers": {}, "turns": []}', None])
def test_transcript_survives_a_bad_answer(monkeypatch, capsys, answer):
    def ask(*args):
        return answer or callnotes.die("limit reached")

    monkeypatch.setattr(callnotes, "ask_claude", ask)
    track = {"file": "a.wav", "diarize": True}
    words = callnotes.tell_speakers([track], [said("Hi.", "Yes.")], "m")
    assert [w.who for w in words[0]] == ["Speaker 1", "Speaker 1"]
    assert "could not tell the speakers apart" in capsys.readouterr().err


# ---------- everything at once ----------

@pytest.fixture
def one_command(monkeypatch, tmp_path):
    """callnotes <arguments> with no Whisper and no Claude. Counts the transcriptions."""
    done = []

    def asr(track, model):
        done.append(track["file"])
        return said("Hi.", "Hello."), "es"

    monkeypatch.setitem(callnotes.ASR, "local", asr)
    monkeypatch.setattr(callnotes, "check_claude", lambda: None)
    monkeypatch.setattr(callnotes, "count_streams", lambda path: 1)
    monkeypatch.setattr(callnotes, "ask_claude", lambda system, *args: (
        '{"speakers": {"A": null}, "turns": [[1, "A"]]}' if system == callnotes.SPEAKERS
        else "Task: status\nHi [#1]"))

    def go(*args):
        monkeypatch.setattr("sys.argv", ["callnotes", *map(str, args)])
        callnotes.main()
        return len(done)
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
        (tmp_path / name).touch()
    assert one_command(tmp_path / "a.m4a", tmp_path / "b.m4a") == 2


def test_wrong_paths_are_explained(one_command, tmp_path):
    with pytest.raises(SystemExit, match="file not found"):
        one_command(tmp_path / "missing.m4a")
    with pytest.raises(SystemExit, match="Name the recording itself"):
        one_command(tmp_path)
