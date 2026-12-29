"""Sanity checks from an audio file to a summary, with nothing replaced by a stand-in.

    pytest -m e2e       audio -> transcript with the default Whisper model (downloads 1.6 GB once)
    pytest -m claude    audio -> transcript -> summary, uses your Claude subscription

The recordings are invented scenes with synthetic voices, see make_audio.py.
"""
import json
import re
import shutil
from difflib import SequenceMatcher
from pathlib import Path

import pytest

import callnotes

HERE = Path(__file__).resolve().parent
LANGUAGES = {"picnic": ["en", "es"], "book-club": ["en", "de"]}


@pytest.fixture(scope="session")
def transcribed(tmp_path_factory):
    """Transcribes a copy of a scene, once per session."""
    done = {}

    def get(scene):
        if scene not in done:
            folder = tmp_path_factory.mktemp("calls") / scene
            shutil.copytree(HERE / scene, folder)
            callnotes.transcribe(folder)
            done[scene] = folder
        return done[scene]
    return get


@pytest.fixture
def warnings(monkeypatch):
    """Only our own warnings: libraries print theirs to the same place."""
    seen = []
    monkeypatch.setattr(callnotes, "warn", seen.append)
    return seen


def words(text):
    return re.findall(r"\w+", text.lower())


def heard_during(line, replies):
    return [r for r in replies if r["start"] < line["end"] and r["end"] > line["start"]]


def labels_of(script, replies):
    """{real person: label in the transcript}. Fails if two people got mixed up."""
    labels = {}
    for line in script:
        middle = {**line, "start": line["start"] + 0.5, "end": line["end"] - 0.5}
        labels.setdefault(line["speaker"], set()).update(
            r["speaker"] for r in heard_during(middle, replies))
    found = [label for person in labels.values() for label in person]
    assert len(found) == len(set(found)) == len(labels), f"mixed up: {labels}"
    return {person: label for person, (label,) in labels.items()}


@pytest.fixture
def one_command(tmp_path, monkeypatch):
    """Runs `callnotes <file>` on a copy, with no call.yaml, and returns the new folder."""
    def go(scene, file, *options):
        shutil.copy(HERE / scene / file, tmp_path)
        monkeypatch.setattr("sys.argv", ["callnotes", str(tmp_path / file), *options])
        callnotes.main()
        folder = tmp_path / f"{Path(file).stem}-notes"
        replies = json.loads((folder / "transcript.json").read_text(encoding="utf-8"))["replies"]
        script = json.loads((HERE / scene / "script.json").read_text(encoding="utf-8"))
        return folder, replies, script
    return go


@pytest.mark.e2e
@pytest.mark.parametrize("scene", LANGUAGES)
def test_audio_becomes_the_right_transcript(transcribed, scene, warnings):
    folder = transcribed(scene)
    assert warnings == []
    result = json.loads((folder / "transcript.json").read_text(encoding="utf-8"))
    script = json.loads((folder / "script.json").read_text(encoding="utf-8"))
    replies = result["replies"]
    assert result["languages"] == LANGUAGES[scene]
    assert [r["id"] for r in replies] == list(range(1, len(replies) + 1))

    for line in script:
        # every line is found at its own time, said by its own speaker
        heard = [r for r in heard_during(line, replies) if r["speaker"] == line["speaker"]]
        assert heard, f"lost: {line}"
        assert abs(heard[0]["start"] - line["start"]) < 1.5, line
        said, got = words(line["text"]), words(" ".join(r["text"] for r in heard))
        assert SequenceMatcher(None, said, got).ratio() > 0.7, (line["text"], got)


@pytest.mark.e2e
def test_voices_are_told_apart_without_claude(tmp_path, monkeypatch, warnings):
    shutil.copy(HERE / "garden/recording.ogg", tmp_path)
    (tmp_path / "call.yaml").write_text(
        "language: en\ntracks: [{file: recording.ogg, diarize: true}]", encoding="utf-8")
    monkeypatch.setattr(callnotes, "check_claude", lambda: None)
    monkeypatch.setattr(callnotes, "ask_claude", lambda *args: callnotes.die("not in this test"))
    callnotes.transcribe(tmp_path)
    replies = json.loads((tmp_path / "transcript.json").read_text(encoding="utf-8"))["replies"]
    script = json.loads((HERE / "garden/script.json").read_text(encoding="utf-8"))
    assert sorted(labels_of(script, replies).values()) == ["Speaker 1", "Speaker 2"]
    assert len(warnings) == 1 and "told apart by voice only" in warnings[0]


@pytest.mark.e2e
@pytest.mark.parametrize("scene, file", [("garden", "recording.ogg"), ("memo", "recording.ogg"),
                                         ("places", "screen.mp4")])
def test_clear_speech_has_no_guessed_speakers(one_command, monkeypatch, scene, file):
    monkeypatch.setattr(callnotes, "check_claude", lambda: None)
    monkeypatch.setattr(callnotes, "ask_claude", lambda *args: callnotes.die("not in this test"))
    monkeypatch.setattr(callnotes, "summarize", lambda *args: None)
    _, replies, _ = one_command(scene, file)
    assert not [r for r in replies if r.get("unsure")]


@pytest.mark.e2e
def test_an_answer_of_one_word_gets_the_voice_that_says_it(tmp_path, monkeypatch, warnings):
    shutil.copy(HERE / "board/recording.ogg", tmp_path)
    (tmp_path / "call.yaml").write_text(
        "language: en\ntracks: [{file: recording.ogg, diarize: true}]", encoding="utf-8")
    monkeypatch.setattr(callnotes, "check_claude", lambda: None)
    monkeypatch.setattr(callnotes, "ask_claude", lambda *args: callnotes.die("not in this test"))
    callnotes.transcribe(tmp_path)
    replies = json.loads((tmp_path / "transcript.json").read_text(encoding="utf-8"))["replies"]
    script = json.loads((HERE / "board/script.json").read_text(encoding="utf-8"))
    long, short = ([line for line in script if (line["end"] - line["start"] > 3) == is_long]
                   for is_long in (True, False))
    labels = labels_of(long, replies)
    assert len(labels) == 3
    # "So moved", "Second", "Yes": said between two turns of the chair, by somebody else
    heard = [(line, r) for line in short if line["speaker"] != "Kim"
             for r in heard_during(line, replies) if words(r["text"]) == words(line["text"])]
    assert len(heard) >= 5, [r["text"] for _, r in heard]
    for line, r in heard:
        assert r["speaker"] == labels[line["speaker"]], (line, r)


@pytest.mark.claude
@pytest.mark.parametrize("scene, prompt, language, facts", [
    ("picnic", "status", "en", ["Saturday", "Thursday", "music", "Sam", "Alex"]),
    ("picnic", "sales", "en", ["Saturday", "Thursday"]),  # its topic headings carry a time range
    ("book-club", "status", "es", ["viernes", "Robin", "Kim"]),
])
def test_audio_becomes_a_summary(transcribed, warnings, scene, prompt, language, facts):
    folder = transcribed(scene)
    callnotes.summarize(folder, prompt, language)
    assert warnings == []  # no unknown replies, no invented times
    summary = (folder / f"summary-{prompt}-{language}.md").read_text(encoding="utf-8")
    assert [f for f in facts if f.lower() not in summary.lower()] == []
    assert re.search(r"\[\d\d:\d\d", summary)
    if language != "en":  # the bundled prompts are in English, the headings must not be
        assert not re.search(r"\| *Who *\||Decisions|Open questions", summary)
    assert "#" not in re.sub(r"(?m)^#+ ", "", summary), "a reply number was left in the text"


@pytest.mark.claude
@pytest.mark.parametrize("scene, file", [
    ("garden", "recording.ogg"),  # two people on one track
    ("picnic", "call.mkv"),       # two tracks, two languages
])
def test_one_command_finds_out_who_is_talking(one_command, warnings, scene, file):
    folder, replies, script = one_command(scene, file)
    assert warnings == []
    # Claude may leave a name out when it is not sure, but it must not give a wrong one
    labels = labels_of(script, replies)
    assert all(label == person or label.startswith("Speaker ")
               for person, label in labels.items()), labels
    assert len(list(folder.glob("summary-*-en.md"))) == 1
    assert chosen_with_the_speakers(folder) is None  # no included prompt has settings


def chosen_with_the_speakers(folder):
    return json.loads((folder / "transcript.json").read_text(encoding="utf-8"))["prompt"]


@pytest.mark.claude
def test_a_list_of_the_people_gives_the_spelling(one_command, warnings, tmp_path_factory):
    people = tmp_path_factory.mktemp("papers") / "people.txt"
    people.write_text("Library board\nKim Arden, chair\nRobyn Vale, member\n"
                      "Aleks Moreau, member\n", encoding="utf-8")
    folder, replies, script = one_command("board", "recording.ogg", str(people))
    assert warnings == []
    labels = labels_of([line for line in script if line["end"] - line["start"] > 3], replies)
    # the names as the paper spells them, not as they sound
    assert "Robyn" in labels["Robin"] and "Aleks" in labels["Alex"], labels


@pytest.mark.claude
def test_what_is_only_on_the_screen_gets_into_the_summary(one_command, warnings):
    def summary(*options):
        folder, _, _ = one_command("places", "screen.mp4", "--prompt", "status", *options)
        return (folder / "summary-status-en.md").read_text(encoding="utf-8").lower()

    # nobody says "mill" or a number of bottles: "the last one", "half of it"
    assert "mill" not in summary("--no-frames")
    text = summary()
    assert "mill" in text and "12" in text
    assert warnings == []


@pytest.mark.claude
def test_one_command_does_not_split_one_person(one_command, warnings):
    folder, replies, _ = one_command("memo", "recording.ogg", "--lang", "es")
    assert warnings == []
    assert {r["speaker"] for r in replies} == {"Speaker 1"}
    assert chosen_with_the_speakers(folder) is None
    assert "lunes" in (folder / "summary-general-es.md").read_text(encoding="utf-8").lower()
