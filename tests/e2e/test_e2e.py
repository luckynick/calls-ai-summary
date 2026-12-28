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
        heard = [r for r in replies if r["speaker"] == line["speaker"]
                 and r["start"] < line["end"] and r["end"] > line["start"]]
        assert heard, f"lost: {line}"
        assert abs(heard[0]["start"] - line["start"]) < 1.5, line
        said, got = words(line["text"]), words(" ".join(r["text"] for r in heard))
        assert SequenceMatcher(None, said, got).ratio() > 0.7, (line["text"], got)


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
