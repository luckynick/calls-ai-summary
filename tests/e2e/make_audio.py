#!/usr/bin/env python3
"""Builds the test recordings from the invented scenes below, with synthetic voices.

    pip install espeakng-loader
    python tests/e2e/make_audio.py

Never add real voices, names or conversations here.
"""
import ctypes
import json
import subprocess
import wave
from pathlib import Path

import espeakng_loader

HERE = Path(__file__).resolve().parent
PAUSE = 0.8  # seconds between lines
SPEED = 140  # words per minute

# folder -> (speaker, voice, text) in the order they talk
SCENES = {
    "picnic": [
        ("Alex", "en-us+m3", "Hello Sam. Let us plan the picnic in the park."),
        ("Sam", "es+f2", "Hola Alex. Propongo el sábado por la mañana."),
        ("Alex", "en-us+m3", "Saturday morning is fine. How many people are coming?"),
        ("Sam", "es+f2", "Vienen veinte personas. Yo llevo las mesas y las sillas."),
        ("Alex", "en-us+m3", "Great. I will bring the sandwiches and the lemonade."),
        ("Sam", "es+f2", "Falta la música. Lo decidimos el jueves."),
        ("Alex", "en-us+m3", "Agreed. We will decide about the music on Thursday."),
    ],
    "book-club": [
        ("Kim", "en-us+f3", "Welcome to the book club. Which book do we read next?"),
        ("Robin", "de+m2", "Ich möchte ein Buch über Musik lesen."),
        ("Kim", "en-us+f3", "A book about music sounds good. We meet again on Friday."),
        ("Robin", "de+m2", "Am Freitag bringe ich Kuchen und Tee mit."),
    ],
    "garden": [
        ("Kim", "en-us+f3", "Good morning Robin. Did the tomatoes arrive?"),
        ("Robin", "en-us+m3", "Yes, Kim. Ten tomato plants arrived yesterday."),
        ("Kim", "en-us+f3", "Wonderful. Where should we plant them?"),
        ("Robin", "en-us+m3", "Next to the fence, because it is sunny there."),
        ("Kim", "en-us+f3", "Good idea. Can you water them this week?"),
        ("Robin", "en-us+m3", "Yes, I will water them every evening."),
        ("Kim", "en-us+f3", "Thank you. Then I will buy the soil on Friday."),
        ("Robin", "en-us+m3", "Perfect. See you on Friday."),
    ],
    "memo": [
        ("Alex", "en-us+m3", "This is a note for myself. The bicycle needs a new tire."),
        ("Alex", "en-us+m3", "I will go to the shop on Monday."),
        ("Alex", "en-us+m3", "I also want to buy a small bell. The old one is too quiet."),
    ],
}


ONE_FILE = ("garden", "memo")  # everybody on one track, as a phone records it


class Voice:
    """The few calls of the espeak-ng library that we need."""

    def __init__(self):
        self.lib = ctypes.CDLL(espeakng_loader.get_library_path())
        self.rate = self.lib.espeak_Initialize(1, 0, espeakng_loader.get_data_path().encode(), 0)
        kind = ctypes.CFUNCTYPE(ctypes.c_int, ctypes.POINTER(ctypes.c_short), ctypes.c_int,
                                ctypes.c_void_p)
        self.callback = kind(self.collect)  # keep a reference, or it is garbage collected
        self.lib.espeak_SetSynthCallback(self.callback)
        self.sound = b""

    def collect(self, samples, count, _events):
        if samples and count:
            self.sound += ctypes.string_at(samples, count * 2)
        return 0

    def say(self, voice, text):
        self.sound = b""
        if self.lib.espeak_SetVoiceByName(voice.encode()):
            raise SystemExit(f"no voice {voice}")
        self.lib.espeak_SetParameter(1, SPEED, 0)
        data = text.encode()
        self.lib.espeak_Synth(data, ctypes.c_size_t(len(data) + 1), 0, 1, 0, 1, None, None)
        self.lib.espeak_Synchronize()
        return self.sound


def build(voice, name, lines):
    folder, now, script, tracks = HERE / name, 0.5, [], {}
    folder.mkdir(exist_ok=True)
    for speaker, how, text in lines:
        sound = voice.say(how, text)
        length = len(sound) / 2 / voice.rate
        script.append({"speaker": speaker, "start": round(now, 2), "end": round(now + length, 2),
                       "text": text})
        owner = "recording" if name in ONE_FILE else speaker
        tracks.setdefault(owner, []).append((now, sound))
        now += length + PAUSE

    files = []
    for speaker, parts in tracks.items():
        # book-club: each file starts when its owner first talks, like a late joiner
        zero = parts[0][0] - 0.5 if name == "book-club" else 0
        track = bytearray(int((now - zero) * voice.rate) * 2)
        for start, sound in parts:
            at = int((start - zero) * voice.rate) * 2
            track[at:at + len(sound)] = sound
        path = folder / f"{speaker.lower()}.wav"
        with wave.open(str(path), "wb") as out:
            out.setparams((1, 2, voice.rate, 0, "NONE", ""))
            out.writeframes(track)
        files.append(path)
        print(f"{name}/{speaker}: starts at {zero:.2f} s")

    quiet = ["ffmpeg", "-v", "error", "-y", "-bitexact"]
    opus = ["-c:a", "libopus", "-b:a", "24k", "-map_metadata", "-1", "-fflags", "+bitexact",
            "-flags:a", "+bitexact"]
    if name == "picnic":  # one video container with two audio tracks, as OBS writes it
        inputs = [x for f in files for x in ("-i", str(f))]
        maps = [x for i in range(len(files)) for x in ("-map", str(i))]
        subprocess.run([*quiet, *inputs, *maps, *opus, str(folder / "call.mkv")], check=True)
    else:
        for f in files:
            subprocess.run([*quiet, "-i", str(f), *opus, str(f.with_suffix(".ogg"))], check=True)
    for f in files:
        f.unlink()
    (folder / "script.json").write_text(
        json.dumps(script, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    speech = Voice()
    for scene, scene_lines in SCENES.items():
        build(speech, scene, scene_lines)
