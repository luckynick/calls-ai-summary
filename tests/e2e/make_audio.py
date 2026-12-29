#!/usr/bin/env python3
"""Builds the test recordings from the invented scenes below, with synthetic voices.

    pip install espeakng-loader pillow
    python tests/e2e/make_audio.py            all of them
    python tests/e2e/make_audio.py garden     only this one

Never add real voices, names or conversations here.
"""
import ctypes
import json
import subprocess
import sys
import wave
from pathlib import Path

import espeakng_loader
from PIL import Image, ImageDraw, ImageFont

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
    "places": [
        ("Kim", "en-us+f3", "Robin, here are the places for our trip. I like the second one."),
        ("Robin", "en-us+m3", "Kim, that one is too far for the kids. Let us take the last one."),
        ("Kim", "en-us+f3", "All right, the last one then. We go there on Sunday."),
        ("Robin", "en-us+m3", "And this is the shopping list. Is this number of bottles right?"),
        ("Kim", "en-us+f3", "No, that is too many. Half of it is enough."),
        ("Robin", "en-us+m3", "Good. Then I will order it on Tuesday."),
    ],
    # a formal meeting: answers of one or two words between the turns of the chair.
    # Three voices that are easy to tell apart, so that the scene is about short answers and
    # not about voices that sound alike
    "board": [
        ("Kim", "en-us+f1", "Good evening. This is the meeting of the library board. "
                            "I will call the roll. Robin?"),
        ("Robin", "en-us+m7", "Here."),
        ("Kim", "en-us+f1", "Alex?"),
        ("Alex", "en-us+klatt", "Present."),
        ("Kim", "en-us+f1", "Thank you. The first item is the reading room. "
                            "Robin, what did the painter say?"),
        ("Robin", "en-us+m7", "The painter can paint the reading room in March. "
                              "The price is nine hundred dollars."),
        ("Alex", "en-us+klatt", "That is less than we planned. We have twelve hundred dollars "
                                "for the reading room."),
        ("Robin", "en-us+m7", "Then three hundred dollars are left. We could buy new lamps "
                              "for the corner of the children."),
        ("Alex", "en-us+klatt", "I would wait until the summer, because the reading room is busy "
                                "in March."),
        ("Robin", "en-us+m7", "In the summer the painter costs more, and the school groups "
                              "come in June."),
        ("Alex", "en-us+klatt", "I still think that March is too early. The reading room is full "
                                "every afternoon."),
        ("Kim", "en-us+f1", "Is there a motion to paint the reading room in March "
                            "for nine hundred dollars?"),
        ("Robin", "en-us+m7", "So moved."),
        ("Kim", "en-us+f1", "Is there a second?"),
        ("Alex", "en-us+klatt", "Second."),
        ("Kim", "en-us+f1", "We vote by roll call. Robin?"),
        ("Robin", "en-us+m7", "Yes."),
        ("Kim", "en-us+f1", "Alex?"),
        ("Alex", "en-us+klatt", "I vote no."),
        ("Kim", "en-us+f1", "The chair votes yes. The motion carries, two to one. "
                            "Is there a motion to adjourn?"),
        ("Alex", "en-us+klatt", "So moved."),
        ("Robin", "en-us+m7", "Second."),
        ("Kim", "en-us+f1", "All in favor say aye. Thank you. The meeting is adjourned."),
    ],
}


ONE_FILE = ("garden", "memo", "places", "board")  # everybody on one track, as a phone records it
# what the shared screen shows: from which line on, and the text. The talk only points at it
SCREENS = {"places": [
    (0, ["Where to go", "", "1. Lakeside park, 4 km", "2. Hilltop meadow, 19 km",
         "3. Old water mill, 6 km"]),
    (3, ["Shopping list", "", "Bread           5", "Lemonade    24 bottles", "Apples         30"]),
]}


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


def add_screen(sound, screens, starts, end):
    """A video of the shared screen with this sound."""
    pictures, args = [], []
    for i, (line, text) in enumerate(screens):
        picture = Image.new("RGB", (1280, 720), "white")
        for row, words in enumerate(text):
            ImageDraw.Draw(picture).text((120, 90 + row * 80), words, "black",
                                         ImageFont.load_default(48))
        path = sound.with_name(f"screen{i}.png")
        picture.save(path)
        pictures.append(path)
        until = starts[screens[i + 1][0]] - 0.3 if i + 1 < len(screens) else end
        args += ["-loop", "1", "-t", f"{until - (starts[line] - 0.3 if i else 0):.2f}",
                 "-i", str(path)]
    n = len(pictures)
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-bitexact", *args, "-i", str(sound),
                    "-filter_complex", f"concat=n={n}:v=1:a=0,fps=5,format=yuv420p[v]",
                    "-map", "[v]", "-map", f"{n}:a", "-c:v", "libx264", "-crf", "35",
                    "-c:a", "aac", "-b:a", "48k", "-map_metadata", "-1",
                    str(sound.with_name("screen.mp4"))], check=True)
    for path in pictures:
        path.unlink()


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
    if name in SCREENS:
        add_screen(files[0], SCREENS[name], [line["start"] for line in script], now)
    elif name == "picnic":  # one video container with two audio tracks, as OBS writes it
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
    for scene in sys.argv[1:] or SCENES:
        build(speech, scene, SCENES[scene])
