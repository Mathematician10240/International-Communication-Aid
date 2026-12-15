#!/usr/bin/env python3
"""Speech -> text -> translated text -> (optional) spoken aloud, using the DeepL FREE plan.

Whisper runs locally and transcribes the speech; DeepL then translates the transcript.
Input is an audio file or a live microphone. Output is printed text, and optionally
the translation is read aloud with Piper or espeak-ng.

Setup (inside your virtual environment):
    pip install faster-whisper deepl
    pip install sounddevice numpy          # only for --mic (also: sudo apt install libportaudio2)
    pip install piper-tts                  # only for --speak piper
    sudo apt install espeak-ng alsa-utils  # espeak-ng for --speak espeak (and as Piper fallback); aplay plays audio
    export DEEPL_API_KEY=your-key          # a Free key (ends in :fx) is fine

Piper voices (download once per language, into ~/piper-voices):
    mkdir -p ~/piper-voices && cd ~/piper-voices
    python3 -m piper.download_voices es_ES-davefx-medium

Run:
    python translate_text.py clip.wav --target-lang ES
    python translate_text.py clip1.mp3 clip2.m4a --target-lang DE --source-lang fr
    python translate_text.py --mic --target-lang FR --input-device 1     # Ctrl+C to stop
    python translate_text.py --mic --target-lang ES --speak piper        # read translations aloud
    python translate_text.py --list-devices

Add --no-translate to only transcribe (no DeepL key needed).
"""
import argparse
import collections
import os
import queue
import requests
import shutil
import subprocess
import sys
import tempfile
import time
import wave

RATE = 16000                     # what Whisper expects
CHUNK = 512                      # mic frame size: 32 ms
PREROLL_FRAMES = 10              # audio kept from just before speech starts (~0.3 s)
HANGOVER_FRAMES = 25             # silence that ends a phrase (~0.8 s)
MIN_SPEECH_FRAMES = 10           # ignore blips shorter than ~0.3 s
MAX_UTTERANCE_FRAMES = 470       # hard cap (~15 s)

os.environ["TRANSLATION_TOKEN"] = "translate_the_token"

# DeepL wants a regional variant for these targets.
TARGET_FIXES = {"EN": "EN-US", "PT": "PT-BR"}

# Text-to-speech: folder holding downloaded Piper voices (.onnx + .onnx.json)
VOICE_DIR = os.path.expanduser("~/piper-voices")

# DeepL target code -> Piper voice name (check names against the Piper voice list)
PIPER_VOICES = {
    "EN-US": "en_US-lessac-medium",
    "EN-GB": "en_GB-alba-medium",
    "ES": "es_ES-davefx-medium",
    "DE": "de_DE-thorsten-medium",
    "FR": "fr_FR-siwis-medium",
    "IT": "it_IT-paola-medium",
    "PT-BR": "pt_BR-faber-medium",
}

# API keys are read from the environment (DEEPL_API_KEY). Never hardcode them in this file.


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("audio", nargs="*", help="audio files to translate (omit when using --mic)")
    p.add_argument("--mic", action="store_true", help="listen to the microphone instead of files")
    p.add_argument("--list-devices", action="store_true", help="print audio devices and exit")
    p.add_argument("--input-device", default=None, help="mic device number or name")
    p.add_argument("--gain", type=float, default=1.0, help="mic gain (try 4-10 for a quiet I2S mic)")
    p.add_argument("--threshold", type=float, default=None,
                   help="mic speech RMS threshold; default is calibrated from background noise")
    p.add_argument("--target-lang", default="ES", help="DeepL target language, e.g. ES, DE, FR, JA, EN-US")
    p.add_argument("--source-lang", default=None,
                   help="Whisper language code of the speech (e.g. en, fr, ja); default: auto-detect")
    p.add_argument("--whisper-model", default="small", help="tiny / base / small / medium / large-v3 ...")
    p.add_argument("--no-translate", action="store_true", help="only transcribe, skip DeepL")
    p.add_argument("--speak", choices=["none", "piper", "espeak"], default="none",
                   help="read the translation aloud with this text-to-speech engine")
    p.add_argument("--show-levels", action="store_true",
                   help="mic mode: print the live mic level next to the threshold (for troubleshooting)")
    p.add_argument("--save-clips", metavar="DIR", default=None,
                   help="mic mode: save each phrase sent to Whisper as a 16 kHz WAV in DIR, so you can listen to it")
    args = p.parse_args()
    if not args.list_devices and not args.mic and not args.audio:
        p.error("give one or more audio files, or use --mic")
    if args.speak != "none" and args.no_translate:
        p.error("--speak reads the translation aloud, so it cannot be combined with --no-translate")
    args.target_lang = TARGET_FIXES.get(args.target_lang.upper(), args.target_lang.upper())
    return args


def make_translator(args):
    if args.no_translate:
        return None
    key = os.environ.get("DEEPL_API_KEY")
    if not key:
        sys.exit("Set the DEEPL_API_KEY environment variable, or pass --no-translate.")
    import deepl
    return deepl.Translator(key)


def translate(translator, texts, target_lang):
    """Translate a list of strings in one request; returns a list of strings."""
    results = translator.translate_text(texts, target_lang=target_lang)
    if not isinstance(results, list):
        results = [results]
    return [r.text for r in results]


def speak(text, target_lang, engine):
    """Read text aloud. engine: 'none', 'piper' or 'espeak'."""
    if engine == "none" or not text:
        return
    try:
        if engine == "piper":
            voice = PIPER_VOICES.get(target_lang)
            model_path = os.path.join(VOICE_DIR, f"{voice}.onnx") if voice else None
            if model_path and os.path.isfile(model_path) and shutil.which("piper"):
                with tempfile.NamedTemporaryFile(suffix=".wav") as f:
                    subprocess.run(["piper", "--model", model_path, "--output_file", f.name],
                                   input=text.encode("utf-8"), check=True,
                                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                    subprocess.run(["aplay", "-q", f.name], check=True)
                return
            print(f"  (no Piper voice for {target_lang}, using espeak-ng)")
        lang = target_lang.split("-")[0].lower()
        subprocess.run(["espeak-ng", "-v", lang, "--", text], check=True)
    except (OSError, subprocess.CalledProcessError) as e:
        print(f"  (speech failed: {e})")


def run_files(args, model, translator):
    for path in args.audio:
        print(f"=== {path}")
        if not os.path.isfile(path):
            print("  file not found, skipping\n")
            continue
        t0 = time.time()
        segments, info = model.transcribe(path, language=args.source_lang, beam_size=1, vad_filter=True)
        print(f"  language: {info.language} ({info.language_probability:.0%}), audio {info.duration:.1f}s")
        segs = [(s.start, s.end, s.text.strip()) for s in segments if s.text.strip()]
        print(f"  transcribed in {time.time() - t0:.1f}s")
        if not segs:
            print("  no speech detected\n")
            continue
        texts = [t for _, _, t in segs]
        translated = translate(translator, texts, args.target_lang) if translator else [None] * len(texts)
        for (start, end, text), out in zip(segs, translated):
            print(f"  [{start:6.1f}s - {end:6.1f}s] {text}")
            if out is not None:
                print(f"{'':20}-> {out}")
                speak(out, args.target_lang, args.speak)
        print()



def run_mic(args):
    import numpy as np
    import sounddevice as sd

    def rms(frame):
        return float(np.sqrt(np.mean(frame.astype(np.float32) ** 2)))

    device = args.input_device
    if device is not None and device.isdigit():
        device = int(device)

    frames = queue.Queue()
    busy = {"on": False}  # ignore mic input while Pi #2 processes a phrase

    cfg = {"rate": RATE}

    def on_audio(indata, _n, _t, _status):
        if busy["on"]:
            return

        if indata.shape[1] > 1:
            chans = indata.astype(np.float32)
            x = chans[:, int(np.argmax(
                np.sqrt((chans ** 2).mean(axis=0))
            ))]
        else:
            x = indata[:, 0].astype(np.float32)

        if cfg["rate"] != RATE:
            k = max(1, int(cfg["rate"] // RATE))
            if k > 1:
                x = np.convolve(
                    x, np.ones(k, dtype=np.float32) / k, mode="same"
                )
            x = np.interp(
                np.linspace(0, len(x) - 1, CHUNK),
                np.arange(len(x)),
                x
            )

        x = x * args.gain
        frames.put(np.clip(x, -32768, 32767).astype(np.int16))

    # Try common microphone sample rates and supported channel counts.
    info = sd.query_devices(device, "input")
    native = int(info["default_samplerate"])
    channel_options = (
        [1, 2] if int(info["max_input_channels"]) >= 2 else [1]
    )

    stream, last_error = None, None

    for rate in dict.fromkeys([RATE, native, 48000, 44100]):
        for channels in channel_options:
            cfg["rate"] = rate
            try:
                stream = sd.InputStream(
                    samplerate=rate,
                    channels=channels,
                    dtype="int16",
                    blocksize=round(CHUNK * rate / RATE),
                    device=device,
                    callback=on_audio
                )
            except sd.PortAudioError as e:
                last_error = e
                continue

            print(
                f"Microphone opened at {rate} Hz, "
                f"{channels} channel(s)"
            )
            break

        if stream is not None:
            break

    if stream is None:
        print(sd.query_devices())
        sys.exit(
            f"Could not open the microphone ({last_error}).\n"
            "Choose an input device using --input-device N."
        )

    with stream:
        print("Calibrating background noise (stay quiet for a second)...")
        noise = float(np.median([rms(frames.get()) for _ in range(32)]))

        threshold = (
            args.threshold
            if args.threshold is not None
            else max(noise * 3.0, 150.0)
        )

        print(f"  noise RMS {noise:.0f}, speech threshold {threshold:.0f}")
        print("Ready. Speak! (Ctrl+C to stop)\n")

        pre = collections.deque(maxlen=PREROLL_FRAMES)
        speech = []
        in_speech = False
        silence = 0
        n_frames = 0
        n_clips = 0

        while True:
            try:
                frame = frames.get(timeout=0.5)
            except queue.Empty:
                continue

            level = rms(frame)
            loud = level > threshold

            if args.show_levels:
                n_frames += 1
                if n_frames % 8 == 0:
                    print(
                        f"\r  mic level {level:6.0f} "
                        f"(speech starts above {threshold:.0f})   ",
                        end="",
                        flush=True
                    )

            if not in_speech:
                pre.append(frame)
                if loud:
                    in_speech = True
                    silence = 0
                    speech = list(pre)
                    print("\n  (speech detected...)")
                continue

            speech.append(frame)
            silence = 0 if loud else silence + 1

            if (
                silence < HANGOVER_FRAMES
                and len(speech) < MAX_UTTERANCE_FRAMES
            ):
                continue

            voiced = len(speech) - silence
            audio = np.concatenate(speech)

            in_speech = False
            speech = []
            pre.clear()

            if voiced < MIN_SPEECH_FRAMES:
                continue

            busy["on"] = True

            try:
                if float(np.mean(np.abs(audio) >= 32760)) > 0.01:
                    print(
                        "  warning: audio is clipping; "
                        "lower --gain."
                    )

                if args.save_clips:
                    os.makedirs(args.save_clips, exist_ok=True)
                    n_clips += 1
                    clip_path = os.path.join(
                        args.save_clips,
                        f"clip_{n_clips:03d}.wav"
                    )

                    with wave.open(clip_path, "wb") as w:
                        w.setnchannels(1)
                        w.setsampwidth(2)
                        w.setframerate(RATE)
                        w.writeframes(audio.tobytes())

                    print(f"  saved {clip_path}")

                # Do not run Whisper or DeepL on Pi #1.
                # Send the captured audio to Pi #2 instead.
                t0 = time.time()
                result = remote_translate(audio, args)

                heard = result.get("text", "").strip()
                translated = result.get("translation", "").strip()
                detected_language = result.get("language")

                if not heard:
                    print("  (no speech recognized by Pi #2)\n")
                    continue

                print(f"heard:      {heard}")

                if detected_language:
                    print(f"language:   {detected_language}")

                if translated:
                    print(f"translated: {translated}")

                print(f"  (Pi #2 response: {time.time() - t0:.1f}s)\n")

                # TTS remains on Pi #1. The microphone stays muted
                # until speech playback has finished.
                if translated:
                    speak(translated, args.target_lang, args.speak)

            except Exception as e:
                print(f"Pi #2 translation error: {e}\n")

            finally:
                while not frames.empty():
                    try:
                        frames.get_nowait()
                    except queue.Empty:
                        break

                busy["on"] = False


TRANSLATION_SERVER = "http://192.168.1.102:8000/translate"

def remote_translate(audio, args):
    """
    Send raw 16 kHz mono int16 audio to Pi #2.
    Pi #2 performs Whisper transcription and DeepL translation.
    """
    import requests

    server_url = os.environ.get(
        "TRANSLATION_SERVER_URL",
        "http://172.20.40.174:8000"
    ).rstrip("/")

    token = os.environ.get("TRANSLATION_TOKEN")
    if not token:
        raise RuntimeError(
            "Set the TRANSLATION_TOKEN environment variable."
        )

    params = {"target_lang": args.target_lang}

    if args.source_lang:
        params["source_lang"] = args.source_lang

    response = requests.post(
        f"{server_url}/translate",
        params=params,
        data=audio.astype("int16", copy=False).tobytes(),
        headers={
            "X-API-Token": token,
            "Content-Type": "application/octet-stream"
        },
        timeout=60
    )

    response.raise_for_status()
    return response.json()



def main():
    args = parse_args()

    if args.list_devices:
        import sounddevice as sd
        print(sd.query_devices())
        return

    if not args.mic:
        sys.exit(
            "Pi #1 is configured as the remote translation client.\n"
            "Start it with --mic. File translation is not handled "
            "by this Pi #1 version."
        )

    if args.no_translate:
        sys.exit(
            "--no-translate is not supported in remote mode. "
            "Pi #2 performs the translation."
        )

    print("Pi #1: microphone and audio capture")
    print("Pi #2: Whisper transcription and DeepL translation")
    print("Starting remote translation client...\n")

    run_mic(args)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nStopped.")

