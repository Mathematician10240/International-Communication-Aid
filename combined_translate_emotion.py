#!/usr/bin/env python3
"""
Live face + speech emotion detection AND remote translation (Pi #2), in one program.

One microphone stream and one phrase detector (from translator_client.py) feed both:
  - local emotion models (SenseVoice, optional emotion2vec)
  - Pi #2 for Whisper + DeepL translation, then optional text-to-speech
Face emotion comes from the camera thread in combined_emotion2.py.

Needs: export TRANSLATION_TOKEN=...   (and optionally TRANSLATION_SERVER_URL=...)
"""
import argparse
import collections
import os
import queue
import sys
import threading
import time
import wave

import numpy as np
from rich.console import Group
from rich.live import Live
from rich.table import Table
from rich.text import Text

# Change these names if your files are called something else
import combined_emotion2 as ce          # SharedState, run_video, render
import emotion_detector_display as el   # SenseVoice / emotion2vec helpers
import translator_client as tc          # remote_translate(), speak(), mic constants


# ---------- Shared state: emotion state + translations ----------
class State(ce.SharedState):
    def __init__(self):
        super().__init__()
        self.translations = collections.deque(maxlen=20)
        self.level = None
        self.notice = None

    def add_translation(self, heard, translated, lang, secs):
        with self.lock:
            self.translations.append(
                {"heard": heard, "translated": translated, "lang": lang, "secs": secs})

    def recent_translations(self, n):
        with self.lock:
            return list(self.translations)[-n:]

    def latest_translation(self):
        with self.lock:
            return self.translations[-1] if self.translations else None

    def clear_error(self, who):
        with self.lock:
            self.errors.pop(who, None)

    def set_level(self, level, threshold):
        with self.lock:
            self.level = (level, threshold)

    def set_notice(self, text):
        with self.lock:
            self.notice = (text, time.time())


def rms(frame):
    return float(np.sqrt(np.mean(frame.astype(np.float32) ** 2)))


def flush(frames):
    while not frames.empty():
        try:
            frames.get_nowait()
        except queue.Empty:
            break


# ---------- Microphone (same logic as translator_client.py) ----------
def open_microphone(args):
    import sounddevice as sd

    device = args.input_device
    if device is not None and device.isdigit():
        device = int(device)

    frames = queue.Queue()
    muted = {"on": False}        # True only while a translation is being spoken aloud
    cfg = {"rate": tc.RATE}

    def on_audio(indata, _n, _t, _status):
        if muted["on"]:
            return
        if indata.shape[1] > 1:
            chans = indata.astype(np.float32)
            x = chans[:, int(np.argmax(np.sqrt((chans ** 2).mean(axis=0))))]
        else:
            x = indata[:, 0].astype(np.float32)
        if cfg["rate"] != tc.RATE:
            k = max(1, int(cfg["rate"] // tc.RATE))
            if k > 1:
                x = np.convolve(x, np.ones(k, dtype=np.float32) / k, mode="same")
            x = np.interp(np.linspace(0, len(x) - 1, tc.CHUNK), np.arange(len(x)), x)
        x = x * args.gain
        frames.put(np.clip(x, -32768, 32767).astype(np.int16))

    info = sd.query_devices(device, "input")
    native = int(info["default_samplerate"])
    channel_options = [1, 2] if int(info["max_input_channels"]) >= 2 else [1]

    stream, last_error = None, None
    for rate in dict.fromkeys([tc.RATE, native, 48000, 44100]):
        for channels in channel_options:
            cfg["rate"] = rate
            try:
                stream = sd.InputStream(
                    samplerate=rate, channels=channels, dtype="int16",
                    blocksize=round(tc.CHUNK * rate / tc.RATE),
                    device=device, callback=on_audio)
            except sd.PortAudioError as e:
                last_error = e
                continue
            print(f"Microphone opened at {rate} Hz, {channels} channel(s)")
            break
        if stream is not None:
            break

    if stream is None:
        print(sd.query_devices())
        sys.exit(f"Could not open the microphone ({last_error}).\n"
                 "Choose an input device using --input-device N.")
    return stream, frames, muted


# ---------- Phrase detection (same thresholds as translator_client.py) ----------
def segment_loop(stop, state, frames, muted, threshold, args, on_utterance):
    pre = collections.deque(maxlen=tc.PREROLL_FRAMES)
    speech, in_speech, silence = [], False, 0
    n_frames = n_clips = 0

    while not stop.is_set():
        if muted["on"]:   # translation is being spoken: drop any half-heard phrase
            pre.clear()
            speech, in_speech, silence = [], False, 0
        try:
            frame = frames.get(timeout=0.5)
        except queue.Empty:
            continue

        level = rms(frame)
        loud = level > threshold
        n_frames += 1
        if n_frames % 8 == 0:
            state.set_level(level, threshold)

        if not in_speech:
            pre.append(frame)
            if loud:
                in_speech, silence = True, 0
                speech = list(pre)
            continue

        speech.append(frame)
        silence = 0 if loud else silence + 1
        if silence < tc.HANGOVER_FRAMES and len(speech) < tc.MAX_UTTERANCE_FRAMES:
            continue

        voiced = len(speech) - silence
        audio = np.concatenate(speech)
        in_speech, speech, silence = False, [], 0
        pre.clear()
        if voiced < tc.MIN_SPEECH_FRAMES:
            continue

        if float(np.mean(np.abs(audio) >= 32760)) > 0.01:
            state.set_notice("audio is clipping; lower --gain")

        if args.save_clips:
            os.makedirs(args.save_clips, exist_ok=True)
            n_clips += 1
            path = os.path.join(args.save_clips, f"clip_{n_clips:03d}.wav")
            with wave.open(path, "wb") as w:
                w.setnchannels(1)
                w.setsampwidth(2)
                w.setframerate(tc.RATE)
                w.writeframes(audio.tobytes())

        on_utterance(audio)


# ---------- Workers ----------
def emotion_worker(stop, state, q, recognizer, e2v):
    while not stop.is_set():
        try:
            audio = q.get(timeout=0.25)
        except queue.Empty:
            continue
        try:
            samples = audio.astype(np.float32) / 32768.0
            if len(samples) < el.MIN_SEGMENT_S * el.SAMPLE_RATE:
                continue
            (lang, emotion, _event, text), _ = el.classify(recognizer, samples)
            state.set_audio("sensevoice", emotion, None, {"lang": lang, "text": text})
            if e2v:
                top = e2v.predict(samples)[0]
                state.set_audio("emotion2vec", top[0], top[1])
            state.clear_error("emotion")
        except Exception as e:
            state.set_error("emotion", e)


def translation_worker(stop, state, q, args, frames, muted):
    while not stop.is_set():
        try:
            audio = q.get(timeout=0.25)
        except queue.Empty:
            continue
        t0 = time.time()
        try:
            result = tc.remote_translate(audio, args)
            heard = result.get("text", "").strip()
            translated = result.get("translation", "").strip()
            state.clear_error("translation")
            if not heard:
                continue
            state.add_translation(heard, translated, result.get("language"), time.time() - t0)
            if translated and args.speak != "none":
                muted["on"] = True
                try:
                    tc.speak(translated, args.target_lang, args.speak)
                finally:
                    flush(frames)
                    muted["on"] = False
        except Exception as e:
            state.set_error("translation", e)


# ---------- Terminal rendering ----------
def render_all(state, args):
    parts = [ce.render(state, args.hold)]
    if not args.no_translation:
        tbl = Table(title="Translation (via Pi #2)")
        for col in ("Lang", "Heard", "Translated", "Server"):
            tbl.add_column(col, overflow="fold")
        rows = state.recent_translations(5)
        for r in rows:
            tbl.add_row(r["lang"] or "?", r["heard"], r["translated"], f"{r['secs']:.1f}s")
        if not rows:
            tbl.add_row("-", "waiting for speech...", "", "")
        parts.append(tbl)

    with state.lock:
        level, notice = state.level, state.notice
    foot = []
    if args.show_levels and level:
        foot.append(f"mic level {level[0]:.0f} (speech starts above {level[1]:.0f})")
    if notice and time.time() - notice[1] < 10:
        foot.append(f"[yellow]{notice[0]}[/yellow]")
    if foot:
        parts.append(Text.from_markup("\n".join(foot)))
    return Group(*parts)


def fresh(audio, model, now, hold):
    v = audio.get(model)
    return (v[0], v[1]) if v and now - v[2] < hold else None


# ---------- Arguments ----------
def parse_args():
    p = argparse.ArgumentParser(
        description="Live face + speech emotion detection with remote translation")
    g = p.add_mutually_exclusive_group()
    g.add_argument("--picamera", action="store_true", help="Pi Camera Module (default)")
    g.add_argument("--webcam", type=int, metavar="INDEX")
    p.add_argument("--every", type=int, default=2, help="video: detect every Nth frame")
    p.add_argument("--video-threads", type=int, default=1)

    # microphone (same names as translator_client.py)
    p.add_argument("--list-devices", action="store_true")
    p.add_argument("--input-device", default=None, help="mic device number or name")
    p.add_argument("--gain", type=float, default=1.0)
    p.add_argument("--threshold", type=float, default=None,
                   help="speech RMS threshold; default is calibrated from background noise")
    p.add_argument("--show-levels", action="store_true")
    p.add_argument("--save-clips", metavar="DIR", default=None)

    # translation (same names as translator_client.py)
    p.add_argument("--target-lang", default="ES")
    p.add_argument("--source-lang", default=None)
    p.add_argument("--speak", choices=["none", "piper", "espeak"], default="none")

    # speech emotion
    p.add_argument("--model-dir",
                   default="sherpa-onnx-sense-voice-zh-en-ja-ko-yue-int8-2024-07-17")
    p.add_argument("--emotion-language", default="auto",
                   choices=["auto", "zh", "en", "ja", "ko", "yue"])
    p.add_argument("--threads", type=int, default=2, help="speech emotion model threads")
    p.add_argument("--emotion2vec", metavar="MODEL.onnx", default=None)

    # general
    p.add_argument("--no-video", action="store_true")
    p.add_argument("--no-audio-emotion", action="store_true")
    p.add_argument("--no-translation", action="store_true")
    p.add_argument("--display", action="store_true", help="Display HAT Mini")
    p.add_argument("--hold", type=float, default=5.0,
                   help="seconds a speech emotion stays on screen")
    args = p.parse_args()

    args.target_lang = tc.TARGET_FIXES.get(args.target_lang.upper(), args.target_lang.upper())
    args.file = None     # attributes ce.run_video expects; this program is live-only
    args.pace = False
    return args


# ---------- Main ----------
def main():
    args = parse_args()

    if args.list_devices:
        import sounddevice as sd
        print(sd.query_devices())
        return

    use_emotion = not args.no_audio_emotion
    use_translation = not args.no_translation
    use_video = not args.no_video

    if use_translation and not os.environ.get("TRANSLATION_TOKEN"):
        sys.exit("Set the TRANSLATION_TOKEN environment variable "
                 "(or pass --no-translation).")

    recognizer = e2v = None
    if use_emotion:
        print("Loading speech emotion models...")
        recognizer = el.build_recognizer(args.model_dir, args.threads, args.emotion_language)
        if args.emotion2vec:
            print("Loading emotion2vec+ (the first load can take a while)...")
            e2v = el.Emotion2Vec(args.emotion2vec, args.threads)

    state = State()
    stop = threading.Event()
    threads = []
    stream = frames = muted = None

    if use_emotion or use_translation:
        stream, frames, muted = open_microphone(args)
        stream.start()
        print("Calibrating background noise (stay quiet for a second)...")
        noise = float(np.median([rms(frames.get()) for _ in range(32)]))
        threshold = (args.threshold if args.threshold is not None
                     else max(noise * 3.0, 150.0))
        print(f"  noise RMS {noise:.0f}, speech threshold {threshold:.0f}")

        emo_q = queue.Queue(maxsize=3) if use_emotion else None
        tr_q = queue.Queue(maxsize=3) if use_translation else None

        def on_utterance(audio):
            for name, q in (("emotion", emo_q), ("translation", tr_q)):
                if q is None:
                    continue
                try:
                    q.put_nowait(audio)
                except queue.Full:
                    state.set_notice(f"{name} is behind; one phrase skipped")

        threads.append(threading.Thread(
            target=segment_loop,
            args=(stop, state, frames, muted, threshold, args, on_utterance), daemon=True))
        if use_emotion:
            threads.append(threading.Thread(
                target=emotion_worker, args=(stop, state, emo_q, recognizer, e2v), daemon=True))
        if use_translation:
            threads.append(threading.Thread(
                target=translation_worker,
                args=(stop, state, tr_q, args, frames, muted), daemon=True))

    if use_video:
        threads.append(threading.Thread(target=ce.run_video, args=(stop, state, args), daemon=True))

    print("Ready. Speak! (Ctrl+C to stop)\n")
    for t in threads:
        t.start()

    disp = None
    if args.display:
        from emotion_display import EmotionDisplay
        disp = EmotionDisplay()

    try:
        with Live(render_all(state, args), refresh_per_second=4) as live:
            while any(t.is_alive() for t in threads):
                live.update(render_all(state, args))
                if disp:
                    faces, audio, _ = state.snapshot()
                    now = time.time()
                    rows = []
                    if use_video:
                        rows.append(("FACE", max(faces, key=lambda r: r[1]) if faces else None))
                    if use_emotion:
                        rows.append(("VOICE-SV", fresh(audio, "sensevoice", now, args.hold)))
                        if args.emotion2vec:
                            rows.append(("VOICE-E2V", fresh(audio, "emotion2vec", now, args.hold)))
                    last = state.latest_translation()
                    disp.show_dashboard(rows,
                                        last["heard"] if last else "",
                                        last["translated"] if last else "")
                time.sleep(0.25)
    except KeyboardInterrupt:
        pass
    finally:
        stop.set()
        for t in threads:
            t.join(timeout=3)
        if stream is not None:
            stream.stop()
            stream.close()
        if disp:
            disp.close()
        print("Stopped.")


if __name__ == "__main__":
    main()
