#!/usr/bin/env python3
"""
Speech emotion detection in the terminal: live microphone OR audio files.

Pipeline: audio -> Silero VAD (finds utterances) -> SenseVoice-Small INT8
(via sherpa-onnx) -> prints language, emotion, and transcript per utterance.

Setup (Raspberry Pi OS, 64-bit):
    sudo apt install libportaudio2 ffmpeg
    pip install sherpa-onnx sounddevice numpy

    # SenseVoice INT8 (zh/en/ja/ko/yue) and the Silero VAD model:
    wget https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-sense-voice-zh-en-ja-ko-yue-int8-2024-07-17.tar.bz2
    tar xf sherpa-onnx-sense-voice-zh-en-ja-ko-yue-int8-2024-07-17.tar.bz2
    wget https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/silero_vad.onnx

Run:
    python3 emotion_detector_display.py                      # live microphone
    python3 emotion_detector_display.py clip.wav             # one file
    python3 emotion_detector_display.py a.wav b.mp3 c.flac   # several files
    python3 emotion_detector_display.py --whole clip.wav     # treat each file as ONE utterance
    python3 emotion_detector_display.py --emotion2vec emotion2vec_plus_large.onnx clip.wav
        (adds a second, language-agnostic emotion reading under each SenseVoice one;
         needs: pip install onnxruntime)
    python3 emotion_detector_display.py --display            # also show on a Display HAT Mini
    python3 emotion_detector_display.py --display --show-text --hold 8
    python3 emotion_detector_display.py --list-devices

File decoding uses ffmpeg when installed (any format: wav, mp3, m4a, flac, ...).
Without ffmpeg it falls back to the soundfile package (pip install soundfile).

This file can also be imported by combined_emotion.py. In that case run_mic()
is called with on_result (a callback that receives each result), stop_event
(to end the loop from another thread), and quiet=True (no terminal printing).
"""
import argparse
import json
import queue
import re
import shutil
import subprocess
import sys
import time
from math import gcd

import numpy as np
import sherpa_onnx

SAMPLE_RATE = 16000
VAD_WINDOW = 512  # Silero VAD expects 512-sample windows at 16 kHz
MIN_SEGMENT_S = 0.4  # too short to judge emotion reliably

# emotion tag -> (emoji, ANSI color)
STYLE = {
    "HAPPY": ("😊", "\033[93m"),
    "SAD": ("😢", "\033[94m"),
    "ANGRY": ("😠", "\033[91m"),
    "NEUTRAL": ("😐", "\033[37m"),
    "FEARFUL": ("😨", "\033[95m"),
    "DISGUSTED": ("🤢", "\033[92m"),
    "SURPRISED": ("😲", "\033[96m"),
}
RESET = "\033[0m"
TAG_RE = re.compile(r"<\|([^|]*)\|>")


def clean_tag(value):
    """'<|HAPPY|>' -> 'HAPPY'."""
    return (value or "").replace("<|", "").replace("|>", "").strip().upper()


def build_recognizer(model_dir, threads, language):
    return sherpa_onnx.OfflineRecognizer.from_sense_voice(
        model=f"model.int8.onnx",
        tokens=f"tokens.txt",
        num_threads=threads,
        use_itn=True,
        language=language,  # "auto", "zh", "en", "ja", "ko", "yue"
        debug=False,
    )


def build_vad(vad_model, min_silence, max_speech):
    cfg = sherpa_onnx.VadModelConfig()
    cfg.silero_vad.model = vad_model
    cfg.silero_vad.min_silence_duration = min_silence  # seconds of quiet = end of utterance
    cfg.silero_vad.min_speech_duration = 0.25
    cfg.silero_vad.max_speech_duration = max_speech  # force a split on long monologues
    cfg.silero_vad.window_size = VAD_WINDOW
    cfg.sample_rate = SAMPLE_RATE
    return sherpa_onnx.VoiceActivityDetector(cfg, buffer_size_in_seconds=30)


def parse_result(result):
    """Return (language, emotion, event, text), tolerating older sherpa-onnx versions."""
    lang = clean_tag(getattr(result, "lang", ""))
    emotion = clean_tag(getattr(result, "emotion", ""))
    event = clean_tag(getattr(result, "event", ""))
    text = result.text or ""

    # Older builds leave the tags inside the text instead of separate fields.
    tags = TAG_RE.findall(text)
    if tags:
        text = TAG_RE.sub("", text)
        for t in tags:
            t = t.upper()
            if t in STYLE or t == "EMO_UNKNOWN":
                emotion = emotion or t
            elif t in {"ZH", "EN", "JA", "KO", "YUE"}:
                lang = lang or t
            elif not event:
                event = t
    return lang, emotion, event, text.strip()


def classify(recognizer, samples):
    """Run one utterance through SenseVoice. Returns (parsed_result, decode_seconds)."""
    t0 = time.time()
    stream = recognizer.create_stream()
    stream.accept_waveform(SAMPLE_RATE, samples)
    recognizer.decode_stream(stream)
    return parse_result(stream.result), time.time() - t0


def show(parsed, audio_s, decode_s, stamp=None):
    lang, emotion, event, text = parsed
    emoji, color = STYLE.get(emotion, ("❓", "\033[90m"))
    label = emotion.capitalize() if emotion in STYLE else "Unknown"
    stamp = stamp or time.strftime("%H:%M:%S")
    extra = f"  [{event.lower()}]" if event and event not in {"SPEECH", "WITHITN", "WOITN"} else ""
    print(
        f"{stamp}  {color}{emoji} {label:<10}{RESET} "
        f"({lang or '?'}, {audio_s:.1f}s audio, {decode_s * 1000:.0f} ms){extra}"
    )
    if text:
        print(f"          \"{text}\"")
    sys.stdout.flush()


# ---------------------------------------------------------- emotion2vec+ (optional)

E2V_DEFAULT_LABELS = ["angry", "disgusted", "fearful", "happy", "neutral",
                      "other", "sad", "surprised", "unknown"]


class Emotion2Vec:
    """Language-agnostic emotion classifier (emotion2vec+ large, ONNX).

    Input  'audio':  (1, N) float32, mono, 16 kHz, values in [-1, 1]
    Output 'scores': (1, 9) probabilities (normalization + softmax are inside the graph)
    """

    def __init__(self, path, threads):
        import onnxruntime as ort  # imported here: only needed when --emotion2vec is used

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = threads
        self.sess = ort.InferenceSession(path, opts, providers=["CPUExecutionProvider"])
        self.input_name = self.sess.get_inputs()[0].name
        self.labels = self._read_labels()

    def _read_labels(self):
        raw = self.sess.get_modelmeta().custom_metadata_map.get("labels", "")
        labels = None
        try:
            parsed = json.loads(raw)
            if isinstance(parsed, list):
                labels = [str(x) for x in parsed]
        except (ValueError, TypeError):
            labels = [x.strip() for x in raw.replace("\n", ",").split(",") if x.strip()]
        n_out = self.sess.get_outputs()[0].shape[-1]
        if not labels or (isinstance(n_out, int) and len(labels) != n_out):
            labels = E2V_DEFAULT_LABELS  # order documented on the model card
        return [l.lower() for l in labels]

    def predict(self, samples):
        """Return [(label, probability), ...] sorted from most to least likely."""
        x = np.asarray(samples, dtype=np.float32)[None, :]
        outputs = self.sess.run(None, {self.input_name: x})
        names = [o.name for o in self.sess.get_outputs()]

        # Prefer an output named like class scores; otherwise take the first
        # output whose last dimension matches the number of labels.
        idx = None
        for k, name in enumerate(names):
            if name.lower() in ("scores", "logits", "probs", "probabilities"):
                idx = k
                break
        if idx is None:
            for k, out in enumerate(outputs):
                if np.asarray(out).shape[-1] == len(self.labels):
                    idx = k
                    break
        if idx is None:
            idx = 0

        scores = np.asarray(outputs[idx], dtype=np.float32)
        scores = scores.reshape(-1, scores.shape[-1]).mean(axis=0)  # average over batch/time axes

        if scores.shape[0] != len(self.labels):
            raise RuntimeError(
                f"emotion2vec output has {scores.shape[0]} values per row but there are "
                f"{len(self.labels)} labels; this model may output embeddings, not class scores "
                f"(output shapes: {[np.asarray(o).shape for o in outputs]})")

        # Convert raw logits to probabilities if needed
        if scores.min() < 0 or abs(scores.sum() - 1.0) > 1e-3:
            e = np.exp(scores - scores.max())
            scores = e / e.sum()

        order = np.argsort(scores)[::-1]
        return [(self.labels[i], float(scores[i])) for i in order]


def show_e2v(e2v, samples, sensevoice_emotion):
    t0 = time.time()
    ranked = e2v.predict(samples)
    ms = (time.time() - t0) * 1000
    (top, p1), (second, p2) = ranked[0], ranked[1]
    emoji, color = STYLE.get(top.upper(), ("❓", "\033[90m"))
    if sensevoice_emotion and top.upper() == sensevoice_emotion:
        verdict = "agrees with SenseVoice"
    elif sensevoice_emotion:
        verdict = "differs from SenseVoice"
    else:
        verdict = ""
    print(
        f"          {color}{emoji} emotion2vec: {top.capitalize()} {p1:.0%}{RESET} "
        f"(then {second} {p2:.0%}, {ms:.0f} ms)  {verdict}"
    )
    sys.stdout.flush()
    return ranked


# ---------------------------------------------------------------- file mode

def load_audio(path):
    """Return mono float32 samples at 16 kHz from almost any audio file."""
    if shutil.which("ffmpeg"):
        cmd = ["ffmpeg", "-v", "error", "-i", path,
               "-f", "f32le", "-ac", "1", "-ar", str(SAMPLE_RATE), "-"]
        proc = subprocess.run(cmd, capture_output=True)
        if proc.returncode != 0:
            raise RuntimeError(proc.stderr.decode(errors="replace").strip() or "ffmpeg failed")
        return np.frombuffer(proc.stdout, dtype=np.float32)

    try:
        import soundfile as sf
    except ImportError:
        raise RuntimeError("install ffmpeg (sudo apt install ffmpeg) or pip install soundfile")
    data, sr = sf.read(path, dtype="float32", always_2d=True)
    data = data.mean(axis=1)
    if sr != SAMPLE_RATE:
        try:
            from scipy.signal import resample_poly
            g = gcd(sr, SAMPLE_RATE)
            data = resample_poly(data, SAMPLE_RATE // g, sr // g).astype(np.float32)
        except ImportError:  # crude but fine for speech
            n = int(len(data) * SAMPLE_RATE / sr)
            data = np.interp(np.linspace(0, len(data) - 1, n),
                             np.arange(len(data)), data).astype(np.float32)
    return data


def split_utterances(samples, args):
    """Cut a whole recording into utterances with the VAD."""
    vad = build_vad(args.vad_model, args.min_silence, args.max_speech)
    segments = []

    def drain():
        while not vad.empty():
            segments.append(np.asarray(vad.front.samples, dtype=np.float32))
            vad.pop()

    for i in range(0, len(samples), VAD_WINDOW):
        chunk = samples[i:i + VAD_WINDOW]
        if len(chunk) < VAD_WINDOW:
            chunk = np.pad(chunk, (0, VAD_WINDOW - len(chunk)))
        vad.accept_waveform(chunk)
        drain()
    vad.flush()
    drain()
    return segments


def run_file(path, recognizer, args, e2v=None, screen=None):
    print(f"\n=== {path}")
    try:
        samples = load_audio(path)
    except Exception as e:
        print(f"  could not read file: {e}")
        return
    if len(samples) < MIN_SEGMENT_S * SAMPLE_RATE:
        print("  audio too short or empty")
        return
    print(f"  {len(samples) / SAMPLE_RATE:.1f}s of audio")

    if args.whole:
        segments, starts = [samples], [0.0]
    else:
        raw = split_utterances(samples, args)
        segments = [s for s in raw if len(s) >= MIN_SEGMENT_S * SAMPLE_RATE]
        if not segments:  # VAD found nothing usable: classify the whole clip instead
            segments = [samples]
        starts = None

    offset = 0.0
    for seg in segments:
        parsed, decode_s = classify(recognizer, seg)
        # VAD hides each segment's true start, so label by running position instead.
        show(parsed, len(seg) / SAMPLE_RATE, decode_s,
             stamp=f"seg@{offset:5.1f}s" if starts is None else "whole   ")
        ranked = show_e2v(e2v, seg, parsed[1]) if e2v else None
        if screen:
            screen.show_emotion(parsed, ranked)
            time.sleep(args.hold)
        offset += len(seg) / SAMPLE_RATE


# ---------------------------------------------------------------- mic mode

def run_mic(recognizer, args, e2v=None, screen=None,
            on_result=None, stop_event=None, quiet=False):
    """Live microphone loop.

    on_result(model, label, confidence[, extra]) is called for every utterance:
        ("sensevoice", emotion_tag, None, {"lang": ..., "text": ...})
        ("emotion2vec", label, probability)       # only when e2v is loaded
    stop_event: a threading.Event; set it to end the loop from another thread.
    quiet: skip all terminal printing (used when another program owns the terminal).
    """
    import sounddevice as sd  # imported here so file mode works without a microphone

    vad = build_vad(args.vad_model, args.min_silence, args.max_speech)
    audio_q = queue.Queue()

    def on_audio(indata, frames, time_info, status):
        if status and not quiet:
            print(f"[audio] {status}", file=sys.stderr)
        audio_q.put(indata[:, 0].copy())

    if not quiet:
        print("Listening. Speak naturally; each pause prints a result. Ctrl+C to quit.\n")
    buffer = np.zeros(0, dtype=np.float32)

    try:
        with sd.InputStream(device=args.device, channels=1, dtype="float32",
                            samplerate=SAMPLE_RATE, blocksize=VAD_WINDOW, callback=on_audio):
            while not (stop_event and stop_event.is_set()):
                try:
                    block = audio_q.get(timeout=0.25)
                except queue.Empty:
                    block = None
                if screen:
                    screen.tick()  # return to "Listening..." after the hold time
                if block is None:
                    continue
                buffer = np.concatenate([buffer, block])
                while len(buffer) >= VAD_WINDOW:
                    vad.accept_waveform(buffer[:VAD_WINDOW])
                    buffer = buffer[VAD_WINDOW:]

                while not vad.empty():
                    samples = np.asarray(vad.front.samples, dtype=np.float32)
                    vad.pop()
                    if len(samples) < MIN_SEGMENT_S * SAMPLE_RATE:
                        continue
                    parsed, decode_s = classify(recognizer, samples)
                    if not quiet:
                        show(parsed, len(samples) / SAMPLE_RATE, decode_s)

                    ranked = None
                    if e2v:
                        ranked = (e2v.predict(samples) if quiet
                                  else show_e2v(e2v, samples, parsed[1]))

                    if on_result:
                        # SenseVoice gives no probability, so confidence is None
                        on_result("sensevoice", parsed[1], None,
                                  {"lang": parsed[0], "text": parsed[3]})
                        if ranked:
                            on_result("emotion2vec", ranked[0][0], ranked[0][1])
                    if screen:
                        screen.show_emotion(parsed, ranked)
    except KeyboardInterrupt:
        if not quiet:
            print("\nStopped.")


def main():
    p = argparse.ArgumentParser(description="Speech emotion detection (microphone or files)")
    p.add_argument("files", nargs="*", help="audio files to analyze (omit for live microphone)")
    p.add_argument("--model-dir",
                   default="sherpa-onnx-sense-voice-zh-en-ja-ko-yue-int8-2024-07-17")
    p.add_argument("--vad-model", default="silero_vad.onnx")
    p.add_argument("--device", type=int, default=None, help="microphone device index")
    p.add_argument("--language", default="auto", choices=["auto", "zh", "en", "ja", "ko", "yue"])
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--min-silence", type=float, default=0.5,
                   help="seconds of silence that end an utterance (lower = snappier)")
    p.add_argument("--max-speech", type=float, default=10.0,
                   help="split utterances longer than this many seconds")
    p.add_argument("--whole", action="store_true",
                   help="file mode: classify each file as a single utterance (no VAD splitting)")
    p.add_argument("--emotion2vec", metavar="MODEL.onnx", default=None,
                   help="also run emotion2vec+ (language-agnostic) next to SenseVoice")
    p.add_argument("--display", action="store_true",
                   help="also show results on a Pimoroni Display HAT Mini")
    p.add_argument("--hold", type=float, default=5.0,
                   help="seconds a result stays on the display (0 = until the next one)")
    p.add_argument("--show-text", action="store_true",
                   help="also show the transcript on the display")
    p.add_argument("--list-devices", action="store_true")
    args = p.parse_args()

    if args.list_devices:
        import sounddevice as sd
        print(sd.query_devices())
        return

    screen = None
    if args.display:
        from hat_display import EmotionScreen
        screen = EmotionScreen(hold=args.hold, show_text=args.show_text)

    print("Loading models...")
    recognizer = build_recognizer(args.model_dir, args.threads, args.language)

    e2v = None
    if args.emotion2vec:
        print("Loading emotion2vec+ (large, ~650 MB; the first load can take a while)...")
        e2v = Emotion2Vec(args.emotion2vec, args.threads)

    try:
        if args.files:
            for path in args.files:
                run_file(path, recognizer, args, e2v, screen)
        else:
            run_mic(recognizer, args, e2v, screen)
    finally:
        if screen:
            screen.close()


if __name__ == "__main__":
    main()
