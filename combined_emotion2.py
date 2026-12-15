import argparse
import threading
import time
from collections import Counter

import cv2
import numpy as np
import onnxruntime as ort
from rich.console import Console, Group
from rich.live import Live
from rich.table import Table

# ---------- Label normalization ----------
NORMALIZE = {
    "happiness": "happy", "sadness": "sad", "anger": "angry",
    "fear": "fearful", "disgust": "disgusted", "surprise": "surprised",
    "emo_unknown": "unknown",
}

def norm(label):
    s = str(label).strip("<|>").strip().lower()
    return NORMALIZE.get(s, s)

VIDEO_EMOTIONS = ["neutral", "happiness", "surprise", "sadness",
                  "anger", "disgust", "fear", "contempt"]

# ---------- Shared state ----------
class SharedState:
    def __init__(self):
        self.lock = threading.Lock()
        self.faces = []      # [(label, conf)]
        self.audio = {}      # model -> (label, conf|None, timestamp, extra)
        self.errors = {}
        # file mode only
        self.segments = []   # analyzed speech segments
        self.face_log = []   # [(video_time_s, top_face_label)]

    def set_faces(self, faces):
        with self.lock:
            self.faces = faces

    def set_audio(self, model, label, conf, extra=None):
        with self.lock:
            self.audio[model] = (norm(label), None if conf is None else float(conf),
                                 time.time(), extra or {})

    def set_error(self, who, exc):
        with self.lock:
            self.errors[who] = f"{type(exc).__name__}: {exc}"

    def snapshot(self):
        with self.lock:
            return list(self.faces), dict(self.audio), dict(self.errors)

# ---------- Audio track of a video file ----------
def analyze_audio_file(path, recognizer, e2v, args):
    """Extract the file's audio, split it into utterances, and classify each one."""
    import emotion_detector_display as el

    print(f"Extracting audio from {path}...")
    try:
        samples = el.load_audio(path)   # ffmpeg pulls the audio track out of video files
    except Exception as e:
        print(f"  no usable audio ({e})")
        return []
    if len(samples) < el.MIN_SEGMENT_S * el.SAMPLE_RATE:
        print("  audio track is empty or too short")
        return []

    vad = el.build_vad(args.vad_model, args.min_silence, args.max_speech)
    raw = []  # (start_seconds, samples)

    def drain(fed):
        while not vad.empty():
            seg = vad.front
            data = np.asarray(seg.samples, dtype=np.float32)
            start = getattr(seg, "start", None)
            if start is None:  # older sherpa-onnx: estimate from the feed position
                start = max(fed - len(data), 0)
            raw.append((start / el.SAMPLE_RATE, data))
            vad.pop()

    w = el.VAD_WINDOW
    for i in range(0, len(samples), w):
        chunk = samples[i:i + w]
        if len(chunk) < w:
            chunk = np.pad(chunk, (0, w - len(chunk)))
        vad.accept_waveform(chunk)
        drain(min(i + w, len(samples)))
    vad.flush()
    drain(len(samples))

    usable = [(s, d) for s, d in raw if len(d) >= el.MIN_SEGMENT_S * el.SAMPLE_RATE]
    segments = []
    for k, (start, data) in enumerate(usable, 1):
        print(f"  analyzing speech segment {k}/{len(usable)}...", end="\r")
        (lang, emotion, _event, text), _ = el.classify(recognizer, data)
        entry = {
            "start": start,
            "end": start + len(data) / el.SAMPLE_RATE,
            "sensevoice": (norm(emotion) or "unknown", lang, text),
            "e2v": None,
        }
        if e2v:
            top = e2v.predict(data)[0]
            entry["e2v"] = (norm(top[0]), top[1])
        segments.append(entry)
    print(f"  found {len(segments)} speech segment(s).            ")
    return segments

# ---------- Video worker ----------
def softmax(x):
    e = np.exp(x - np.max(x))
    return e / e.sum()

def run_video(stop, state, args):
    release = lambda: None
    is_file = bool(args.file)
    schedule = sorted(state.segments, key=lambda s: s["end"]) if is_file else []
    try:
        fps = 25.0
        if args.file:
            cap = cv2.VideoCapture(args.file)
            if not cap.isOpened():
                raise RuntimeError(f"Could not open {args.file}")
            fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
            read, release = cap.read, cap.release
        elif args.webcam is not None:
            cap = cv2.VideoCapture(args.webcam)
            if not cap.isOpened():
                raise RuntimeError(f"Could not open webcam {args.webcam}")
            read, release = cap.read, cap.release
        else:
            from picamera2 import Picamera2
            cam = Picamera2()
            cam.configure(cam.create_preview_configuration(
                main={"format": "RGB888", "size": (640, 480)}))
            cam.start()
            read = lambda: (True, cam.capture_array())
            release = lambda: (cam.stop(), cam.close())

        face_det = cv2.FaceDetectorYN.create(
            "face_detection_yunet_2023mar.onnx", "", (320, 320), score_threshold=0.7)
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = args.video_threads
        session = ort.InferenceSession("emotion-ferplus-8.onnx", opts,
                                       providers=["CPUExecutionProvider"])
        input_name = session.get_inputs()[0].name

        n = 0
        wall0 = time.time()
        while not stop.is_set():
            ok, frame = read()
            if not ok or frame is None:
                break
            t = n / fps          # position in the video, in seconds
            n += 1

            if is_file:
                # Release each speech result when the video reaches the end of it
                while schedule and schedule[0]["end"] <= t:
                    seg = schedule.pop(0)
                    lang_text = {"lang": seg["sensevoice"][1], "text": seg["sensevoice"][2]}
                    state.set_audio("sensevoice", seg["sensevoice"][0], None, lang_text)
                    if seg["e2v"]:
                        state.set_audio("emotion2vec", seg["e2v"][0], seg["e2v"][1])
                if args.pace:    # play at the video's real speed
                    delay = wall0 + t - time.time()
                    if delay > 0:
                        time.sleep(delay)

            if n % args.every:
                continue

            frame = cv2.resize(frame, (640, int(640 * frame.shape[0] / frame.shape[1])))
            h, w = frame.shape[:2]
            face_det.setInputSize((w, h))
            _, faces = face_det.detect(frame)
            results = []
            if faces is not None:
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                for f in faces:
                    x, y, fw, fh = map(int, f[:4])
                    x, y = max(x, 0), max(y, 0)
                    crop = gray[y:y + fh, x:x + fw]
                    if crop.size == 0:
                        continue
                    face = cv2.resize(crop, (64, 64)).astype(np.float32).reshape(1, 1, 64, 64)
                    probs = softmax(session.run(None, {input_name: face})[0][0])
                    idx = int(np.argmax(probs))
                    results.append((norm(VIDEO_EMOTIONS[idx]), float(probs[idx])))
            state.set_faces(results)
            if is_file and results:
                state.face_log.append((t, max(results, key=lambda r: r[1])[0]))
    except Exception as e:
        state.set_error("video", e)
    finally:
        state.set_faces([])
        release()

# ---------- Audio worker (live microphone, uses your emotion_detector_display.py) ----------
def run_audio(stop, state, args, recognizer, e2v):
    import emotion_detector_display as el
    try:
        el.run_mic(recognizer, args, e2v=e2v, screen=None,
                   on_result=state.set_audio, stop_event=stop, quiet=True)
    except Exception as e:
        state.set_error("audio", e)

# ---------- Terminal rendering ----------
def render(state, hold):
    faces, audio, errors = state.snapshot()
    now = time.time()

    vt = Table(title="Video (face)")
    vt.add_column("Face"); vt.add_column("Emotion"); vt.add_column("Conf")
    for i, (label, conf) in enumerate(faces):
        vt.add_row(str(i + 1), label, f"{conf:.0%}")
    if not faces:
        vt.add_row("-", "no face detected", "-")

    at = Table(title="Audio (speech)")
    for col in ("Model", "Emotion", "Conf", "Age", "Heard"):
        at.add_column(col)
    for model, (label, conf, ts, extra) in audio.items():
        at.add_row(model, label or "unknown",
                   "-" if conf is None else f"{conf:.0%}",
                   f"{now - ts:.0f}s", extra.get("text", "")[:40])
    if not audio:
        at.add_row("-", "no speech yet", "-", "-", "")

    lines = []
    fresh = [(m, v[0]) for m, v in audio.items() if now - v[2] < hold]
    if faces and fresh:
        top_face = max(faces, key=lambda r: r[1])[0]
        matches = [m for m, l in fresh if l == top_face]
        lines.append(f"Face '{top_face}' matches audio: "
                     f"{', '.join(matches) if matches else 'no'}")
    for who, msg in errors.items():
        lines.append(f"[red]{who} error: {msg}[/red]")
    return Group(vt, at, *lines)

def print_timeline(state):
    """File mode: each spoken segment next to the face emotion seen during it."""
    if not state.segments:
        return
    tbl = Table(title="Timeline: speech vs. face")
    for col in ("Time", "SenseVoice", "emotion2vec", "Face (most common)", "Heard"):
        tbl.add_column(col)
    for seg in state.segments:
        faces = [l for (t, l) in state.face_log if seg["start"] <= t <= seg["end"]]
        face = Counter(faces).most_common(1)[0][0] if faces else "-"
        sv, e2v = seg["sensevoice"], seg["e2v"]
        tbl.add_row(f"{seg['start']:.1f}-{seg['end']:.1f}s", sv[0],
                    f"{e2v[0]} {e2v[1]:.0%}" if e2v else "-",
                    face, (sv[2] or "")[:40])
    Console().print(tbl)

# ---------- Main ----------
def main():
    p = argparse.ArgumentParser(description="Combined face + speech emotion detection")
    g = p.add_mutually_exclusive_group()
    g.add_argument("--picamera", action="store_true", help="Pi Camera Module (default)")
    g.add_argument("--webcam", type=int, metavar="INDEX")
    g.add_argument("--file", type=str, metavar="PATH",
                   help="pre-recorded video; its own audio track is analyzed too")
    p.add_argument("--pace", action="store_true",
                   help="file mode: play at the video's real speed")
    p.add_argument("--every", type=int, default=2, help="video: detect every Nth frame")
    p.add_argument("--video-threads", type=int, default=1)
    # audio options (same names as emotion_detector_display.py)
    p.add_argument("--model-dir",
                   default="sherpa-onnx-sense-voice-zh-en-ja-ko-yue-int8-2024-07-17")
    p.add_argument("--vad-model", default="silero_vad.onnx")
    p.add_argument("--device", type=int, default=None, help="microphone device index")
    p.add_argument("--language", default="auto",
                   choices=["auto", "zh", "en", "ja", "ko", "yue"])
    p.add_argument("--threads", type=int, default=2, help="audio model threads")
    p.add_argument("--min-silence", type=float, default=0.5)
    p.add_argument("--max-speech", type=float, default=10.0)
    p.add_argument("--emotion2vec", metavar="MODEL.onnx", default=None)
    # general
    p.add_argument("--no-audio", action="store_true")
    p.add_argument("--no-video", action="store_true")
    p.add_argument("--display", action="store_true", help="Display HAT Mini")
    p.add_argument("--hold", type=float, default=5.0,
                   help="seconds an audio result stays on screen")
    args = p.parse_args()

    # Load audio models up front, before the live terminal view starts
    recognizer = e2v = None
    if not args.no_audio:
        import emotion_detector_display as el
        print("Loading audio models...")
        recognizer = el.build_recognizer(args.model_dir, args.threads, args.language)
        if args.emotion2vec:
            print("Loading emotion2vec+ (large; the first load can take a while)...")
            e2v = el.Emotion2Vec(args.emotion2vec, args.threads)

    state = SharedState()
    if args.file and not args.no_audio:
        state.segments = analyze_audio_file(args.file, recognizer, e2v, args)

    stop = threading.Event()
    threads = []
    if not args.no_video:
        threads.append(threading.Thread(target=run_video, args=(stop, state, args), daemon=True))
    if not args.no_audio and not args.file:   # live mic only when not reading a file
        threads.append(threading.Thread(target=run_audio,
                                        args=(stop, state, args, recognizer, e2v), daemon=True))
    for t in threads:
        t.start()

    disp = None
    if args.display:
        from emotion_display import EmotionDisplay
        disp = EmotionDisplay()

    try:
        with Live(render(state, args.hold), refresh_per_second=4) as live:
            while any(t.is_alive() for t in threads):
                live.update(render(state, args.hold))
                if disp:
                    faces, audio, _ = state.snapshot()
                    now = time.time()

                    def fresh(model):
                        v = audio.get(model)
                        return (v[0], v[1]) if v and now - v[2] < args.hold else None

                    rows = []
                    if not args.no_video:
                        face = max(faces, key=lambda r: r[1]) if faces else None
                        rows.append(("FACE", face))
                    if not args.no_audio:
                        rows.append(("VOICE - SenseVoice", fresh("sensevoice")))
                        if args.emotion2vec:
                            rows.append(("VOICE - emotion2vec", fresh("emotion2vec")))
                    disp.show_all(rows)
                time.sleep(0.25)
            live.update(render(state, args.hold))
        if args.file:
            print_timeline(state)
    except KeyboardInterrupt:
        pass
    finally:
        stop.set()
        for t in threads:
            t.join(timeout=3)
        if disp:
            disp.close()

if __name__ == "__main__":
    main()