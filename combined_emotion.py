import argparse
import threading
import time

import cv2
import numpy as np
import onnxruntime as ort
from rich.console import Group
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

# ---------- Video worker ----------
def softmax(x):
    e = np.exp(x - np.max(x))
    return e / e.sum()

def run_video(stop, state, args):
    release = lambda: None
    try:
        if args.file:
            cap = cv2.VideoCapture(args.file)
            if not cap.isOpened():
                raise RuntimeError(f"Could not open {args.file}")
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
        while not stop.is_set():
            ok, frame = read()
            if not ok or frame is None:
                break
            n += 1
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
    except Exception as e:
        state.set_error("video", e)
    finally:
        state.set_faces([])
        release()

# ---------- Audio worker (uses your emotion_detector_display.py) ----------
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

# ---------- Main ----------
def main():
    p = argparse.ArgumentParser(description="Combined face + speech emotion detection")
    g = p.add_mutually_exclusive_group()
    g.add_argument("--picamera", action="store_true", help="Pi Camera Module (default)")
    g.add_argument("--webcam", type=int, metavar="INDEX")
    g.add_argument("--file", type=str, metavar="PATH", help="pre-recorded video")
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
    stop = threading.Event()
    threads = []
    if not args.no_video:
        threads.append(threading.Thread(target=run_video, args=(stop, state, args), daemon=True))
    if not args.no_audio:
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