"""CPU-only, stateless 1:1 face verification. No identities or embeddings leave this process."""
from __future__ import annotations

import base64
import binascii
import io
import math
import os
import time

import av
import cv2
import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

from models import DIRECTORY, ensure_models
from speech import PersianSpeech, RATE
from openbiometrics.core.detector import FaceDetector
from openbiometrics.core.quality import QualityAssessor
from openbiometrics.core.recognizer import FaceRecognizer
from openbiometrics.runtime import OnnxModelSession


class Invalid(ValueError):
    """The only error codes allowed to cross the API boundary."""


def unpack(value, limit):
    if not isinstance(value, str) or not value or len(value) > 4 * ((limit + 2) // 3):
        raise Invalid("invalid_media")
    try:
        result = base64.b64decode(value, validate=True)
    except (ValueError, binascii.Error):
        raise Invalid("invalid_media") from None
    if len(result) > limit:
        raise Invalid("invalid_media")
    return result


def picture(data):
    try:
        with Image.open(io.BytesIO(data), formats=["PNG", "JPEG"]) as image:
            w, h = image.size
            if min(w, h) < 64 or max(w, h) > 4096 or w * h > 10_000_000:
                raise Invalid("image_size")
            image = ImageOps.exif_transpose(image)
            image.thumbnail((1024, 1024))
            return cv2.cvtColor(np.asarray(image.convert("RGB")), cv2.COLOR_RGB2BGR)
    except (UnidentifiedImageError, Image.DecompressionBombError, OSError, SyntaxError):
        raise Invalid("invalid_image") from None


def sample_video(data, voice):
    # MediaRecorder WebM files often have no container duration. Use decoded
    # timestamps, never a client duration or an advertised frame count.
    fmt = "matroska" if data.startswith(b"\x1aE\xdf\xa3") else "mov" if data[4:8] == b"ftyp" else None
    if not fmt:
        raise Invalid("video_format")
    started = time.monotonic()
    frames, audio = [], []
    resampler = av.AudioResampler(format="flt", layout="mono", rate=RATE) if voice else None
    audio_count = 0
    audio_start = None
    first = last = None
    try:
        with av.open(io.BytesIO(data), format=fmt, options={"protocol_whitelist": "pipe"}) as movie:
            if len(movie.streams.video) != 1 or len(movie.streams.audio) > 1:
                raise Invalid("video_format")
            v = movie.streams.video[0]
            if v.codec_context.name not in {"h264", "vp8", "vp9", "av1"}:
                raise Invalid("video_format")
            if (min(v.width, v.height) < 128 or max(v.width, v.height) > 1920
                    or v.width * v.height > 1920 * 1080):
                raise Invalid("video_size")
            v.thread_count = 2
            if movie.streams.audio and movie.streams.audio[0].codec_context.name not in {"aac", "opus", "vorbis"}:
                raise Invalid("video_format")
            count = 0
            for frame in movie.decode():
                if time.monotonic() - started > 22:
                    raise Invalid("video_size")
                if isinstance(frame, av.AudioFrame):
                    if voice:
                        if (frame.time is None or not 8000 <= frame.sample_rate <= 96000
                                or len(frame.layout.channels) > 2 or frame.samples > frame.sample_rate):
                            raise Invalid("video_format")
                        if audio_start is None:
                            audio_start = frame.time
                        if abs(frame.time - audio_start - audio_count / RATE) > 0.35:
                            raise Invalid("video_timestamps")
                        for chunk in resampler.resample(frame):
                            audio_count += chunk.samples
                            if audio_count > 31 * RATE:
                                raise Invalid("video_length")
                            audio.append(chunk.to_ndarray().ravel())
                    continue
                if not isinstance(frame, av.VideoFrame) or frame.time is None:
                    continue
                count += 1
                if first is None:
                    first = frame.time
                elapsed = frame.time - first
                if count > 1900 or elapsed > 30.25 or elapsed < 0 or frame.width * frame.height > 1920 * 1080:
                    raise Invalid("video_length")
                if last is not None and (elapsed < last or elapsed - last > 1):
                    raise Invalid("video_timestamps")
                last = elapsed
                if not frames or elapsed - frames[-1][0] >= 0.45:
                    scale = min(1, 640 / max(frame.width, frame.height))
                    image = frame.reformat(width=int(frame.width * scale), height=int(frame.height * scale), format="bgr24").to_ndarray()
                    rotation = getattr(frame, "rotation", 0)
                    if rotation:
                        image = np.ascontiguousarray(np.rot90(image, round(rotation / 90)))
                    frames.append((elapsed, image))
    except (av.FFmpegError, OverflowError, ZeroDivisionError):
        raise Invalid("video_format") from None
    # Allow up to 150 ms for the final sample interval and recorder scheduling.
    if last is None or last < 4.85 or len(frames) < 6:
        raise Invalid("video_length")
    samples = None
    if voice:
        if audio_start is None or audio_count < RATE:
            raise Invalid("no_audio")
        if audio_start < first - 0.5 or audio_start + audio_count / RATE > first + last + 0.5:
            raise Invalid("video_timestamps")
        audio.extend(chunk.to_ndarray().ravel() for chunk in resampler.resample(None))
        samples = np.concatenate(audio)
        if not np.isfinite(samples).all() or float(np.std(samples)) < 0.001:
            raise Invalid("no_audio")
    indices = np.linspace(0, len(frames) - 1, min(20, len(frames)), dtype=int)
    return [frames[i][1] for i in indices], round(last, 2), samples


def threshold(name, default):
    value = float(os.environ.get(name, default))
    if not 0 < value <= 1:
        raise RuntimeError(f"Invalid {name}")
    return value


class Verifier:
    def __init__(self):
        ensure_models()
        cv2.setNumThreads(1)
        self.match = threshold("FACE_THRESHOLD", 0.45)
        self.live = threshold("PAD_THRESHOLD", 0.80)
        self.detector = FaceDetector(model_path=str(DIRECTORY / "yunet.onnx"), ctx_id=-1, det_thresh=0.8)
        self.quality = QualityAssessor(min_face_size=32)
        # SFace has normalization embedded in its graph. Use OpenCV's native
        # SFace preprocessing, not the ArcFace [-1,1] transform.
        self.recognizer = cv2.FaceRecognizerSF.create(str(DIRECTORY / "sface.onnx"), "")
        self.pad = OnnxModelSession(DIRECTORY / "anti-spoof-mn3.onnx", ctx_id=-1)
        blank = np.zeros((112, 112, 3), dtype=np.uint8)
        self.detector.detect(blank)
        self.embedding(blank)
        self.liveness(blank)
        self.speech = PersianSpeech()
        self.speech.transcribe(np.zeros(RATE, dtype=np.float32))

    def embedding(self, aligned):
        features = self.recognizer.feature(aligned).flatten()
        norm = np.linalg.norm(features)
        if not math.isfinite(norm) or norm < 1e-8:
            raise Invalid("embedding")
        return features / norm

    def liveness(self, image):
        # Original ONNX model uses RGB and class 0 for real (Open Model Zoo).
        rgb = cv2.cvtColor(cv2.resize(image, (128, 128)), cv2.COLOR_BGR2RGB)
        tensor = (rgb.astype(np.float32) - [151.2405, 119.595, 107.8395]) / [63.0105, 56.457, 55.0035]
        probs = self.pad.run(tensor.transpose(2, 0, 1)[None].astype(np.float32))[0].ravel()
        if len(probs) != 2 or not np.isfinite(probs).all() or not np.all((probs >= 0) & (probs <= 1)) or abs(sum(probs) - 1) > 0.01:
            raise RuntimeError("Invalid PAD output")
        return float(probs[0])

    def face(self, image, kind):
        faces = self.detector.detect(image, max_faces=2)
        if len(faces) != 1:
            raise Invalid("reference_face" if kind == "reference" else "single_face")
        face = faces[0]
        if kind == "selfie" and not self.quality.assess(face.aligned, face.landmarks).is_acceptable:
            raise Invalid("photo_quality")
        if face.face_size < 18:
            raise Invalid("reference_face" if kind == "reference" else "photo_quality")
        return face, self.embedding(face.aligned)

    def verify(self, body):
        if body.get("mode") not in ("voice", "motion") or body.get("direction") not in ("left", "right"):
            raise Invalid("challenge")
        _, reference = self.face(picture(unpack(body.get("reference"), 2_000_000)), "reference")
        _, selfie = self.face(picture(unpack(body.get("photo"), 1_000_000)), "selfie")
        score = FaceRecognizer.compare(reference, selfie)
        if not score >= self.match:
            raise Invalid("face_mismatch")
        frames, seconds, audio = sample_video(unpack(body.get("video"), 8_000_000), body["mode"] == "voice")
        scores, live, poses = [], [], []
        for image in frames:
            face, feat = self.face(image, "video")
            similarity = min(FaceRecognizer.compare(known, feat) for known in (reference, selfie))
            if not similarity >= self.match:
                raise Invalid("face_mismatch")
            scores.append(similarity)
            a, b, nose = face.landmarks[:3]
            poses.append(float((nose[0] - (a[0] + b[0]) / 2) / max(np.linalg.norm(a - b), 1)))
            x, y, right, bottom = np.maximum(face.bbox, 0).astype(int)
            crop = image[y:bottom, x:right]
            if not crop.size:
                raise Invalid("single_face")
            live.append(self.liveness(crop))
        if float(np.median(live)) < self.live or sum(s >= self.live for s in live) < 6:
            raise Invalid("spoof")
        challenge = "audio_present"
        if body["mode"] == "motion":
            challenge = "motion_observed"
            # Camera feed is mirrored for preview only. The subject's left
            # moves towards image-right in the recorded bytes.
            sign = 1 if body["direction"] == "left" else -1
            if not any(p * sign > .13 and q * sign < -.13 for i, p in enumerate(poses) for q in poses[i+1:]):
                raise Invalid("motion")
        elif "expectedPhrase" in body:
            # Older manual-review callers still get audio_present only. Automatic
            # callers require an explicit match, never an echo of the phrase.
            if not self.speech.verify(audio, body["expectedPhrase"]):
                raise Invalid("phrase_mismatch")
            challenge = "phrase_matched"
        return dict(passed=True, matchedFrames=len(scores), liveFrames=sum(s >= self.live for s in live),
                    seconds=seconds, similarity=round(min(1.0, score, *scores), 4),
                    liveness=round(float(np.median(live)), 4),
                    challenge=challenge)
