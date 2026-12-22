import base64
import io
import unittest

import av
import numpy as np
from PIL import Image
from types import SimpleNamespace
from unittest.mock import patch

from verification import Invalid, Verifier, sample_video


def image():
    buf = io.BytesIO()
    canvas = Image.new("RGBA", (200, 120))
    canvas.save(buf, "PNG")
    return buf.getvalue()


class TestService(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.engine = Verifier()

    def test_rejects_blank_photo(self):
        with self.assertRaisesRegex(Invalid, "reference_face"):
            self.engine.verify(dict(mode="voice", direction="left",
                               reference=base64.b64encode(image()).decode()))

    def test_motion_order_and_passive_checks_are_both_required(self):
        # Stub scores and landmarks only for decision logic. Real models
        # are loaded by setUpClass and run on a blank image above.
        engine = self.engine
        data = base64.b64encode(image()).decode()
        body = dict(photo=data, reference=data, video=data, mode="motion", direction="left")
        frames = [np.zeros((160, 160, 3), dtype=np.uint8)] * 8
        outcomes = iter(())

        def detect(*args):
            x = next(outcomes)
            landmarks = np.float32([[40, 40], [100, 40], [x, 70]])
            return SimpleNamespace(landmarks=landmarks, bbox=np.array([10, 10, 130, 140])), np.array([1.0])

        with patch("verification.sample_video", return_value=(frames, 6)), \
                patch.object(engine, "face", side_effect=detect), patch.object(engine, "liveness", return_value=1.) as pad:
            outcomes = iter([70, 70, 70, 84, 78, 70, 65, 54, 70, 70])
            result = engine.verify(body)
            self.assertEqual((result["matchedFrames"], result["liveFrames"]), (8, 8))
            outcomes = iter([70, 70, 70, 54, 65, 70, 78, 84, 70, 70])
            with self.assertRaisesRegex(Invalid, "motion"):
                engine.verify(body)
            pad.side_effect = [1.] * 5 + [0.] * 3
            outcomes = iter([70, 70, 70, 84, 78, 70, 65, 54, 70, 70])
            with self.assertRaisesRegex(Invalid, "spoof"):
                engine.verify(body)

    def test_video_timestamps_and_audio(self):
        buf = io.BytesIO()
        with av.open(buf, "w", format="webm") as movie:
            stream = movie.add_stream("libvpx", rate=10)
            stream.width, stream.height = 320, 240
            for i in range(56):
                frame = av.VideoFrame.from_ndarray(np.zeros((240, 320, 3), dtype=np.uint8), format="rgb24")
                frame.pts = i
                movie.mux(stream.encode(frame))
            movie.mux(stream.encode())
        frames, seconds = sample_video(buf.getvalue(), False)
        self.assertGreaterEqual(len(frames), 6)
        self.assertAlmostEqual(seconds, 5.5, places=1)
        with self.assertRaisesRegex(Invalid, "no_audio"):
            sample_video(buf.getvalue(), True)


if __name__ == "__main__":
    unittest.main()
