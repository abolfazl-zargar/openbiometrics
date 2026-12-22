# CPU verification service

This deployment exposes a narrow 1:1 verification endpoint built on the OpenBiometrics engine. It takes a reference portrait, selfie and short video from a trusted backend. It keeps no identity database. No document processing, watchlists, admin dashboard or other upstream endpoints are started.

## Build on Linux amd64

Use a recent Docker Engine with BuildKit and the Compose v2 plugin. Run from the repository root.

```sh
docker build --platform linux/amd64 -f deploy/verification/Dockerfile -t openbiometrics-verification:cpu-2 .
cd deploy/verification
install -d -m 700 secrets
(umask 077 && set -C && openssl rand -hex 32 > secrets/verification_key)
chmod 444 secrets/verification_key
docker compose -p verification up -d --pull never --wait
docker compose -p verification ps
```

The secret directory must stay private. Its file must be readable by UID 65532 in the container. Use a new secret for each installation. Never expose port 8000 publicly. Attach the trusted calling service to the external network `biometrics-internal` after Compose creates it. Use HTTPS with authentication at a private gateway when crossing hosts.

```yaml
services:
  backend:
    networks: [default, biometrics]
networks:
  biometrics:
    external: true
    name: biometrics-internal
```

The image bundles pinned Linux CPython 3.12 wheels and checksum-verified model files. An online build fetches wheels from PyPI and files from the sources in `models.py`. For an offline rebuild, prefetch the locked wheels into `deploy/verification/wheels` and run `python deploy/verification/models.py` on a connected machine. Make the pinned base image available locally. To transport a built image, use `docker image save -o verification.tar openbiometrics-verification:cpu-2` and `docker image load -i verification.tar` on the target. No model downloads occur at runtime.

## Interface

`GET /health` reports readiness after model initialization. Send a JSON `POST` to `http://openbiometrics:8000/v1/verify` with `Authorization: Bearer <verification_key>` from the backend. The sample below uses placeholders.

```json
{
  "reference": "<base64 JPEG or PNG>",
  "photo": "<base64 JPEG or PNG>",
  "video": "<base64 WebM or MP4>",
  "mode": "motion",
  "direction": "left"
}
```

- Use plain base64 without URI prefixes. Limits are 2 MB, 1 MB and 8 MB respectively and 15 MB total JSON. Send one clearly visible face in every frame. Record 5–30 seconds. The decoder checks video timestamps with a small tolerance for the last frame.
- A motion prompt asks the subject to turn slightly toward their own `left` or `right` first, then the other way. Mirror the preview only. A successful motion check returns `motion_observed`.
- For Persian voice challenges, set `mode` to `voice` and include `expectedPhrase` from the server-side session, for example `"من ۲۸ کتاب آبی دارم"`. Keep the same direction field. The format is one word, a two-digit number and one to four words. Use a new phrase per session. Never accept an expected phrase supplied by the browser.
- Audio is resampled to 16 kHz mono in memory. [Shenava Koochik](https://huggingface.co/Reza2kn/Shenava-Koochik-v1.0-sherpa-onnx) decodes Persian speech offline with sherpa-onnx. The comparison accepts Persian, Arabic and Latin digits and equivalent Persian number words. The service returns `phrase_matched` for a complete ordered match or 422 `phrase_mismatch` for unsuccessful transcription. It never sends the transcript back. Missing `expectedPhrase` retains the legacy `audio_present` signal for manual review only. Reject that signal for automated decisions. This checks the spoken content. It cannot identify the speaker, prove lip synchronization, or rule out dubbed audio.
- HTTP 200 returns `passed`, `matchedFrames`, `liveFrames`, `similarity`, `liveness`, `seconds` and `challenge`. HTTP 422 returns `passed: false` and a reason. Treat every other response as inconclusive. A busy worker returns 503. Size for one in-flight analysis per worker and measure on the intended CPU.
- The detector checks single-face presence, and the selfie must pass quality gates. Each sampled frame must match both portraits. The median passive score and at least six individual frames must pass. `FACE_THRESHOLD` defaults to 0.45 and `PAD_THRESHOLD` to 0.80. These are initial settings. Measure errors on representative cameras and populations and evaluate replay and presentation attacks before making decisions. Scores alone cannot establish user identity, capture freshness or certification.
- Run `docker run --rm --network none openbiometrics-verification:cpu-2 python -m unittest -v test_service` to repeat the checks. Tests include model startup, empty input rejection, real video decoding, and simulated pose/score sequences for decision logic.

## Models

The deployment uses [YuNet](https://github.com/opencv/opencv_zoo/tree/48b10fa505aeb51fbd127fc60a5c660040e823b7/models/face_detection_yunet), [SFace](https://github.com/opencv/opencv_zoo/tree/48b10fa505aeb51fbd127fc60a5c660040e823b7/models/face_recognition_sface) with native OpenCV preprocessing, and the [original RGB ONNX anti-spoof-mn3](https://docs.openvino.ai/2023.3/omz_models_model_anti_spoof_mn3.html). See `licenses/` for upstream notices. Review model provenance, dataset conditions and intended use separately from the engine license.
