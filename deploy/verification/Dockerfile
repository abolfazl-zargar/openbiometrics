FROM ghcr.io/astral-sh/uv:python3.12-bookworm-slim@sha256:e5b65587bce7de595f299855d7385fe7fca39b8a74baa261ba1b7147afa78e58
ENV PYTHONPATH=/srv/engine PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 \
    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 HOME=/tmp PIP_DISABLE_PIP_VERSION_CHECK=1
WORKDIR /srv/service
COPY deploy/verification/requirements.lock .
RUN --mount=type=bind,source=deploy/verification,target=/deps \
    if [ -d /deps/wheels ]; then export PIP_NO_INDEX=1 PIP_FIND_LINKS=/deps/wheels; fi && \
    pip install --no-cache-dir --no-compile --only-binary=:all: --require-hashes -r requirements.lock && pip check
COPY deploy/verification/models.py .
COPY deploy/verification/weights/ weights/
RUN python models.py
COPY VERSION LICENSE /srv/
COPY engine/openbiometrics /srv/engine/openbiometrics
COPY deploy/verification/licenses/ /srv/licenses/
COPY deploy/verification/speech.py deploy/verification/verification.py deploy/verification/server.py deploy/verification/test_service.py ./
USER 65532:65532
RUN python -m unittest -v test_service
HEALTHCHECK --interval=15s --timeout=4s --start-period=30s --retries=3 \
    CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health',timeout=3).close()"]
CMD ["python", "server.py"]
