"""Download at build time. Check every digest again before serving traffic."""
import hashlib
import os
from pathlib import Path
import shutil
import urllib.request

ZOO = "https://media.githubusercontent.com/media/opencv/opencv_zoo/48b10fa505aeb51fbd127fc60a5c660040e823b7/models/"
SHENAVA = ("https://huggingface.co/Reza2kn/Shenava-Koochik-v1.0-sherpa-onnx/resolve/"
           "8ec923790853cc3e516cbca048dfb8a5b10592d5/")
FILES = {
    "shenava.onnx": (
        SHENAVA + "model.onnx",
        "sha256", "6a564b5541920ce1c37bbc91d22e4b3a6838648b9b327eb88997e8db1f90950d"
    ),
    "shenava-tokens.txt": (
        SHENAVA + "tokens.txt",
        "sha256", "8e192963f6e666dfa5721e5cbd4710bc1ef592460a45f08cefc94b2db16a6954"
    ),
    "yunet.onnx": (
        ZOO + "face_detection_yunet/face_detection_yunet_2023mar.onnx",
        "sha256", "8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4"
    ),
    "sface.onnx": (
        ZOO + "face_recognition_sface/face_recognition_sface_2021dec.onnx",
        "sha256", "0ba9fbfa01b5270c96627c4ef784da859931e02f04419c829e83484087c34e79"
    ),
    "anti-spoof-mn3.onnx": (
        "https://storage.openvinotoolkit.org/repositories/open_model_zoo/public/2022.1/anti-spoof-mn3/anti-spoof-mn3.onnx",
        "sha384", "6de4534964b723397b3e8c995cadcf43bc007cc2f9930b95ae25f76adccece5d1d4d058d0b15117b9e4a9f758424f92a"
    ),
}
DIRECTORY = Path(__file__).parent / "weights"


def ensure_models(download=False):
    for name, (url, algo, expected) in FILES.items():
        target = DIRECTORY / name
        if not target.exists() and download:
            DIRECTORY.mkdir(exist_ok=True)
            temporary = target.with_suffix(".part")
            with urllib.request.urlopen(url, timeout=120) as src, temporary.open("wb") as dest:
                shutil.copyfileobj(src, dest)
            os.replace(temporary, target)
        with target.open("rb") as model:
            if hashlib.file_digest(model, algo).hexdigest() != expected:
                raise RuntimeError(f"Model checksum mismatch: {name}")
        print(f"Checked {name}", flush=True)


if __name__ == "__main__":
    ensure_models(download=True)
