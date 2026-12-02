"""Serve the verified NoMaD checkpoint over the local policy HTTP protocol."""

from __future__ import annotations

import argparse
import base64
import binascii
from functools import partial
import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import json
import math
from pathlib import Path
from threading import Lock
import time

import numpy as np
from PIL import Image, UnidentifiedImageError

from .nomad_backend import NomadBackend


CHECKPOINT_SHA256 = "efd3f50def5f65d0aa57da1d2bbe1b159cf7b14e870d82495d4b4167c0aa62dd"
MAX_REQUEST_BYTES = 8 * 1024 * 1024


def decode_rgb(encoded: str) -> np.ndarray:
    with Image.open(io.BytesIO(base64.b64decode(encoded, validate=True))) as image:
        return np.asarray(image.convert("RGB"))


def parse_goal_point(value) -> tuple[float, float]:
    if not isinstance(value, list) or len(value) != 2:
        raise ValueError("goal_point must contain x and y")
    x, y = map(float, value)
    if not all(math.isfinite(v) and 0 <= v <= 1 for v in (x, y)):
        raise ValueError("goal_point coordinates must be finite and in [0, 1]")
    return x, y


def clamp_int(value, maximum: int) -> int:
    return max(1, min(maximum, int(value)))


class PolicyHandler(BaseHTTPRequestHandler):
    def __init__(self, *args, backend, report, inference_lock, **kwargs):
        self.backend = backend
        self.report = report
        self.inference_lock = inference_lock
        super().__init__(*args, **kwargs)

    def reply(self, code: int, payload: dict) -> None:
        body = json.dumps(payload, allow_nan=False).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path.rstrip("/") in ("", "/healthz"):
            self.reply(200, self.report)
        else:
            self.reply(404, {"ok": False, "code": "not_found"})

    def do_POST(self):
        if self.path.rstrip("/") != "/act":
            self.reply(404, {"ok": False, "code": "not_found"})
            return
        started = time.monotonic()
        try:
            length = int(self.headers.get("Content-Length", 0))
            if length > MAX_REQUEST_BYTES:
                self.reply(413, {"ok": False, "code": "request_too_large"})
                return
            if length <= 0:
                raise ValueError("Request body is required")
            request = json.loads(self.rfile.read(length))
            if not isinstance(request, dict):
                raise ValueError("Expected a request object")
            context_raw = request["context"]
            if not isinstance(context_raw, list) or not context_raw:
                raise ValueError("context must contain at least one RGB image")
            context = [decode_rgb(frame) for frame in context_raw]
            goal_rgb = decode_rgb(request["goal_image"])
            point = parse_goal_point(request["goal_point"])
            samples = clamp_int(request.get("num_samples", 16), 64)
            denoise_steps = clamp_int(request.get("denoise_steps", 10), 50)
        except (TypeError, ValueError, KeyError, binascii.Error, UnidentifiedImageError) as exc:
            self.reply(400, {"ok": False, "code": "invalid_request", "error": str(exc)})
            return

        try:
            with self.inference_lock:
                result = self.backend.act(context, goal_rgb, point, samples, denoise_steps)
            distance = result.get("temporal_distance")
            self.reply(200, {
                "ok": True,
                "trajectories": np.round(np.asarray(result["trajectories"], dtype=float), 4).tolist(),
                "scores": np.round(np.asarray(result["scores"], dtype=float), 4).tolist(),
                "selected": int(result["selected"]),
                "temporal_distance": None if distance is None else round(float(distance), 3),
                "done_probability": round(float(result["done_probability"]), 4),
                "confidence": round(float(result["confidence"]), 4),
                "latency_ms": int((time.monotonic() - started) * 1000),
            })
        except (BrokenPipeError, ConnectionResetError):
            return
        except Exception as exc:
            self.reply(500, {"ok": False, "code": "backend_error", "error": str(exc)})

    def log_message(self, *_args):
        pass


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--dinov2-source", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=18914)
    args = parser.parse_args()
    checkpoint = args.checkpoint.expanduser().resolve(strict=True)
    with checkpoint.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    if digest != CHECKPOINT_SHA256:
        parser.error("The checkpoint SHA-256 does not match the supported NoMaD weights")

    backend = NomadBackend(
        checkpoint=str(checkpoint), device=args.device, dinov2_source=args.dinov2_source.expanduser(),
    )
    report = {
        "ok": True,
        "backend": backend.name,
        "model": backend.model,
        "ckpt": checkpoint.name,
        "device": str(backend.device),
        "validated_checkpoint": True,
        "checkpoint_sha256": digest,
        "context_mode": backend.context_mode,
    }
    handler = partial(PolicyHandler, backend=backend, report=report, inference_lock=Lock())
    with ThreadingHTTPServer((args.host, args.port), handler) as server:
        print(json.dumps(report), flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
