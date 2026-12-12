from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np

from .types import RGBDFrame


@dataclass(slots=True)
class AstraConfig:
    width: int = 640
    height: int = 480
    fps: int = 30
    registration: bool = True
    max_pairing_ms: float = 45.0


class AstraProSource:
    """Minimal OpenNI2 capture adapter. Requires a local Orbbec/OpenNI2 runtime."""

    def __init__(self, config: AstraConfig | None = None, library_path: str | None = None):
        self.config = config or AstraConfig()
        try:
            from openni import openni2
        except ImportError as exc:
            raise RuntimeError("Install an OpenNI2 Python binding and Astra Pro runtime") from exc
        self.openni2 = openni2
        if library_path:
            openni2.initialize(library_path)
        else:
            openni2.initialize()
        self.device = openni2.Device.open_any()
        if self.config.registration:
            try:
                self.device.set_image_registration_mode(openni2.IMAGE_REGISTRATION_DEPTH_TO_COLOR)
            except Exception as exc:
                self.close()
                raise RuntimeError("Depth-to-color registration is unavailable in this driver") from exc
        self.depth_stream = self.device.create_depth_stream()
        self.color_stream = self.device.create_color_stream()
        try:
            self.depth_stream.set_video_mode(openni2.VideoMode(
                pixelFormat=openni2.PIXEL_FORMAT_DEPTH_1_MM,
                resolutionX=self.config.width, resolutionY=self.config.height, fps=self.config.fps,
            ))
            self.color_stream.set_video_mode(openni2.VideoMode(
                pixelFormat=openni2.PIXEL_FORMAT_RGB888,
                resolutionX=self.config.width, resolutionY=self.config.height, fps=self.config.fps,
            ))
        except Exception:
            # Some firmware exposes only a fixed mode; the actual frame size is checked in read().
            pass
        self.depth_stream.start()
        self.color_stream.start()
        self.sequence = 0

    def read(self) -> RGBDFrame:
        transaction_start = time.monotonic_ns()
        depth_frame = self.depth_stream.read_frame()
        color_frame = self.color_stream.read_frame()
        transaction_end = time.monotonic_ns()
        pairing_latency_ms = (transaction_end - transaction_start) / 1e6
        depth = np.frombuffer(depth_frame.get_buffer_as_uint16(), dtype=np.uint16).reshape(
            depth_frame.height, depth_frame.width
        ).astype(np.float32)
        rgb = np.frombuffer(color_frame.get_buffer_as_uint8(), dtype=np.uint8).reshape(
            color_frame.height, color_frame.width, 3
        )
        # OpenNI color streams are commonly RGB888; callers can verify the sensor format.
        if depth.shape != rgb.shape[:2]:
            raise RuntimeError("RGB and depth dimensions differ; enable true depth-to-color registration")
        frame = RGBDFrame(
            rgb.copy(), depth, (transaction_start + transaction_end) // 2,
            self.sequence, pairing_latency_ms,
        )
        self.sequence += 1
        return frame

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()

    def close(self) -> None:
        for stream_name in ("depth_stream", "color_stream"):
            stream = getattr(self, stream_name, None)
            if stream is not None:
                try:
                    stream.stop()
                except Exception:
                    pass
        try:
            self.openni2.unload()
        except Exception:
            pass
