from __future__ import annotations

import multiprocessing as mp
import queue
import signal
import time
from contextlib import suppress
from multiprocessing.connection import Connection
from multiprocessing.queues import Queue
from multiprocessing.synchronize import Event as ProcessEvent

from astral_plane.core.kinect import Kinect
from astral_plane.schemas.rgbd_frame import RGBDFrame


class Capture:
    def __init__(self) -> None:
        context = mp.get_context("spawn")
        self._frames: Queue[RGBDFrame] = context.Queue(maxsize=2)
        self._errors, child_errors = context.Pipe(duplex=False)
        self._stop = context.Event()
        self._process = context.Process(
            target=Capture._capture_frames,
            args=(self._frames, child_errors, self._stop),
            name="kinect-capture",
        )

        self._process.start()
        child_errors.close()
        self._closed = False

    def __enter__(self) -> Capture:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def read(self, timeout: float = 30.0) -> RGBDFrame | None:
        deadline = time.monotonic() + timeout
        while True:
            if self._errors.poll():
                try:
                    error = self._errors.recv()
                except EOFError:
                    error = "Kinect capture process stopped unexpectedly"
                raise RuntimeError(error)

            if not self._process.is_alive():
                raise RuntimeError("Kinect capture process stopped unexpectedly")

            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return None

            try:
                frame = self._frames.get(timeout=min(remaining, 0.1))
            except queue.Empty:
                continue

            return self._latest_frame(frame)

    @staticmethod
    def _publish_frame(frames: Queue[RGBDFrame], frame: RGBDFrame) -> None:
        try:
            frames.put_nowait(frame)
        except queue.Full:
            with suppress(queue.Empty):
                frames.get_nowait()
            with suppress(queue.Full):
                frames.put_nowait(frame)

    @staticmethod
    def _capture_frames(
        frames: Queue[RGBDFrame], errors: Connection, stop: ProcessEvent
    ) -> None:
        signal.signal(signal.SIGINT, signal.SIG_IGN)
        frames.cancel_join_thread()
        try:
            with Kinect() as camera:
                while not stop.is_set():
                    frame = camera.read(timeout=0.2)
                    if frame is not None:
                        Capture._publish_frame(frames, frame)
        except (OSError, RuntimeError) as exc:
            errors.send(f"{type(exc).__name__}: {exc}")
        finally:
            errors.close()

    def _latest_frame(self, frame: RGBDFrame) -> RGBDFrame:
        try:
            while True:
                frame = self._frames.get_nowait()
        except queue.Empty:
            return frame

    def close(self) -> None:
        if self._closed:
            return

        self._closed = True
        self._stop.set()
        self._process.join(timeout=2.0)
        if self._process.is_alive():
            self._process.terminate()
            self._process.join()

        self._frames.close()
        self._frames.join_thread()
        self._errors.close()
