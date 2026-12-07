from __future__ import annotations

import multiprocessing as mp
import signal
import sys
from contextlib import closing, suppress
from multiprocessing.connection import Connection
from multiprocessing.context import SpawnContext
from typing import cast

import numpy as np
from numpy.typing import NDArray

from astral_plane.core.orbslam import OrbSlam
from astral_plane.schemas.rgbd_frame import RGBDFrame
from astral_plane.settings import Settings


class SlamProcess:
    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self._context: SpawnContext = mp.get_context("spawn")
        self._tracking = False
        self._segment_offset = 0
        self._segment = 0
        self._start()

    def _start(self) -> None:
        self._connection, child = self._context.Pipe()
        self._process = self._context.Process(
            target=SlamProcess._run,
            args=(child, self._settings),
            name="orb-slam",
        )

        self._process.start()
        child.close()
        try:
            self._wait_ready()
        except BaseException:
            self._connection.close()
            self._join_process(timeout=1.0)
            raise

    def _wait_ready(self) -> None:
        while True:
            if self._connection.poll(0.1):
                try:
                    message = self._connection.recv()
                except EOFError as exc:
                    raise RuntimeError("SLAM process failed during startup") from exc
                if message == "ready":
                    return
                raise RuntimeError(f"SLAM process failed during startup: {message}")
            if not self._process.is_alive():
                self._process.join()
                raise RuntimeError("SLAM process stopped during startup")

    @staticmethod
    def _run(connection: Connection, settings: Settings) -> None:
        signal.signal(signal.SIGINT, signal.SIG_IGN)
        try:
            with closing(OrbSlam(settings)) as slam:
                connection.send("ready")
                while True:
                    command, frame = connection.recv()
                    if command == "close":
                        return
                    if command == "reset":
                        slam.reset_map()
                        connection.send(True)
                    elif command == "track":
                        pose = slam.track(frame)
                        connection.send((pose, slam.tracking, slam.map_segment))
        except (EOFError, BrokenPipeError):
            pass
        except (OSError, RuntimeError, ValueError) as exc:
            with suppress(BrokenPipeError, EOFError, OSError):
                connection.send(("error", str(exc)))
        finally:
            connection.close()

    def _request(self, command: str, frame: RGBDFrame | None = None) -> object:
        try:
            self._connection.send((command, frame))
            while True:
                if self._connection.poll(0.1):
                    result = self._connection.recv()
                    if (
                        isinstance(result, tuple)
                        and isinstance(result[0], str)
                        and result[0] == "error"
                    ):
                        raise RuntimeError(f"SLAM process failed: {result[1]}")
                    return result
                if not self._process.is_alive():
                    break
        except (BrokenPipeError, EOFError, OSError):
            pass

        self._restart()
        return None

    def _restart(self) -> None:
        self._join_process(timeout=2.0)
        exit_code = self._process.exitcode
        self._connection.close()
        self._segment_offset = self._segment + 1
        self._segment = self._segment_offset
        self._tracking = False
        print(
            f"SLAM process stopped (exit code {exit_code}); starting a new map segment",
            file=sys.stderr,
        )
        self._start()

    def track(self, frame: RGBDFrame) -> NDArray[np.float32]:
        result = self._request("track", frame)
        if result is None:
            return np.zeros((4, 4), dtype=np.float32)

        pose, self._tracking, segment = cast(
            tuple[NDArray[np.float32], bool, int], result
        )

        self._segment = self._segment_offset + segment
        return pose

    @property
    def tracking(self) -> bool:
        return self._tracking

    @property
    def map_segment(self) -> int:
        return self._segment

    def reset_map(self) -> None:
        result = self._request("reset")
        self._tracking = False
        if result is not None:
            self._segment += 1

    def _join_process(self, timeout: float) -> None:
        self._process.join(timeout=timeout)
        if self._process.is_alive():
            self._process.terminate()
            self._process.join()

    def close(self) -> None:
        if self._process.is_alive():
            with suppress(BrokenPipeError, EOFError, OSError):
                self._connection.send(("close", None))
        self._join_process(timeout=5.0)
        self._connection.close()
