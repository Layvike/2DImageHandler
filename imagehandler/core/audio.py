"""Microphone lip-sync: a fallback when camera lip tracking is unavailable.

Works from RMS level with automatic gain: a quiet microphone would otherwise
barely move the mouth, and a loud one would peg it open. The envelope follower
also means the mouth closes between syllables instead of staying open.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class AudioSettings:
    #: level that maps to a fully open mouth, after auto-gain
    threshold: float = 0.08
    #: how quickly the mouth opens (0..1 per update at 60 Hz)
    attack: float = 0.6
    #: how quickly it closes; slower than attack, which reads as speech
    release: float = 0.25
    #: block size in samples
    block: int = 1024


class AudioLipSync:
    """Turns microphone blocks into a ``ParamMouthOpenY`` value in ``0..1``.

    ``push(samples)`` is the whole interface: call it with whatever the audio
    callback produced, then read :attr:`open`. Kept free of any audio library so
    it is testable with synthetic signals; :class:`Microphone` does the capture.
    """

    def __init__(self, settings: AudioSettings | None = None) -> None:
        self.settings = settings or AudioSettings()
        self.open = 0.0
        self.level = 0.0
        #: running peak for automatic gain, so a quiet mic still opens the mouth
        self._peak = 1e-3

    def push(self, samples: np.ndarray) -> float:
        """Consume one block of audio (float -1..1 or int16) and return openness."""
        data = np.asarray(samples)
        if data.dtype.kind == "i":
            data = data.astype(np.float32) / 32768.0
        else:
            data = data.astype(np.float32)
        if data.size == 0:
            return self.open

        rms = float(np.sqrt(np.mean(np.square(data))))
        # Remove DC offset (some microphones have a constant bias).
        centred = data - float(np.mean(data))
        rms = max(rms, float(np.sqrt(np.mean(np.square(centred)))))

        # Auto-gain: track the recent peak and normalise against it, so level
        # is relative to how loud this user's microphone actually is.
        self._peak = max(self._peak * 0.995, rms)
        normalised = rms / max(self._peak, 1e-6)
        self.level = float(np.clip(normalised, 0.0, 1.0))

        target = float(
            np.clip((normalised - self.settings.threshold) / max(1e-6, 1.0 - self.settings.threshold), 0.0, 1.0)
        )
        rate = self.settings.attack if target > self.open else self.settings.release
        self.open += (target - self.open) * float(np.clip(rate, 0.0, 1.0))
        self.open = float(np.clip(self.open, 0.0, 1.0))
        return self.open

    def reset(self) -> None:
        self.open = 0.0
        self.level = 0.0
        self._peak = 1e-3


class Microphone:
    """Optional microphone capture via ``sounddevice``.

    ``open()`` returns ``False`` with a message when no audio device or library
    is available; the UI treats that as "lip-sync unavailable" rather than an
    error, because it is an optional feature.
    """

    def __init__(self, *, device: int | None = None, block: int = 1024, sample_rate: int = 16000) -> None:
        self.device = device
        self.block = block
        self.sample_rate = sample_rate
        self.lip = AudioLipSync(AudioSettings(block=block))
        self._stream = None
        self.last_error: str | None = None
        self._buffer = np.zeros(block, np.float32)

    def open(self) -> bool:
        try:
            import sounddevice as sd
        except Exception as exc:
            self.last_error = f"sounddevice is not available: {exc}"
            return False
        try:
            self._stream = sd.InputStream(
                device=self.device,
                channels=1,
                samplerate=self.sample_rate,
                blocksize=self.block,
                dtype="float32",
                callback=self._callback,
            )
            self._stream.start()
        except Exception as exc:
            self.last_error = f"microphone could not be opened: {exc}"
            self._stream = None
            return False
        self.last_error = None
        return True

    def _callback(self, indata, frames, time_info, status) -> None:  # pragma: no cover - audio thread
        del frames, time_info, status
        self._buffer = np.asarray(indata[:, 0], np.float32).copy()

    def read(self) -> float:
        """Current mouth openness from the last audio block."""
        return self.lip.push(self._buffer)

    def close(self) -> None:
        if self._stream is not None:
            self._stream.stop()
            self._stream.close()
            self._stream = None

    def __enter__(self) -> "Microphone":
        self.open()
        return self

    def __exit__(self, *exc_info) -> None:
        self.close()
