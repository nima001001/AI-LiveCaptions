# audio.py

from __future__ import annotations

import queue
import sys
import time
from pathlib import Path

import numpy as np
import sounddevice as sd
import soundfile as sf

from config import (
    BLOCK_SIZE,
    CHANNELS,
    MICROPHONE_NAME,
    SAMPLE_RATE,
)


class AudioCapture:
    """Захват звука с выбранного микрофона в отдельную очередь."""

    def __init__(
        self,
        microphone_name: str = MICROPHONE_NAME,
        sample_rate: int = SAMPLE_RATE,
        channels: int = CHANNELS,
        block_size: int = BLOCK_SIZE,
    ) -> None:
        self.microphone_name = microphone_name
        self.sample_rate = sample_rate
        self.channels = channels
        self.block_size = block_size

        self.device_index = self.find_input_device(microphone_name)
        self.audio_queue: queue.Queue[np.ndarray] = queue.Queue()
        self.stream: sd.InputStream | None = None

    @staticmethod
    def find_input_device(name_part: str) -> int:
        """Ищет устройство записи по части названия."""

        devices = sd.query_devices()
        name_part_lower = name_part.lower()

        print("\nДоступные устройства записи:")

        matching_devices: list[int] = []

        for index, device in enumerate(devices):
            max_input_channels = int(device["max_input_channels"])

            if max_input_channels <= 0:
                continue

            device_name = str(device["name"])
            print(f"  [{index}] {device_name}")

            if name_part_lower in device_name.lower():
                matching_devices.append(index)

        if not matching_devices:
            raise RuntimeError(
                f'\nМикрофон с названием "{name_part}" не найден.\n'
                "Проверь подключение микрофона и его название в Windows."
            )

        selected_index = matching_devices[0]
        selected_name = devices[selected_index]["name"]

        print(f"\n[OK] Найден микрофон: {selected_name}")
        print(f"[OK] Индекс устройства: {selected_index}")

        return selected_index

    def _callback(
        self,
        indata: np.ndarray,
        frames: int,
        time_info,
        status: sd.CallbackFlags,
    ) -> None:
        """Вызывается библиотекой при поступлении нового блока аудио."""

        if status:
            print(f"[AUDIO WARNING] {status}", file=sys.stderr)

        audio_block = indata.copy().reshape(-1).astype(np.float32)
        self.audio_queue.put(audio_block)

    def start(self) -> None:
        """Запускает поток записи."""

        if self.stream is not None:
            return

        self.stream = sd.InputStream(
            device=self.device_index,
            samplerate=self.sample_rate,
            channels=self.channels,
            dtype="float32",
            blocksize=self.block_size,
            callback=self._callback,
        )

        self.stream.start()

        print(
            f"[OK] Захват звука запущен: "
            f"{self.sample_rate} Гц, {self.channels} канал"
        )

    def stop(self) -> None:
        """Останавливает поток записи."""

        if self.stream is None:
            return

        self.stream.stop()
        self.stream.close()
        self.stream = None

        print("[OK] Захват звука остановлен")

    def read(self, timeout: float = 1.0) -> np.ndarray | None:
        """Возвращает очередной блок аудио."""

        try:
            return self.audio_queue.get(timeout=timeout)
        except queue.Empty:
            return None

    def clear_queue(self) -> None:
        """Удаляет накопившиеся аудиоблоки."""

        while not self.audio_queue.empty():
            try:
                self.audio_queue.get_nowait()
            except queue.Empty:
                break


def record_test(duration_seconds: int = 5) -> Path:
    """Записывает тестовый WAV-файл для проверки микрофона."""

    recorder = AudioCapture()
    recorded_blocks: list[np.ndarray] = []

    try:
        recorder.start()

        print(f"\nГовори в микрофон. Запись идёт {duration_seconds} секунд...")

        start_time = time.monotonic()

        while time.monotonic() - start_time < duration_seconds:
            block = recorder.read(timeout=1.0)

            if block is None:
                print("[WARNING] Аудиоданные не поступают")
                continue

            recorded_blocks.append(block)

            peak = float(np.max(np.abs(block)))
            meter_length = min(int(peak * 100), 40)
            meter = "█" * meter_length

            print(
                f"\rУровень: {meter:<40} {peak:.3f}",
                end="",
                flush=True,
            )

    finally:
        recorder.stop()
        print()

    if not recorded_blocks:
        raise RuntimeError("Микрофон не передал ни одного аудиоблока.")

    audio = np.concatenate(recorded_blocks)

    output_path = Path(__file__).parent / "test_microphone.wav"

    sf.write(
        output_path,
        audio,
        SAMPLE_RATE,
        subtype="PCM_16",
    )

    print(f"[OK] Тестовая запись сохранена:\n{output_path}")

    return output_path


if __name__ == "__main__":
    try:
        record_test(duration_seconds=5)
    except KeyboardInterrupt:
        print("\nЗапись остановлена пользователем.")
    except Exception as error:
        print(f"\n[ERROR] {error}")
        sys.exit(1)