# transcriber.py

from __future__ import annotations

import sys
import threading
import time
from collections.abc import Callable

import numpy as np
from faster_whisper import WhisperModel

from audio import AudioCapture
from config import (
    SAMPLE_RATE,
    SILENCE_RMS_THRESHOLD,
    TRANSCRIBE_CHUNK_SECONDS,
    TRANSCRIBE_OVERLAP_SECONDS,
    WHISPER_COMPUTE_TYPE,
    WHISPER_DEVICE,
    WHISPER_LANGUAGE,
    WHISPER_MODEL,
)


class LiveTranscriber:
    """Непрерывное распознавание речи через faster-whisper."""

    def __init__(
        self,
        on_text: Callable[[str], None] | None = None,
    ) -> None:
        self.on_text = on_text
        self.audio_capture = AudioCapture()

        self.running = False
        self.worker_thread: threading.Thread | None = None

        self.chunk_samples = int(
            SAMPLE_RATE * TRANSCRIBE_CHUNK_SECONDS
        )

        self.overlap_samples = int(
            SAMPLE_RATE * TRANSCRIBE_OVERLAP_SECONDS
        )

        print(
            f"[WHISPER] Загрузка модели {WHISPER_MODEL} "
            f"на {WHISPER_DEVICE}..."
        )

        self.model = WhisperModel(
            WHISPER_MODEL,
            device=WHISPER_DEVICE,
            compute_type=WHISPER_COMPUTE_TYPE,
        )

        print("[OK] Модель Whisper загружена")

    def _emit_text(self, text: str) -> None:
        """Передаёт распознанный текст обработчику или выводит в консоль."""

        cleaned_text = text.strip()

        if not cleaned_text:
            return

        if self.on_text is not None:
            self.on_text(cleaned_text)
        else:
            print(f"\n[ТЕКСТ] {cleaned_text}")

    def transcribe_audio(self, audio: np.ndarray) -> str:
        """Распознаёт один фрагмент аудио."""

        rms = float(
            np.sqrt(
                np.mean(
                    np.square(audio)
                )
            )
        )

        if rms < SILENCE_RMS_THRESHOLD:
            print(f"[ТИШИНА] RMS {rms:.4f} — пропуск")
            return ""

        segments, _info = self.model.transcribe(
            audio,
            language=WHISPER_LANGUAGE,
            beam_size=1,
            best_of=1,
            temperature=0.0,
            vad_filter=True,
            vad_parameters={
                "min_silence_duration_ms": 400,
                "speech_pad_ms": 200,
            },
            condition_on_previous_text=False,
            no_speech_threshold=0.6,
            log_prob_threshold=-1.0,
            compression_ratio_threshold=2.4,
        )

        text_parts: list[str] = []

        for segment in segments:
            text = segment.text.strip()

            if text:
                text_parts.append(text)

        return " ".join(text_parts).strip()

    def _worker(self) -> None:
        """Собирает аудио и отправляет его в Whisper."""

        audio_buffer = np.empty(
            0,
            dtype=np.float32,
        )

        print("[OK] Распознавание запущено")
        print(
            "Говори в микрофон. "
            "Для остановки нажми Ctrl+C.\n"
        )

        while self.running:
            block = self.audio_capture.read(timeout=1.0)

            if block is None:
                continue

            audio_buffer = np.concatenate(
                (
                    audio_buffer,
                    block.astype(np.float32),
                )
            )

            while (
                self.running
                and len(audio_buffer) >= self.chunk_samples
            ):
                audio_chunk = audio_buffer[
                    : self.chunk_samples
                ]

                start_time = time.monotonic()

                try:
                    text = self.transcribe_audio(
                        audio_chunk
                    )

                    processing_time = (
                        time.monotonic() - start_time
                    )

                    print(
                        f"[СКОРОСТЬ] Обработка заняла "
                        f"{processing_time:.2f} сек."
                    )

                    if text and self.running:
                        self._emit_text(text)

                except Exception as error:
                    print(
                        f"\n[WHISPER ERROR] {error}",
                        file=sys.stderr,
                    )

                if self.overlap_samples > 0:
                    keep_from = max(
                        self.chunk_samples
                        - self.overlap_samples,
                        0,
                    )
                else:
                    keep_from = self.chunk_samples

                audio_buffer = audio_buffer[
                    keep_from:
                ]

    def start(self) -> None:
        """Запускает микрофон и распознавание."""

        if self.running:
            return

        self.running = True
        self.audio_capture.start()

        self.worker_thread = threading.Thread(
            target=self._worker,
            name="WhisperWorker",
            daemon=True,
        )

        self.worker_thread.start()

    def stop(self) -> None:
        """Останавливает распознавание."""

        if not self.running:
            return

        print("\n[INFO] Остановка распознавания...")

        self.running = False
        self.audio_capture.stop()

        if self.worker_thread is not None:
            self.worker_thread.join(timeout=10)
            self.worker_thread = None

        print("[OK] Распознавание остановлено")


def main() -> None:
    transcriber: LiveTranscriber | None = None

    try:
        transcriber = LiveTranscriber()
        transcriber.start()

        while True:
            time.sleep(0.5)

    except KeyboardInterrupt:
        print("\nПолучена команда остановки.")

    except Exception as error:
        print(
            f"\n[ERROR] {error}",
            file=sys.stderr,
        )
        sys.exit(1)

    finally:
        if transcriber is not None:
            transcriber.stop()


if __name__ == "__main__":
    main()