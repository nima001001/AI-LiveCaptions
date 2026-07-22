# config.py

MICROPHONE_NAME = "Trust GXT 232"

# Аудио
SAMPLE_RATE = 16_000
CHANNELS = 1

# Размер одного блока звука — 100 мс
BLOCK_DURATION = 0.1
BLOCK_SIZE = int(SAMPLE_RATE * BLOCK_DURATION)

# Whisper
WHISPER_MODEL = "base"
WHISPER_DEVICE = "cpu"
WHISPER_COMPUTE_TYPE = "int8"

# Пока фиксируем русский язык.
# Позже сделаем переключатель: RU / KZ / EN / AUTO.
WHISPER_LANGUAGE = "ru"

# Сколько секунд аудио отправлять в Whisper за один раз
TRANSCRIBE_CHUNK_SECONDS = 3.0

# Перекрытие отключено, чтобы не было повторов
TRANSCRIBE_OVERLAP_SECONDS = 0.0

# Тихие фрагменты не отправляются в Whisper
SILENCE_RMS_THRESHOLD = 0.008

# Сервер
SERVER_HOST = "127.0.0.1"
SERVER_PORT = 5000