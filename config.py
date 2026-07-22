# config.py

MICROPHONE_NAME = "Trust GXT 232"

# Whisper работает с моно-аудио 16 кГц
SAMPLE_RATE = 16_000
CHANNELS = 1

# Размер одного аудиоблока — 100 мс
BLOCK_DURATION = 0.1
BLOCK_SIZE = int(SAMPLE_RATE * BLOCK_DURATION)

# Настройки распознавания
WHISPER_MODEL = "small"
WHISPER_DEVICE = "cpu"
WHISPER_COMPUTE_TYPE = "int8"

# Сервер субтитров
SERVER_HOST = "127.0.0.1"
SERVER_PORT = 5000