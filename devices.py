import sounddevice as sd

print("=== Доступные аудиоустройства ===")

for i, dev in enumerate(sd.query_devices()):
    print(f"{i}: {dev['name']}")