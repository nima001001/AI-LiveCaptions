import sounddevice as sd

MIC_NAME = "Trust GXT 232"

def find_microphone():
    devices = sd.query_devices()

    for index, device in enumerate(devices):
        if MIC_NAME.lower() in device["name"].lower():
            print(f"[OK] Найден микрофон: {device['name']}")
            print(f"[OK] Индекс: {index}")
            return index

    raise Exception("Микрофон Trust GXT 232 не найден.")

if __name__ == "__main__":
    find_microphone()
