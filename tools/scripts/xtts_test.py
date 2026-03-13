import os

from TTS.api import TTS

# Cargar modelo XTTS v2
import torch
use_gpu = torch.cuda.is_available()

tts = TTS(
    model_name="tts_models/multilingual/multi-dataset/xtts_v2",
    gpu=use_gpu
)
print("GPU:", use_gpu)

# Texto de prueba
texto = "Hola, soy Sofia. Esta es una prueba de mi voz generada con inteligencia artificial. " \
"Estoy aprendiendo a hablar gracias a un modelo de texto a voz."

# Ruta de referencia (usa un audio corto limpio de Sofía)
ref_audio = r"C:\sofia_voice\data\raw\sofia_ref.wav"
assert os.path.exists(ref_audio), f"No existe: {ref_audio}"
# Archivo de salida
salida = r"C:\sofia_voice\data\wav_48k\sofia_tts_test.wav"

tts.tts_to_file(
    text=texto,
    speaker_wav=ref_audio,
    language="es",
    file_path=salida,
)

print("Audio generado correctamente.")