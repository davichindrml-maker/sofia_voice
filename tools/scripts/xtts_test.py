import os

from TTS.api import TTS
from pathlib import Path 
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

# Raíz del proyecto relativa a este script (tools/scripts/ -> raíz)
PROJECT = Path(__file__).resolve().parent.parent.parent

ref_audio = PROJECT / "data" / "raw" / "sofia_ref.wav"
salida = PROJECT / "data" / "wav_48k" / "sofia_tts_test.wav"

assert ref_audio.exists(), f"No existe el archivo de referencia: {ref_audio}"

tts.tts_to_file(
    text=texto,
    speaker_wav=ref_audio,
    language="es",
    file_path=salida,
)

print("Audio generado correctamente.")