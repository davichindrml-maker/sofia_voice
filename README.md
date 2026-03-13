# Sofía Voice — XTTS PRO

Aplicación local en Python + Streamlit para generar voz sintética de personaje usando **XTTS (Coqui TTS)**, con referencias de voz por emoción, exportación a múltiples formatos y postproceso de audio.

## Características

- Generación de voz desde texto con XTTS
- Interfaz web local con Streamlit
- Referencias organizadas por emoción:
  - `neutra`
  - `energica`
  - `suave`
- Soporte para múltiples archivos de referencia por paquete
- División de texto por frases para mejorar naturalidad
- Unión de chunks de audio
- Exportación a:
  - WAV
  - OGG
  - MP3
- Postproceso opcional:
  - normalización de volumen
  - compresión ligera
  - reducción de silencios
  - de-esser

---

## Estructura del proyecto

```text
sofia_voice/
│   constraints.txt
│
├── app/
│   └── app_xtts_pro.py
│
├── data/
│   ├── dataset/
│   │   └── sofia/
│   ├── out/
│   ├── raw/
│   │   ├── refs/
│   │   │   ├── energetica/
│   │   │   ├── neutra/
│   │   │   └── suave/
│   │   └── uploads/
│   └── wav_48k/
│
├── models/
│   ├── rvc/
│   │   └── sofia/
│   └── xtts/
│
└── tools/
    └── scripts/
        └── xtts_test.py