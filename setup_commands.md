# Setup Commands — Sofía Voice XTTS PRO

Guía completa para configurar el proyecto desde cero en Windows con GPU NVIDIA.

---

## 1. Requisitos previos (instalar manualmente)

Antes de cualquier cosa, instala estas herramientas:

| Herramienta | Descarga |
|---|---|
| Miniconda (Python 3.10) | https://docs.conda.io/en/latest/miniconda.html |
| Git | https://git-scm.com/download/win |
| FFmpeg | https://ffmpeg.org/download.html |
| Visual Studio Build Tools | https://visualstudio.microsoft.com/visual-cpp-build-tools/ |

### FFmpeg — agregar al PATH
Después de descomprimir FFmpeg, agrega esta ruta a las variables de entorno del sistema:
```
C:\ffmpeg\bin
```
Verifica que funciona abriendo una terminal y ejecutando:
```bash
ffmpeg -version
```

### Visual Studio Build Tools
Durante la instalación, selecciona el workload:
- ✅ **Desarrollo para el escritorio con C++**

---

## 2. Clonar el repositorio
```bash
git clone https://github.com/TU_USUARIO/TU_REPO.git
cd TU_REPO
```

---

## 3. Crear el entorno virtual con Python 3.10
```bash
conda create -n sofia_voice python=3.10 -y
conda activate sofia_voice
```

Verifica la versión de Python:
```bash
python --version
# Debe mostrar: Python 3.10.x
```

---

## 4. Crear las carpetas necesarias del proyecto

El `.gitignore` excluye estas carpetas para no subir audios ni modelos al repo.
Hay que crearlas manualmente la primera vez:
```bash
mkdir -p C:\sofia_voice\data\raw\refs\neutra
mkdir -p C:\sofia_voice\data\raw\refs\energica
mkdir -p C:\sofia_voice\data\raw\refs\suave
mkdir -p C:\sofia_voice\data\raw\uploads
mkdir -p C:\sofia_voice\data\out
mkdir -p C:\sofia_voice\models\xtts
mkdir -p C:\sofia_voice\models\rvc\sofia
```

---

## 5. Instalar dependencias base
```bash
pip install -r requirements.txt
```

---

## 6. Instalar PyTorch con soporte CUDA

Este paso es **separado** porque requiere el índice oficial de PyTorch.
Elige el comando según tu GPU:

### RTX 5070 / RTX 40xx / RTX 30xx — CUDA 12.1 (recomendado)
```bash
pip install torch==2.3.1+cu121 torchaudio==2.3.1+cu121 --index-url https://download.pytorch.org/whl/cu121
```

### RTX 2050 (laptop del desarrollador) — CUDA 11.8
```bash
pip install torch==2.1.2+cu118 torchaudio==2.1.2+cu118 --index-url https://download.pytorch.org/whl/cu118
```

Verifica que CUDA está activo:
```bash
python -c "import torch; print(torch.cuda.is_available()); print(torch.cuda.get_device_name(0))"
```
Debe imprimir `True` y el nombre de tu GPU.

---

## 7. Verificar instalación con el script de prueba

Antes de correr la app completa, prueba que el modelo carga correctamente.
Primero necesitas tener al menos **un archivo `.wav` de referencia** en:
```
C:\sofia_voice\data\raw\sofia_ref.wav
```

Luego ejecuta:
```bash
python tools/scripts/xtts_test.py
```

Si todo está bien, verás:
```
GPU: True
Audio generado correctamente.
```

El modelo XTTS v2 se descarga automáticamente la primera vez (~2GB). 
Asegúrate de tener conexión a internet en este paso.

---

## 8. Correr la aplicación
```bash
streamlit run app/app_xtts_pro.py
```

Se abrirá automáticamente en el navegador en:
```
http://localhost:8501
```

---

## Problemas comunes

| Error | Solución |
|---|---|
| `ffmpeg not found` | Verifica que `C:\ffmpeg\bin` está en el PATH del sistema |
| `CUDA not available` | Reinstala PyTorch con el comando del paso 6 |
| `No module named 'TTS'` | Activa el entorno: `conda activate sofia_voice` |
| `Microsoft Visual C++ required` | Instala Visual Studio Build Tools (paso 1) |
| El modelo no descarga | Verifica conexión a internet y espacio en disco (~5GB libres) |