import os
import re
import subprocess
import tempfile
from datetime import datetime
from pathlib import Path

import streamlit as st
import torch
from TTS.api import TTS


# Raíz del proyecto: sube dos niveles desde app/ hasta sofia_voice/
# Funciona en cualquier máquina sin importar dónde esté clonado el repo
PROJECT = Path(__file__).resolve().parent.parent
RAW_DIR = PROJECT / "data" / "raw"
OUT_DIR = PROJECT / "data" / "out"

UPLOADS_DIR = os.path.join(RAW_DIR, "uploads")
REFS_DIR = os.path.join(RAW_DIR, "refs")

REFS_NEUTRA = os.path.join(REFS_DIR, "neutra")
REFS_ENERGICA = os.path.join(REFS_DIR, "energica")
REFS_SUAVE = os.path.join(REFS_DIR, "suave")

os.makedirs(UPLOADS_DIR, exist_ok=True)
os.makedirs(OUT_DIR, exist_ok=True)
os.makedirs(REFS_NEUTRA, exist_ok=True)
os.makedirs(REFS_ENERGICA, exist_ok=True)
os.makedirs(REFS_SUAVE, exist_ok=True)


def run(cmd):
    return subprocess.run(cmd, check=True, capture_output=True, text=True)


def ffmpeg_to_wav(src_path: str, dst_path: str):
    # WAV mono 48k PCM16 (estable para XTTS)
    cmd = [
        "ffmpeg", "-y",
        "-i", src_path,
        "-ac", "1",
        "-ar", "48000",
        "-c:a", "pcm_s16le",
        dst_path
    ]
    run(cmd)


def ffmpeg_export(wav_path: str, out_path: str, fmt: str):
    fmt = fmt.lower()
    if fmt == "wav":
        # ya es wav
        if wav_path != out_path:
            Path(out_path).write_bytes(Path(wav_path).read_bytes())
        return

    if fmt == "mp3":
        cmd = ["ffmpeg", "-y", "-i", wav_path, "-codec:a", "libmp3lame", "-b:a", "192k", out_path]
        run(cmd)
        return

    if fmt == "ogg":
        # Opus recomendado para voz (WhatsApp-friendly)
        cmd = ["ffmpeg", "-y", "-i", wav_path, "-c:a", "libopus", "-b:a", "24k", "-vbr", "on", "-application", "voip", out_path]
        run(cmd)
        return

    raise ValueError("Formato no soportado. Usa wav, mp3 u ogg.")


def postprocess_podcast(in_wav: str, out_wav: str, remove_silence=True, loudnorm=True, compressor=True, deesser=False):
    filters = []

    if remove_silence:
        filters.append("silenceremove=start_periods=1:start_threshold=-35dB:start_silence=0.10:stop_periods=1:stop_threshold=-35dB:stop_silence=0.20")

    if compressor:
        # compresión suave tipo podcast (no agresiva)
        filters.append("acompressor=threshold=-18dB:ratio=2.5:attack=10:release=100:makeup=4")

    if deesser:
        # de-esser suave (si notas sibilancias)
        # Nota: en algunas builds de ffmpeg puede no existir; si falla, desactívalo.
        filters.append("deesser=i=0.25")

    if loudnorm:
        filters.append("loudnorm=I=-16:TP=-1.5:LRA=11")

    af = ",".join(filters) if filters else "anull"
    cmd = ["ffmpeg", "-y", "-i", in_wav, "-af", af, out_wav]
    run(cmd)


def normalize_text_es(text: str):
    t = text.strip()

    # Normaliza comillas “inteligentes”
    t = t.replace("“", '"').replace("”", '"').replace("’", "'").replace("´", "'")

    # Normaliza puntos suspensivos unicode …
    t = t.replace("…", "...")

    # Limpieza espacios
    t = re.sub(r"[ \t]+", " ", t)
    t = re.sub(r"\n{2,}", "\n", t).strip()

    # Reglas útiles
    t = t.replace("@", " arroba ")
    t = re.sub(r"(\d+)\s*%", r"\1 por ciento", t)
    t = re.sub(r"(\d+)\.(\d+)", r"\1 punto \2", t)

    return t


def split_sentences(text: str):
    """
    Divide en frases más seguras:
    - Por . ! ? …
    - Por saltos de línea
    - También corta frases demasiado largas (para XTTS)
    """
    text = text.strip()
    # Divide primero por saltos
    blocks = [b.strip() for b in re.split(r"\n+", text) if b.strip()]

    sentences = []
    for b in blocks:
        # Divide por puntuación fuerte
        b = b.replace("…", "...").replace("“", "\"").replace("”", "\"").replace("’", "'")
        parts = re.split(r"(?<=[\.\!\?])\s+|(?<=\.\.\.)\s+", b)
        for p in parts:
            p = p.strip()
            if not p:
                continue
            sentences.append(p)

    # Si alguna frase es MUY larga, la partimos por comas
    final = []
    for s in sentences:
        if len(s) > 220:
            chunks = [c.strip() for c in s.split(",") if c.strip()]
            final.extend(chunks)
        else:
            final.append(s)

    return final


def insert_rhythm_tokens(sent: str, mode: str):
    # mode: off / suave / medio
    if mode == "off":
        return sent
    s = sent

    # Ejemplo: antes de "pero", "aunque", "entonces" agrega pausa leve con —
    if mode in ("suave", "medio"):
        s = re.sub(r"\b(pero|aunque|entonces|así que|o sea)\b", r"— \1", s, flags=re.IGNORECASE)

    # puntos suspensivos (moderados) para respiración
    if mode == "medio":
        s = re.sub(r",\s*", ", ... ", s)

    # normaliza espacios
    s = re.sub(r"\s+", " ", s).strip()
    return s


def build_ref_choices():
    # regresa dict label -> list[wav_paths]
    def wavs_in(folder):
        out = []
        for p in sorted(Path(folder).glob("*.wav")):
            out.append(str(p))
        return out

    choices = {
        "Neutra (refs/neutra)": wavs_in(REFS_NEUTRA),
        "Energética (refs/energica)": wavs_in(REFS_ENERGICA),
        "Suave (refs/suave)": wavs_in(REFS_SUAVE),
    }
    return choices


import torch
from TTS.api import TTS
import streamlit as st

@st.cache_resource
def load_tts(force_cpu: bool = False):
    """
    Carga XTTS con cache.
    - force_cpu=True fuerza CPU aunque haya CUDA
    - Si force_cpu=False, intenta GPU si está disponible
    """
    use_gpu = (torch.cuda.is_available() and (not force_cpu))

    # IMPORTANTE: evita pasar gpu=True si vamos a usar CPU
    # (porque algunas versiones intentan inicializar CUDA igual)
    tts = TTS(
        model_name="tts_models/multilingual/multi-dataset/xtts_v2",
        gpu=use_gpu
    )
    return tts, use_gpu

def tts_generate_sentence(tts, text, speaker_wavs, lang, out_wav, speed=None):
    # Intentamos pasar speed (si tu build lo soporta). Si no, fallback.
    kwargs = dict(text=text, speaker_wav=speaker_wavs, language=lang, file_path=out_wav)
    if speed is not None:
        kwargs["speed"] = speed
    try:
        tts.tts_to_file(**kwargs)

    except RuntimeError as e:
        msg = str(e)

        if ("CUBLAS_STATUS_NOT_INITIALIZED" in msg) or ("CUDA error" in msg):
            st.warning("CUDA tronó. Cambio automático a CPU para terminar la generación (más lento).")

            # recarga en CPU usando la misma función cacheada
            tts_cpu, _ = load_tts(force_cpu=True)
            tts_cpu.tts_to_file(**kwargs)

        else:
            # si es otro error, sí lo levantamos
            raise
from pydub import AudioSegment

def concat_with_crossfade(chunks, out_wav, crossfade_sec=0.04, pause_sec=0.10):
    """
    Une WAVs en orden, con:
    - crossfade suave (quita cortes feos)
    - pausa configurable entre frases
    Robusto en Windows (sin ffmpeg concat list files raros).
    """
    if not chunks:
        raise ValueError("No hay chunks para unir.")

    crossfade_ms = int(max(0, crossfade_sec) * 1000)
    pause_ms = int(max(0, pause_sec) * 1000)
    pause_seg = AudioSegment.silent(duration=pause_ms)

    merged = None

    for i, p in enumerate(chunks, start=1):
        if not os.path.exists(p):
            raise FileNotFoundError(f"No existe el chunk: {p}")

        seg = AudioSegment.from_wav(p)

        # seguridad: asegura que todos estén en el mismo formato base
        seg = seg.set_frame_rate(24000).set_channels(1).set_sample_width(2)

        if merged is None:
            merged = seg
        else:
            # pausa + append con crossfade
            merged = merged + pause_seg
            merged = merged.append(seg, crossfade=crossfade_ms)

    merged.export(out_wav, format="wav")   



# ---------------- UI ----------------
st.title("Sofía Voice — XTTS PRO")

colR1, colR2 = st.columns([1, 1])
with colR1:
    force_cpu_ui = st.checkbox("Forzar CPU (más lento, más estable)", value=False)
with colR2:
    if st.button("Reset / limpiar caché (recargar modelo)"):
        st.cache_resource.clear()
        st.rerun()

tts, use_gpu = load_tts(force_cpu=force_cpu_ui)
st.caption(f"GPU en uso: {use_gpu}")

st.subheader("A) Cargar referencias (acepta wav/mp3/m4a/mp4/ogg)")

pack = st.selectbox("Paquete / emoción", ["neutra", "energica", "suave"], index=0, key="pack_select")
ref_name = st.text_input("Nombre base (opcional)", value="sofia_ref", key="ref_name")

target_dir = {"neutra": REFS_NEUTRA, "energica": REFS_ENERGICA, "suave": REFS_SUAVE}[pack]

with st.form(key=f"form_refs_{pack}", clear_on_submit=True):
    up = st.file_uploader(
        f"Sube referencias para '{pack}' (puedes subir varias)",
        type=["wav", "mp3", "m4a", "mp4", "ogg", "opus"],
        accept_multiple_files=True,
        key=f"uploader_refs_{pack}",
    )
    submitted = st.form_submit_button(f"Guardar {len(up) if up else 0} archivo(s) en '{pack}'")

if submitted:
    if not up:
        st.warning("No subiste archivos.")
    else:
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        safe = re.sub(r"[^a-zA-Z0-9_\-]+", "_", ref_name.strip()) or "sofia_ref"

        for i, f in enumerate(up, start=1):
            src_path = os.path.join(UPLOADS_DIR, f"{ts}_{pack}_{i}_{f.name}")
            Path(src_path).write_bytes(f.getbuffer())

            dst = os.path.join(target_dir, f"{ts}_{safe}_{i}.wav")

            try:
                ffmpeg_to_wav(src_path, dst)
                st.success(f"Guardado: {dst}")
            except subprocess.CalledProcessError as e:
                st.error("FFmpeg falló al convertir.")
                st.code(e.stderr)

# 👇 key distinta por paquete => cada paquete “recuerda” sus propios archivos


# 👇 botón para que NO guarde automáticamente al cambiar el dropdown
save_now = st.button(f"Guardar {len(up) if up else 0} archivo(s) en '{pack}'", type="primary")

if save_now:
    if not up:
        st.warning("No subiste archivos.")
    else:
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        target_dir = {"neutra": REFS_NEUTRA, "energica": REFS_ENERGICA, "suave": REFS_SUAVE}[pack]

        safe = re.sub(r"[^a-zA-Z0-9_\-]+", "_", ref_name.strip()) or "sofia_ref"

        for i, f in enumerate(up, start=1):
            src_path = os.path.join(UPLOADS_DIR, f"{ts}_{pack}_{i}_{f.name}")
            Path(src_path).write_bytes(f.getbuffer())

            dst = os.path.join(target_dir, f"{ts}_{safe}_{i}.wav")

            try:
                ffmpeg_to_wav(src_path, dst)
                st.success(f"Guardado: {dst}")
            except subprocess.CalledProcessError as e:
                st.error("FFmpeg falló al convertir.")
                st.code(e.stderr)

st.divider()
st.subheader("B) Generar voz (más humana)")

ref_choices = build_ref_choices()
labels = list(ref_choices.keys())
choice = st.selectbox("Elige paquete de referencia", labels, index=0)

available = ref_choices[choice]
if not available:
    st.warning("No hay .wav en ese paquete. Sube referencias arriba.")
    st.stop()

mode_ref = st.radio("Modo referencia", ["Usar 1 (random)", "Usar 3 (multi-ref, pro)", "Auto (elige mejor)"], horizontal=True)

lang = st.selectbox("Idioma", ["es", "en"], index=0)
text = st.text_area("Texto", height=180, value="Hola. Soy Sofía. Esta es una prueba más humana.")

col1, col2, col3 = st.columns(3)
with col1:
    rhythm = st.selectbox("Ritmo (tokens)", ["off", "suave", "medio"], index=1)
with col2:
    pause = st.slider("Pausa entre frases (s)", 0.00, 0.35, 0.12, 0.01)
with col3:
    crossfade = st.slider("Crossfade (s)", 0.00, 0.12, 0.04, 0.01)

speed = st.slider("Speed (si tu build lo soporta)", 0.70, 1.20, 1.00, 0.02)

st.markdown("**Postproceso (podcast)**")
c1, c2, c3, c4 = st.columns(4)
with c1:
    pp_sil = st.checkbox("Quitar silencios", value=False)
with c2:
    pp_norm = st.checkbox("Normalizar volumen", value=True)
with c3:
    pp_comp = st.checkbox("Compresión ligera", value=True)
with c4:
    pp_des = st.checkbox("De-esser", value=False)

export_formats = st.multiselect("Exportar también en:", ["mp3", "ogg"], default=["ogg"])

def pick_refs():
    if mode_ref == "Usar 1 (random)":
        return [available[0]]  # simple: el primero (puedes random si quieres)

    if mode_ref == "Usar 3 (multi-ref, pro)":
        return available[:3] if len(available) >= 3 else available

    # Auto: probamos 2 refs y elegimos el que tenga menor "silencio" al inicio (heurística simple)
    # (rápido y útil; si quieres lo hacemos más pro luego)
    return available[:2] if len(available) >= 2 else available


if st.button("Generar"):
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_folder = os.path.join(OUT_DIR, ts)
    os.makedirs(out_folder, exist_ok=True)

    # 1) normalizar texto
    t = normalize_text_es(text) if lang == "es" else text.strip()

    # 2) split por frases
    sents = split_sentences(t)
    sents = [insert_rhythm_tokens(s, rhythm) for s in sents]
    st.write("Frases detectadas:", len(sents))
    st.json(sents[:10])  # muestra primeras 10

    # 3) elegir refs
    ref_list = pick_refs()

    # 4) generar wav por frase
    chunks = []
    for i, s in enumerate(sents, start=1):
        chunk_path = os.path.join(out_folder, f"chunk_{i:03d}.wav")
        tts_generate_sentence(tts, s, ref_list, lang, chunk_path, speed=speed)
        chunks.append(chunk_path)
    import wave

    def wav_duration_seconds(path):
        with wave.open(path, "rb") as w:
            frames = w.getnframes()
            rate = w.getframerate()
            return frames / float(rate)

    duraciones = []
    for p in chunks[:5]:  # revisa las primeras 5 para no saturar
        try:
            dur = wav_duration_seconds(p)
            duraciones.append((os.path.basename(p), round(dur, 3), os.path.getsize(p)))
        except Exception as ex:
            duraciones.append((os.path.basename(p), "ERR", str(ex)))

    st.write("Duración de los primeros chunks (nombre, segundos, bytes):")
    st.json(duraciones)
    st.write("Chunks generados:", len(chunks))
    st.write("Existe chunk_001:", os.path.exists(chunks[0]) if chunks else "no chunks")
    st.write("Lista chunks (primeros 5):", chunks[:5])
    # 5) unir con crossfade + pausas
    merged = os.path.join(out_folder, "sofia_merged.wav")
    concat_with_crossfade(chunks, merged, crossfade_sec=crossfade, pause_sec=pause)
    st.write("Merged (antes de postproceso):")
    st.audio(merged)
    st.write("Tamaño merged (bytes):", os.path.getsize(merged))
    # 6) postproceso podcast
    final_wav = os.path.join(out_folder, f"sofia_final_{ts}.wav")
    try:
        postprocess_podcast(merged, final_wav, remove_silence=pp_sil, loudnorm=pp_norm, compressor=pp_comp, deesser=pp_des)
    except subprocess.CalledProcessError:
        # si de-esser no existe en tu ffmpeg, cae aquí
        if pp_des:
            st.warning("Tu ffmpeg no soporta de-esser. Genero sin de-esser.")
            postprocess_podcast(merged, final_wav, remove_silence=pp_sil, loudnorm=pp_norm, compressor=pp_comp, deesser=False)
        else:
            raise

    st.success("Listo ✅")
    st.audio(final_wav)
    st.code(final_wav)

    # 7) export extras
    for fmt in export_formats:
        outp = os.path.join(out_folder, f"sofia_final_{ts}.{fmt}")
        ffmpeg_export(final_wav, outp, fmt)
        st.write(f"Export {fmt}:")
        st.code(outp)

if torch.cuda.is_available():
    torch.cuda.empty_cache()