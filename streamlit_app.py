import os
import re
import tempfile
import traceback
import shutil
import streamlit as st
import yt_dlp
from sentence_transformers import SentenceTransformer
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
import pandas as pd
import matplotlib.pyplot as plt
from groq import Groq
import subprocess


# ---------------------------------------------------------
# STREAMLIT CONFIG
# ---------------------------------------------------------
st.set_page_config(
    page_title="YouTube Video Relevance Scorer — Groq Whisper (Chunked)",
    layout="wide"
)

VIDEO_RE = re.compile(r"(?:v=|\/)([0-9A-Za-z_-]{11})(?:\?|&|$)")


# ---------------------------------------------------------
# CLEAN URL
# ---------------------------------------------------------
def normalize_url(url: str) -> str:
    url = url.strip()
    m = VIDEO_RE.search(url)
    if not m:
        raise ValueError("Invalid YouTube URL")
    return f"https://www.youtube.com/watch?v={m.group(1)}"


# ---------------------------------------------------------
# CROSS-PLATFORM FFMPEG DETECTION (Windows + Linux)
# ---------------------------------------------------------
def detect_ffmpeg():
    project_dir = os.path.dirname(os.path.abspath(__file__))

    # Windows binaries (local use)
    win_ffmpeg = os.path.join(project_dir, "ffmpeg", "ffmpeg.exe")
    win_ffprobe = os.path.join(project_dir, "ffmpeg", "ffprobe.exe")

    if os.path.exists(win_ffmpeg) and os.path.exists(win_ffprobe):
        return win_ffmpeg, win_ffprobe

    # Linux binaries (Streamlit Cloud)
    return "ffmpeg", "ffprobe"


# ---------------------------------------------------------
# FETCH METADATA
# ---------------------------------------------------------
def fetch_metadata(url):
    clean = normalize_url(url)
    ydl_opts = {"quiet": True, "skip_download": True}

    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        info = ydl.extract_info(clean, download=False)

    return {
        "title": info.get("title", ""),
        "description": info.get("description", ""),
        "keywords": info.get("tags", []) or [],
    }


# ---------------------------------------------------------
# DOWNLOAD AUDIO
# ---------------------------------------------------------
def download_audio(url, outdir):
    clean = normalize_url(url)
    ffmpeg_exe, ffprobe_exe = detect_ffmpeg()

    ydl_opts = {
        "format": "bestaudio/best",
        "quiet": True,
        "outtmpl": os.path.join(outdir, "%(id)s.%(ext)s"),
        "ffmpeg_location": os.path.dirname(ffmpeg_exe) if ".exe" in ffmpeg_exe else None,
        "postprocessors": [{
            "key": "FFmpegExtractAudio",
            "preferredcodec": "mp3",
            "preferredquality": "192"
        }],
    }

    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        info = ydl.extract_info(clean, download=True)
        vid = info.get("id")

    return os.path.join(outdir, f"{vid}.mp3")


# ---------------------------------------------------------
# GET AUDIO DURATION (using ffprobe)
# ---------------------------------------------------------
def get_audio_duration(audio_path):
    ffmpeg_exe, ffprobe_exe = detect_ffmpeg()

    cmd = [
        ffprobe_exe,
        "-v", "error",
        "-show_entries", "format=duration",
        "-of", "default=noprint_wrappers=1:nokey=1",
        audio_path
    ]

    result = subprocess.check_output(cmd).decode().strip()
    return float(result)


# ---------------------------------------------------------
# SLICE AUDIO USING FFMPEG
# ---------------------------------------------------------
def slice_audio_ffmpeg(audio_path, start, duration, out_path):
    ffmpeg_exe, ffprobe_exe = detect_ffmpeg()

    cmd = [
        ffmpeg_exe,
        "-i", audio_path,
        "-ss", str(start),
        "-t", str(duration),
        "-acodec", "mp3",
        out_path,
        "-y",
    ]

    subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)


# ---------------------------------------------------------
# CHUNKED GROQ WHISPER TRANSCRIPTION
# ---------------------------------------------------------
def transcribe_chunked(audio_path):
    if "GROQ_API_KEY" not in st.secrets:
        raise RuntimeError("Missing GROQ_API_KEY in Streamlit Secrets")

    client = Groq(api_key=st.secrets["GROQ_API_KEY"])

    duration = get_audio_duration(audio_path)
    chunk_sec = 20
    n_chunks = int(duration // chunk_sec) + 1

    full_text = ""

    for idx in range(n_chunks):
        start = idx * chunk_sec
        out = audio_path.replace(".mp3", f"_{idx}.mp3")

        slice_audio_ffmpeg(audio_path, start, chunk_sec, out)

        with open(out, "rb") as f:
            try:
                resp = client.audio.transcriptions.create(
                    file=f,
                    model="whisper-large-v3",
                    response_format="text",
                )
                full_text += " " + resp
            except:
                full_text += f" [Error chunk {idx}] "

        os.remove(out)

    return full_text.strip()


# ---------------------------------------------------------
# EMBEDDING MODEL
# ---------------------------------------------------------
@st.cache_resource
def load_model():
    return SentenceTransformer("all-MiniLM-L6-v2")

model = load_model()


# ---------------------------------------------------------
# RELEVANCE SCORE
# ---------------------------------------------------------
def compute_relevance(meta, segments):
    meta_text = f"{meta['title']} {meta['description']} {' '.join(meta['keywords'])}"

    meta_emb = model.encode([meta_text])
    seg_embs = model.encode(segments)
    sims = cosine_similarity(meta_emb, seg_embs)[0]

    score = max(0, min(100, np.mean(sims) * 100 - np.mean(sims < 0.35) * 25))
    return score, sims


# ---------------------------------------------------------
# UI
# ---------------------------------------------------------
st.title("🎯 YouTube Video Relevance Scorer — Groq Whisper (Streamlit Deployable)")

url = st.text_input("Paste YouTube URL")

if st.button("Analyze"):
    tmpdir = tempfile.mkdtemp(prefix="st_rel_")

    try:
        st.info("📄 Fetching metadata…")
        meta = fetch_metadata(url)

        st.info("🎧 Downloading audio…")
        audio_path = download_audio(url, tmpdir)

        st.info("⚡ Transcribing via chunked Whisper-large-v3…")
        text = transcribe_chunked(audio_path)

        segments = [s.strip() for s in re.split(r'\n+|(?<=[.!?])\s+', text) if s.strip()]

        st.success("Transcription completed!")

        st.subheader("Video Metadata")
        st.write("**Title:**", meta["title"])
        st.write("**Description:**", meta["description"][:800])
        st.write("**Tags:**", meta["keywords"])

        st.info("📈 Scoring relevance…")
        score, sims = compute_relevance(meta, segments)
        st.metric("Relevance Score", round(score, 2))

        df = pd.DataFrame({"segment": segments, "similarity": sims})
        st.dataframe(df, height=350)

        fig, ax = plt.subplots(figsize=(12, 2))
        ax.plot(sims)
        ax.set_title("Relevance Heatmap")
        st.pyplot(fig)

    except Exception as e:
        st.error(str(e))
        st.code(traceback.format_exc())

    finally:
        shutil.rmtree(tmpdir)
