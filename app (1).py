
import streamlit as st
import whisper
from transformers import pipeline
import torch
import os

st.set_page_config(page_title="Audio Transcriber & Summarizer", page_icon=":microphone:")
st.title("🎙️ Audio Transcriber & Summarizer")
st.markdown("Upload an audio file (e.g., MP3, WAV) to get its transcript and a summary.")

@st.cache_resource
def load_whisper_model():
    """Loads the Whisper model once and caches it."""
    return whisper.load_model("medium")

@st.cache_resource
def load_summarizer_pipeline():
    """Loads the summarization pipeline once and caches it."""
    return pipeline("summarization", model="facebook/bart-large-cnn")

# File uploader
uploaded_file = st.file_uploader("Choose an audio file", type=["mp3", "wav", "m4a", "ogg"])

if uploaded_file is not None:
    st.audio(uploaded_file, format=uploaded_file.type)

    # Save uploaded file to a temporary location for whisper
    with open("temp_audio.wav", "wb") as f:
        f.write(uploaded_file.getbuffer())

    st.info("Transcribing audio... This might take a few minutes for longer files.")

    # Load models
    whisper_model = load_whisper_model()
    summarizer = load_summarizer_pipeline()

    try:
        # Transcribe audio
        result = whisper_model.transcribe("temp_audio.wav")
        transcript = result["text"]

        st.success("Transcription Complete!")
        st.subheader("Full Transcript")
        st.expander("Click to view transcript").write(transcript)

        st.info("Generating summary...")

        # Summarize transcript
        # Handle potentially very long transcripts by splitting or using a different strategy
        # For simplicity, we'll try to summarize the whole thing, but max_length might be an issue
        summary_result = summarizer(
            transcript,
            max_length=250, # Adjust as needed
            min_length=80,
            do_sample=False
        )
        summary_text = summary_result[0]["summary_text"]

        st.success("Summary Generated!")
        st.subheader("Summary")
        st.write(summary_text)

    except Exception as e:
        st.error(f"An error occurred during processing: {e}")

    finally:
        # Clean up temporary file
        if os.path.exists("temp_audio.wav"):
            os.remove("temp_audio.wav")
