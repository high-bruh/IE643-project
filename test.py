import streamlit as st
import torch
import os
from audio_to_video_generator import Audio2VideoGenerator

@st.cache_resource
def load_generator():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    return Audio2VideoGenerator(
        projection_weights_path="a2v-model.pt",
        device=device
    )

generator = load_generator()
output_path = "generated_video.mp4"

result_path = generator.generate_from_audio(
                    audio_path="temp_audio.wav",
                    output_path=output_path,
                    num_inference_steps=40,
                    guidance_scale=7.5,
                    height=256,
                    width=256,
                    num_frames=16,
                    fps=8
                )