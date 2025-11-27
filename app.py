import gradio as gr
from audio_to_video_generator import Audio2VideoGenerator

# Load the model once
generator = Audio2VideoGenerator(
    projection_weights_path="/kaggle/input/interface/a2v-model.pt",
    device="cuda"
)

def generate_from_audio(audio_file):
    if audio_file is None:
        return "Please upload an audio file."

    output_path = "/kaggle/working/generated_video.mp4"
    generator.generate_from_audio(audio_file, output_path=output_path)
    return output_path

demo = gr.Interface(
    fn=generate_from_audio,
    inputs=gr.Audio(type="filepath", label="Upload Audio File"),
    outputs=gr.Video(label="Generated Video", ),
    title="Audio → Video Generator",
    description="Uploads an audio file and generates a video using your pretrained adapter."
)

demo.launch()
