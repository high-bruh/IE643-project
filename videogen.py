# audio_to_video_generator.py

import torch
from diffusers import DiffusionPipeline
from diffusers.utils import export_to_video

class Audio2VideoGenerator:
    """
    Audio-to-Video generator using precomputed audio→text embeddings.
    The .pt file contains the mapped embeddings (output of your wrapper).
    """
    def __init__(self, projection_weights_path, device="cuda"):
        self.device = device

        # Load diffusion pipeline (text-to-video)
        self.pipe = DiffusionPipeline.from_pretrained(
            "damo-vilab/text-to-video-ms-1.7b",
            torch_dtype=torch.float16,
            variant="fp16"
        ).to(self.device)
        self.pipe.text_encoder.to(self.device)

        # Load mapped audio embeddings
        checkpoint = torch.load(projection_weights_path, map_location=device)
        self.audio_to_text_embeddings = checkpoint['audio_embeddings'].to(self.device)
        # Optional: store metadata if needed
        self.num_samples = self.audio_to_text_embeddings.shape[0]

    @torch.no_grad()
    def generate_video(self, index=0, num_inference_steps=25, fps=8, output_path="output.mp4"):
        """
        Generate video from a precomputed embedding by index.
        """
        if index < 0 or index >= self.num_samples:
            raise ValueError(f"Index out of range. Must be between 0 and {self.num_samples-1}")

        text_emb = self.audio_to_text_embeddings[index].unsqueeze(0)  # [1, seq_len, dim]

        # Generate video frames using diffusion model
        video_frames = self.pipe(prompt_embeds=text_emb, num_inference_steps=num_inference_steps).frames[0]

        # Export to video
        export_to_video(video_frames, output_path, fps=fps)
        return output_path
