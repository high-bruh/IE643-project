import torch
import librosa
from diffusers import DiffusionPipeline, DPMSolverMultistepScheduler
from diffusers.utils import export_to_video
import laion_clap
from torch import nn

# -----------------------------------------------------------
# Define Projection Network (must match your trained one)
# -----------------------------------------------------------
class CLAPtoDAMO(nn.Module):
    def __init__(self):
        super().__init__()
        self.projection = nn.Sequential(
            nn.Linear(512, 1024),
            nn.ReLU(),
            nn.Linear(1024, 1024)
        )

    def forward(self, x):
        x = self.projection(x)
        # Expand to match DAMO text encoder output shape [B, 77, 1024]
        x = x.unsqueeze(1).expand(-1, 77, -1)
        return x


# -----------------------------------------------------------
# Audio-to-Video Generator Class
# -----------------------------------------------------------
class Audio2VideoGenerator:
    """
    Complete audio-to-video generation pipeline
    """

    def __init__(
        self,
        projection_weights_path,
        clap_model_name="630k-audioset-best",
        damo_model_name="damo-vilab/text-to-video-ms-1.7b",
        device=None,
    ):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")

        print("\n🔹 Loading Models...\n")

        # 1. Load CLAP Audio Encoder
        self.clap_model = laion_clap.CLAP_Module(enable_fusion=False, device=self.device)
        self.clap_model.load_ckpt()
        print("✓ CLAP model loaded")

        # 2. Load DAMO Text-to-Video Diffusion Pipeline
        self.pipe = DiffusionPipeline.from_pretrained(
            damo_model_name, torch_dtype=torch.float16, variant="fp16"
        )
        self.pipe.scheduler = DPMSolverMultistepScheduler.from_config(self.pipe.scheduler.config)
        self.pipe.to(self.device)
        print("✓ DAMO Text-to-Video pipeline loaded")

        # 3. Load Projection Model
        self.projection = CLAPtoDAMO().to(self.device)
        checkpoint = torch.load(projection_weights_path, map_location=self.device)
        if "model_state_dict" in checkpoint:
            checkpoint = checkpoint["model_state_dict"]
        self.projection.load_state_dict(checkpoint, strict=False)
        self.projection.eval()
        print(f"✓ Projection network loaded from {projection_weights_path}\n")

    # -----------------------------------------------------------
    # Generate Video from Audio
    # -----------------------------------------------------------
    def generate_from_audio(
        self,
        audio_path,
        output_path="output_video.mp4",
        num_inference_steps=50,
        guidance_scale=7.5,
        height=256,
        width=256,
        num_frames=16,
        fps=8,
    ):
        print("=" * 70)
        print(f"🎬 Generating video from: {audio_path}")
        print("=" * 70)

        # 1. Load Audio
        print("\n[1] Loading and preprocessing audio...")
        audio_data, _ = librosa.load(audio_path, sr=48000)
        audio_tensor = torch.from_numpy(audio_data).float().to(self.device)
        print(f"   • Audio length: {len(audio_data) / 48000:.2f} seconds")

        # 2. Extract CLAP Embeddings
        print("[2] Extracting CLAP audio embeddings...")
        with torch.no_grad():
            audio_embed = self.clap_model.get_audio_embedding_from_data(
                x=[audio_tensor], use_tensor=True
            ).to(self.device)
        print(f"   • CLAP embedding shape: {audio_embed.shape}")

        # 3. Project to DAMO Text Embedding Space
        print("[3] Projecting embeddings to DAMO latent space...")
        with torch.no_grad():
            damo_embed = self.projection(audio_embed).half()
        print(f"   • Projected embedding shape: {damo_embed.shape}")

        # 4. Prepare Negative Prompt Embeddings
        print("[4] Preparing negative prompt embeddings...")
        with torch.no_grad():
            negative_inputs = self.pipe.tokenizer(
                "",
                padding="max_length",
                max_length=self.pipe.tokenizer.model_max_length,
                truncation=True,
                return_tensors="pt",
            )
            negative_embeds = (
                self.pipe.text_encoder(negative_inputs.input_ids.to(self.device))[0]
                .half()
            )

        # 5. Generate Video
        print(f"[5] Generating video ({num_frames} frames, {height}x{width})...")
        with torch.no_grad():
            result = self.pipe(
                prompt_embeds=damo_embed,
                negative_prompt_embeds=negative_embeds,
                guidance_scale=guidance_scale,
                num_inference_steps=num_inference_steps,
                height=height,
                width=width,
                num_frames=num_frames,
            )
        video_frames = result.frames[0]

        # 6. Export Video
        print("[6] Exporting generated video...")
        export_to_video(video_frames, output_path, fps=fps)

        print(f"\n✅ Video generation complete!")
        print(f"   Output saved at: {output_path}\n")
        print("=" * 70)
        return output_path


# -----------------------------------------------------------
# Run directly (Example)
# -----------------------------------------------------------
if __name__ == "__main__":
    generator = Audio2VideoGenerator(
        projection_weights_path="a2v-model.pt",
        device="cuda" if torch.cuda.is_available() else "cpu",
    )
    generator.generate_from_audio(
        audio_path="sample_audio.wav",
        output_path="generated_video.mp4",
        num_inference_steps=40,
        num_frames=16,
        fps=8,
    )
