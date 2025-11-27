# **Project Report: Audio-to-Video Generation via Cross-Modal Alignment**

**Team Name:** ClosedAI  
**Project Title:** Audio-to-Video Generation using a Baseline Diffusion Model 
**Baseline Model:** `damo-vilab/text-to-video-ms-1.7b` 
**Dataset:** LibriSpeech ASR Corpus


---

## **1. Introduction**

This project aims to generate coherent videos directly from **audio inputs** using a **frozen text-to-video (T2V) diffusion model**. The system replaces the text-based conditioning mechanism with a novel **audio-to-text embedding adapter**, allowing the model to synthesize videos from raw speech or sound without altering the diffusion backbone.

---

## **2. Problem Statement and Constraints**

The primary challenge is to condition the frozen T2V model using **audio inputs** instead of text prompts.

Key constraints:

* The **T2V model (`damo-vilab/text-to-video-ms-1.7b`)** remains **frozen** — no fine-tuning or modification of weights.
* The **only control input** is through its **text encoder embeddings** of shape **[batch_size, 77, 1024]**.
* Use of **ASR models** (i.e., transcribing audio to text first) is **explicitly disallowed**.

The goal is thus to train an **Audio Condition Encoder (Adapter)** that can map audio directly to pseudo-text embeddings compatible with the T2V diffusion model.

---

## **3. Methodology**

### **3.1 Overview**

The final pipeline integrates a pretrained audio encoder (CLAP or Whisper) with a custom trainable projection adapter, which aligns their outputs with the frozen text encoder’s latent space.

```
Audio Input
   ↓
Frozen CLAP / Whisper Audio Encoder
   ↓
Trainable Adapter (CLAPtoDAMO)
   ↓
Frozen T2V Diffusion Model
   ↓
Generated Video
```

---

## **4. Model Components**

| Component                           | Model                                             | Role                                                      | Output Shape  |
| ----------------------------------- | ------------------------------------------------- | --------------------------------------------------------- | ------------- |
| **Video Generator (Frozen)**        | `damo-vilab/text-to-video-ms-1.7b`                | Generates video frames from input embeddings              | [B, 77, 1024] |
| **Text Encoder (Frozen)**           | Built-in DAMO text encoder                        | Target embedding reference                                | [B, 77, 1024] |
| **Audio Encoder (Frozen)**          | `laion_clap.CLAP_Module` / `openai/whisper-small` | Extracts semantic audio representations                   | [B, 512]      |
| **Adapter / Projector (Trainable)** | `CLAPtoDAMO`                                      | Projects 512-dim embeddings to 77×1024 pseudo-text format | [B, 77, 1024] |

---

## **5. Architecture Design**

### **5.1 CLAP and Whisper Encoders**

Two pretrained encoders were explored for extracting semantic representations from audio:

* **CLAP (Contrastive Language-Audio Pretraining):** Provides generalized, cross-modal embeddings capturing high-level semantics of sounds and speech.
* **OpenAI Whisper:** Provides speech representations that capture linguistic content robustly, performing comparably to CLAP in this setup.

Both encoders are **frozen** during training to preserve their learned audio semantics.

### **5.2 Adapter Network (CLAPtoDAMO)**

A lightweight **projection network** bridges the gap between the 512-dimensional audio embedding space and the DAMO text embedding space.
The adapter:

* Projects `[B, 512] → [B, 1024]` via a small MLP.
* Repeats the [B, 1024] vector 77 times across the sequence dimension → `[B, 77, 1024]`.
* Matches the format expected by the DAMO text encoder output.

---

## **6. Training Strategy**

### **Stage 1: Text-to-Text Alignment**

A **text-only alignment** approach was used to train the adapter efficiently before applying it to audio.

#### **Rationale**

Both CLAP’s audio and text embeddings occupy a shared 512-dim semantic space. Therefore, aligning CLAP’s text embeddings to DAMO’s text embeddings indirectly aligns CLAP’s (and Whisper’s) audio embeddings as well.

#### **Dataset**

* **Source:** LibriSpeech transcripts
* For each caption:

  * Input: CLAP/Whisper text embedding → [1, 512]
  * Target: DAMO text encoder output → [1, 77, 1024]
* Embeddings precomputed for faster iteration.

#### **Loss Function**

A joint alignment objective:

$L = \alpha \cdot \text{MSE}(E_{\text{pred}}, E_{\text{target}}) + \beta \cdot (1 - \cos(E_{\text{pred}}, E_{\text{target}}))$

where α = 1.0, β = 0.5.

#### **Optimization**

* Optimizer: AdamW (lr = 1e-4)
* Scheduler: CosineAnnealingLR
* Batch size: 32
* Epochs: ~30
* FP16 precision on CUDA

---

## **7. Inference Pipeline (Audio-to-Video)**

1. **Load Audio:** Resample input to 48 kHz.
2. **Feature Extraction:** Pass through frozen CLAP or Whisper encoder → `[1, 512]` embedding.
3. **Projection:** Pass through the trained CLAPtoDAMO adapter → `[1, 77, 1024]` pseudo-text embedding.
4. **Video Generation:**

   ```python
   video = pipe(prompt_embeds=pseudo_text_embedding, num_frames=16).videos
   ```

   The frozen diffusion model produces a video conditioned on the audio semantics.

---

## **8. Evaluation**

| Metric                  | Description                                                |
| ----------------------- | ---------------------------------------------------------- |
| **Cosine Similarity**   | Semantic alignment between predicted and target embeddings |
| **MSE Loss**            | Measures reconstruction fidelity                           |
| **Qualitative Results** | Human evaluation of generated video relevance              |

**Target thresholds:**

* Cosine similarity ≥ 0.8
* MSE ≤ 0.1

---

## **9. Results and Observations**

* Both **CLAP** and **Whisper** encoders produced semantically valid embeddings.
* The **CLAPtoDAMO adapter** effectively aligned cross-modal representations.
* Generated videos reflected **weak semantic correspondence** with input audio (e.g., "speech" or "music" prompts).
* However, outputs frequently contained **flashing lights**, unstable motion, and **random artifacts**, suggesting that while conditioning alignment succeeded, temporal consistency within the diffusion process remained weak.
* These artifacts indicate that although the adapter produces valid pseudo-text embeddings, they may not yet fully capture the temporal or spatial structure required by the video generator.

---

## **10. Conclusion**

This work demonstrates a feasible pipeline for **audio-conditioned video generation** using a **frozen text-to-video diffusion model**.
By aligning **CLAP** and **Whisper** embeddings with the **DAMO text embedding space** through a lightweight projection adapter, the system learns a cross-modal bridge between audio and text domains.

While qualitative results show semantic grounding, the generated videos often display unstable and incoherent visuals (flashing and random patterns).
Future improvements for Novelty Assessment include:

* Incorporating **temporal audio context modeling**.
* Introducing **multi-frame embedding conditioning** instead of static projections.
* Fine-tuning a lightweight temporal alignment module.

