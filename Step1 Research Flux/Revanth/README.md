# Step 1: Research Lineage and Major Players (Revanth)

## Our focus

Where FLUX comes from and who built it. The professor asked us to "identify the major players and research papers" and to trace FLUX back to its core. Supreet's Step 1 explains **how** FLUX.1 works inside. This step explains **where each part comes from**: which papers, which research groups, and in what order.

The short answer: the generator at the centre of FLUX (a rectified-flow transformer) is the meeting point of three research threads that developed separately between 2014 and 2023. The text encoder is a separate, swappable part, which is why we leave it out.

## The lineage at a glance

```mermaid
flowchart TB
    subgraph A["Thread 1: Architecture"]
        T["Transformer (2017)<br/>Google"] --> V["ViT (2021)<br/>Google"]
        V --> D["DiT (2023)<br/>UC Berkeley + NYU"]
    end
    subgraph B["Thread 2: Training objective"]
        DF["First diffusion model (2015)<br/>Stanford"] --> DD["DDPM (2020)<br/>UC Berkeley"]
        DD --> SDE["Score SDE (2021)<br/>Stanford + Google"]
        SDE --> FM["Flow matching / Rectified flow (2023)<br/>Meta FAIR + Weizmann / UT Austin"]
    end
    subgraph C["Thread 3: Latent space"]
        VAE["VAE (2014)<br/>Amsterdam"] --> VQ["VQGAN (2021)<br/>Heidelberg"]
        VQ --> LDM["Latent Diffusion (2022)<br/>LMU Munich"]
    end
    D --> MM["MM-DiT / SD3 (2024)<br/>Stability AI"]
    FM --> MM
    LDM --> MM
    MM --> F1["FLUX.1 (2024)<br/>Black Forest Labs"]
    F1 --> F2["FLUX.2 (2025)<br/>Black Forest Labs"]
    TE["Text encoders<br/>CLIP + T5 (FLUX.1), Mistral Small (FLUX.2)"] -.-> F1
    TE -.-> F2
```

Reading it backwards, as the professor suggested: FLUX.2 → FLUX.1 → MM-DiT (SD3) → then it splits into DiT (architecture), flow matching (training) and Latent Diffusion (latent space) → down to ViT, DDPM and VAE → the Transformer.

**What our model takes:** DiT + flow matching. That is FLUX with the text encoder, the VAE and the speed-up distillation removed. Fashion-MNIST (28×28) is small enough to skip the VAE and generate in pixel space.

## Core papers, newest to oldest

### FLUX itself (Black Forest Labs)

| Year | Paper / release | Key idea |
| --- | --- | --- |
| 2025 | [FLUX.2 launch post](https://bfl.ai/blog/flux-2), [Hugging Face write-up](https://huggingface.co/blog/flux-2) | Same generator design, larger (32B); Mistral Small as text encoder; new VAE |
| 2025 | [FLUX.1 Kontext](https://arxiv.org/abs/2506.15742), arXiv 2506.15742 | The only full BFL paper; describes the FLUX architecture |
| 2024 | FLUX.1 [schnell] / [dev] (model cards) | 12B rectified-flow transformer; [schnell] is Apache 2.0 and distilled to 1–4 steps |

### Thread 1: Architecture

| Year | Paper | Group | Key idea | Role in FLUX |
| --- | --- | --- | --- | --- |
| 2024 | [Scaling Rectified Flow Transformers](https://arxiv.org/abs/2403.03206) (SD3), ICML | Stability AI (Esser, Rombach et al.) | MM-DiT: text and image tokens attend jointly | Direct parent of FLUX.1, same authors |
| 2023 | [Scalable Diffusion Models with Transformers](https://arxiv.org/abs/2212.09748) (DiT), ICCV | UC Berkeley + NYU (Peebles, Xie) | A ViT replaces the U-Net in diffusion; adaLN conditioning | Template for our model |
| 2021 | [An Image is Worth 16x16 Words](https://arxiv.org/abs/2010.11929) (ViT), ICLR | Google Research (Dosovitskiy et al.) | Images as sequences of patch tokens | Patchify step |
| 2017 | [Attention Is All You Need](https://arxiv.org/abs/1706.03762), NeurIPS | Google (Vaswani et al.) | Self-attention | Root of the architecture |

### Thread 2: Training objective

| Year | Paper | Group | Key idea | Role in FLUX |
| --- | --- | --- | --- | --- |
| 2023 | [Flow Matching for Generative Modeling](https://arxiv.org/abs/2210.02747), ICLR | Meta AI (FAIR) + Weizmann Institute (Lipman et al.) | Train by regressing a velocity field from noise to data | The loss function |
| 2023 | [Flow Straight and Fast: Rectified Flow](https://arxiv.org/abs/2209.03003), ICLR | UT Austin (Liu, Gong, Liu) | Straight noise-to-data paths, so few sampling steps | Gives "rectified flow" its name |
| 2021 | [Score-Based Generative Modeling through SDEs](https://arxiv.org/abs/2011.13456), ICLR | Stanford + Google (Song et al.) | Diffusion in continuous time; probability-flow ODE | Bridge from diffusion to flows |
| 2020 | [DDPM](https://arxiv.org/abs/2006.11239), NeurIPS | UC Berkeley (Ho, Jain, Abbeel) | Practical diffusion with a U-Net | Last year's U-Net approach |
| 2015 | [Deep Unsupervised Learning using Nonequilibrium Thermodynamics](https://arxiv.org/abs/1503.03585), ICML | Stanford (Sohl-Dickstein et al.) | First diffusion model | Origin |

### Thread 3: Latent space

| Year | Paper | Group | Key idea | Role in FLUX |
| --- | --- | --- | --- | --- |
| 2022 | [Latent Diffusion Models](https://arxiv.org/abs/2112.10752) (Stable Diffusion), CVPR | LMU Munich / Heidelberg, CompVis (Rombach, Blattmann, Esser, Ommer) | Diffusion in a compressed latent space | Same people later founded BFL |
| 2021 | [Taming Transformers](https://arxiv.org/abs/2012.09841) (VQGAN), CVPR | Heidelberg (Esser, Rombach, Ommer) | Learned image tokenizer + transformer | Early CompVis transformer work |
| 2014 | [Auto-Encoding Variational Bayes](https://arxiv.org/abs/1312.6114) (VAE), ICLR | University of Amsterdam (Kingma, Welling) | Learned latent space | Basis of FLUX's autoencoder |

The U-Net that DiT replaced is also German: [Ronneberger et al. (2015)](https://arxiv.org/abs/1505.04597), University of Freiburg.

## Major players

| Group | Where | Contribution |
| --- | --- | --- |
| Black Forest Labs | Freiburg, founded 2024 | FLUX.1, FLUX.1 Kontext, FLUX.2, FLUX 3 |
| CompVis (Prof. Björn Ommer) | Heidelberg → LMU Munich | VQGAN, Latent Diffusion |
| Stability AI | London | Stable Diffusion releases, SD3 / MM-DiT, adversarial distillation (used for FLUX.1 [schnell]) |
| Google Research / Brain | USA, Zürich | Transformer, ViT, classifier-free guidance, T5 |
| Meta AI (FAIR) | USA, Paris | Flow matching; DiT code |
| UC Berkeley | USA | DDPM, DiT |
| UT Austin | USA | Rectified flow |
| NYU | USA | DiT (co-author), stochastic interpolants, SiT |
| Stanford | USA | First diffusion model, score-based SDEs |
| OpenAI | USA | CLIP (FLUX.1 text encoder), improved U-Net diffusion |
| Mistral AI | Paris | FLUX.2 text encoder |
| Zalando Research | Berlin | Fashion-MNIST, our dataset |

**The key story:** Robin Rombach, Andreas Blattmann and Patrick Esser did their research in Björn Ommer's lab (Heidelberg, then LMU Munich), where they wrote Latent Diffusion. They moved to Stability AI to build Stable Diffusion and SD3, then founded Black Forest Labs in Freiburg in 2024 to build FLUX. This fits the professor's point that products start as university research: here the same people carried the work from the lab to the company.

## Answer to the professor's question

> Does the vision transformer simply replace the U-Net, so the text part can be cut away?

Yes. DiT (2023) is exactly that: a diffusion model whose U-Net is replaced by a ViT, conditioned only on time and a class label, with no text. SD3 and FLUX added the text stream on top (MM-DiT). Removing it takes us back to DiT, which is what we will build on Fashion-MNIST.

## Reading plan

5 steps, about 9 hours. Go in order. This complements Supreet's plan; where a paper is already on his list, only the extra parts are listed here.

1. **Latent Diffusion (~1.5 h)**
   Rombach et al. (2022). High-Resolution Image Synthesis with Latent Diffusion Models. CVPR 2022.
   Paper: https://arxiv.org/abs/2112.10752
   Read sections 1, 3 and Figure 3. Goal: understand why diffusion moved to latent space and how the U-Net was used.

2. **DDPM (~2 h)**: the baseline last year's group built on
   Ho, Jain, Abbeel (2020). Denoising Diffusion Probabilistic Models. NeurIPS 2020.
   Paper: https://arxiv.org/abs/2006.11239
   Read sections 2–3 and Algorithms 1–2. Goal: be able to explain the U-Net approach we will compare against.

3. **ViT (~1 h)**
   Dosovitskiy et al. (2021). An Image is Worth 16x16 Words. ICLR 2021.
   Paper: https://arxiv.org/abs/2010.11929
   Read section 3.1 and Figure 1. Goal: patch embedding and position embedding.

4. **Score SDE (~1.5 h)**: how diffusion and flows connect
   Song et al. (2021). Score-Based Generative Modeling through Stochastic Differential Equations. ICLR 2021.
   Paper: https://arxiv.org/abs/2011.13456
   Read section 1, section 4.3 (probability-flow ODE) and Figure 1 only.

5. **Related models (~1.5 h, skim)**
   - SiT (Ma et al., 2024), DiT trained with flow-style interpolants, the closest match to our planned model: https://arxiv.org/abs/2401.08740
   - U-ViT (Bao et al., 2023), ViT diffusion in pixel space, tested on small datasets: https://arxiv.org/abs/2209.12152
   - Fashion-MNIST (Xiao et al., 2017), our dataset: https://arxiv.org/abs/1708.07747

## For the next meeting

- [ ] The lineage diagram above, explained in 2–3 minutes
- [ ] The major players table and the Black Forest Labs story
- [ ] The answer to the professor's question (DiT as the evidence)
- [ ] Proposal: a small class-conditional DiT trained with flow matching on Fashion-MNIST, compared with last year's U-Net
- [ ] Ask for last year's U-Net report and code
