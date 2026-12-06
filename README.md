# Speech-based Person Retrieval

<p align="center">
  <b><a href="https://arxiv.org/abs/2611.35952">Paper</a></b> ·
  <b><a href="https://github.com/Flame-Chasers/Speech-Based-Person-Retrieval">Code</a></b> ·
  <b>Speech-PEDES Dataset</b> (coming soon) ·
  <b>Checkpoints</b> (coming soon)
</p>

This is the official PyTorch implementation of the paper [[Speech-based Person Retrieval](https://arxiv.org/abs/2611.35952)].
**We introduce Speech-based Person Retrieval (SPR), which retrieves target pedestrians directly from spoken descriptions, build Speech-PEDES, the first large-scale SPR benchmark, and propose Pro-SPA (Progressive Speech-Person Alignment), a simple and reproducible baseline that matches speech to pedestrian images without any intermediate transcription.**

## Highlights

- **Speech-based Person Retrieval (SPR).** A new task that searches for a person in an image gallery with a spoken description, the most natural query in many real deployments, where clean text or a query image is hard to get.
- **Speech-PEDES.** 74,282 spoken descriptions of 37,128 pedestrian images covering 12,003 identities, spoken by 912 speakers from 13 countries and regions, built with strict quality control.
- **Pro-SPA.** Three progressive components: **ISA** (Identity-aware Speech Adaptation) learns speaker-invariant global semantics from speech; **LSSA** (Local Speech-Segment Alignment) links fine-grained appearance cues to speech segments without explicit word-level segmentation; **DGSC** (Dual-Granularity Score Calibration) calibrates and fuses the global and local scores to refine the ranking.

<p align="center">
  <img src="figs/framework.png" alt="Overview of Pro-SPA" width="100%">
</p>

## Updates

- **[2026-12-06]** Code and Speech-PEDES annotations are released. The speech data and checkpoints will be released on Hugging Face soon.
- **[2026-11-26]** The paper is available on [arXiv](https://arxiv.org/abs/2611.35952).

## Setup

Our experiments were run on NVIDIA A40 GPUs (ISA training: 8 GPUs, LSSA training: 2 GPUs, feature extraction and evaluation: 1 GPU). Python 3.10 is recommended.

```bash
git clone https://github.com/Flame-Chasers/Speech-Based-Person-Retrieval.git
cd Speech-Based-Person-Retrieval
conda create -n prospa -y python=3.10
conda activate prospa
pip install torch==2.6.0 torchaudio==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt
pip install flash-attn==2.7.4.post1 --no-build-isolation
```

Download the WAVE-7B backbone:

```bash
hf download tsinghua-ee/WAVE-7B --local-dir checkpoints/WAVE-7B
```

Our checkpoints (coming soon on Hugging Face) go to `checkpoints/`: `checkpoints/isa/` is the ISA adapter (LoRA + global head on WAVE-7B) and `checkpoints/lssa.safetensors` holds the LSSA weights.

## Dataset Preparation

1. **CUHK-PEDES images.** Speech-PEDES describes the images of [CUHK-PEDES](https://github.com/ShuangLI59/Person-Search-with-Natural-Language-Description), which we cannot redistribute. Please request CUHK-PEDES from its authors and put its `imgs/` folder under `dataset_root/CUHK-PEDES/`.
2. **Speech-PEDES.** The annotations are in [`annotations/`](annotations/) of this repository; copy `train.json` and `test.json` to `dataset_root/Speech-PEDES/`. The speech files will be released on Hugging Face soon (as tar archives that extract to `dataset_root/Speech-PEDES/audio/`). The final layout:

```
dataset_root/
├── CUHK-PEDES/
│   └── imgs/                 # official CUHK-PEDES images
└── Speech-PEDES/
    ├── train.json            # 68,126 queries, 34,054 images, 11,003 identities
    ├── test.json             #  6,156 queries,  3,074 images,  1,000 identities
    └── audio/
        ├── train/            # <id>.wav, mono 16 kHz
        └── test/
```

Every entry is one spoken description paired with one image (`image_path` follows CUHK-PEDES's own `file_path`):

```json
{"query_id": "test:568126", "split": "test", "pid": 12004, "audio_path": "audio/test/568126.wav", "image_path": "train_query/p8848_s17661.jpg"}
```

At test time the gallery is the set of distinct images in `test.json`, and a retrieved image is correct when it shows the query's identity (`pid`).

## Training and Evaluation

### 1. Configure paths

Set the paths in [`configs/pro_spa.yaml`](configs/pro_spa.yaml); all hyperparameters are in the same file.

```yaml
paths:
  dataset_root: /path/to/dataset_root          # contains CUHK-PEDES/ and Speech-PEDES/
  base_model: checkpoints/WAVE-7B
  isa_checkpoint: checkpoints/isa              # or output/isa/checkpoint-XXXX
  lssa_checkpoint: checkpoints/lssa.safetensors  # or output/lssa/epoch_XX.pt
  feature_dir: output/features
  output_dir: output
```

To evaluate the released checkpoints, run steps 3 and 5 only.

### 2. Train ISA (stage 1)

```bash
bash shell/train_isa.sh
```

LoRA (rank 128) on the q/k/v projections of all LLM layers of WAVE-7B plus the global head, trained with the identity-aware contrastive loss on 8 GPUs × 4 speech-image pairs. The released adapter is the end of epoch 4 (`checkpoint-4256`).

### 3. Extract ISA features

```bash
bash shell/extract_features.sh
```

With the frozen ISA model, this writes the global embeddings, the 32 pooled speech tokens and the 64 image tokens (224×224 input) of every query and gallery image, and the ISA Top-200 candidates of every query (about 35 GB in `feature_dir`). LSSA training and evaluation only read these features.

### 4. Train LSSA (stage 2)

```bash
bash shell/train_lssa.sh
```

2 GPUs × 64 queries; every query is contrasted with the in-batch gallery and 128 hard negatives mined from its ISA Top-200. The released weights are epoch 8.

### 5. Evaluate

```bash
bash shell/eval.sh
```

ISA ranks the whole gallery, LSSA re-scores the ISA Top-150, and DGSC fuses both scores. The script prints R@1/5/10 and mAP of ISA alone, LSSA alone and Pro-SPA, and saves the Top-10 of every query to `output/eval/`.

Before running the scripts, adjust `CUDA_VISIBLE_DEVICES` and `--nproc_per_node` in `shell/` to your machine.

## Main Results

Results (%) on the Speech-PEDES test set. All baselines are reproduced with their public code or checkpoints.

| Method | Ref. | Visual Encoder | Audio / Text Encoder | R@1 | R@5 | R@10 | mAP | Checkpoint |
|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| ***General speech-image retrieval*** | | | | | | | | |
| FaST-VGS<sub>CO</sub> | TASLP 22 | RN101 | wav2vec 2.0 | 31.09 | 55.39 | 65.95 | 29.99 | / |
| FaST-VGS<sub>CTF</sub> | TASLP 22 | RN101 | wav2vec 2.0 | 33.89 | 58.22 | 68.37 | 32.03 | / |
| Parallel SpeechCLIP | SLT 22 | CLIP-ViT | HuBERT | 12.49 | 27.32 | 36.06 | 12.57 | / |
| Hybrid SpeechCLIP+ | ICASSPW 24 | CLIP-ViT | HuBERT | 12.36 | 27.91 | 37.23 | 12.69 | / |
| ***ASR + text-based person retrieval (two-stage)*** | | | | | | | | |
| IRRA | CVPR 23 | CLIP-ViT | Whisper + CLIP-Text | 56.68 | 76.48 | 83.09 | 52.18 | / |
| TBPS-CLIP | AAAI 24 | CLIP-ViT | Whisper + CLIP-Text | 57.26 | 75.60 | 81.94 | 51.75 | / |
| RDE | CVPR 24 | CLIP-ViT | Whisper + CLIP-Text | 61.61 | 79.99 | 85.66 | 55.07 | / |
| DM-Adapter | AAAI 25 | CLIP-ViT | Whisper + CLIP-Text | 57.00 | 75.96 | 83.01 | 51.84 | / |
| HCA | MM 25 | CLIP-ViT | Whisper + CLIP-Text | 59.67 | 78.15 | 84.37 | 54.83 | / |
| GA-DMS | EMNLP 25 | CLIP-ViT | Whisper + CLIP-Text | 60.92 | 79.27 | 84.86 | 55.02 | / |
| MRA | PR 26 | Swin-B | Whisper + BERT | 61.24 | 79.00 | 85.32 | 55.13 | / |
| CECA | CVPR 26 | CLIP-ViT | Whisper + CLIP-Text | 57.98 | 76.59 | 83.27 | 52.11 | / |
| OMRE | TIFS 26 | CLIP-ViT | Whisper + CLIP-Text | 58.63 | 77.76 | 84.10 | 52.69 | / |
| ***Direct speech-based person retrieval*** | | | | | | | | |
| **Pro-SPA (Ours)** | – | ViT | WAVE | **63.42** | **81.90** | **88.37** | **55.21** | Coming soon |

## Demo

Click a preview to play the video.

### Speech-PEDES samples

Speech-image pairs of Speech-PEDES, each spoken query shown with its reference text.

| Human-recorded samples (0:43) | TTS-generated samples (0:48) |
|:---:|:---:|
| [![Human-recorded samples](assets/previews/gallery-human.jpg)](assets/videos/Speech-PEDES_Human.mp4) | [![TTS-generated samples](assets/previews/gallery-tts.jpg)](assets/videos/Speech-PEDES_TTS.mp4) |

### Retrieval results

Five spoken queries retrieved by Pro-SPA: the ISA global ranking, the LSSA local scores and the DGSC re-ranking. Green ✓ and red ✗ mark images of the queried person and of other people.

| Case | Spoken query (reference text) | Video |
|:---:|:---|:---:|
| 1 | *The man wears a blue and pink t shirt blue jean shorts with brown sandals he carries a green back pack.* | [![Case 1](assets/previews/case-1.jpg)](assets/videos/retrieval_result_case1.mp4) |
| 2 | *The female is wearing a black outfit and boots and she has a afro hairstyle.* | [![Case 2](assets/previews/case-2.jpg)](assets/videos/retrieval_result_case2.mp4) |
| 3 | *The woman is wearing a thigh-level black coat and tall black high heels on her feet.* | [![Case 3](assets/previews/case-3.jpg)](assets/videos/retrieval_result_case3.mp4) |
| 4 | *The woman has long, dark, straight hair, and is wearing a blue/gray sweater and a long white skirt. She carries a megaphone.* | [![Case 4](assets/previews/case-4.jpg)](assets/videos/retrieval_result_case4.mp4) |
| 5 | *A man looks down at his lifted hands and wears a white dinner jacket over a white shirt and over black trousers with part of a black bow tie revealed at the neck while he leans with legs apart.* | [![Case 5](assets/previews/case-5.jpg)](assets/videos/retrieval_result_case5.mp4) |

### Step-by-step walkthrough

How Pro-SPA processes one spoken query (4:49):

[![Retrieval walkthrough](assets/previews/walkthrough.jpg)](assets/videos/Retrieval_Walkthrough.mp4)

| Stage | Chapters |
|---|---|
| **Overview** | `0:00` Intro · `0:07` Method overview · `0:34` Spoken query |
| **① ISA** | `0:53` Global score · `1:10` Global ranking |
| **② LSSA** | `1:39` Last-layer tokens · `1:50` Pool & project · `2:09` MSA + BMCA · `2:39` BCA · `3:21` Local score · `3:38` Attribute check |
| **③ DGSC** | `4:00` Z-score & fusion · `4:22` Re-ranking · `4:41` Final result |

## Citation

If you find this work useful, please cite:

```bibtex
@article{ji2026speech,
  title={Speech-based Person Retrieval},
  author={Ji, Yucheng and Li, Yang and Tang, Yueqiao and Bai, Yang and Zhou, Xinyu and Ye, Mang and Cao, Min},
  journal={arXiv preprint arXiv:2611.35952},
  year={2026}
}
```

## Acknowledgements

Pro-SPA is built on [WAVE](https://github.com/TCL606/WAVE); the files in [`models/wave/`](models/wave/) come from WAVE. The images of Speech-PEDES are from [CUHK-PEDES](https://github.com/ShuangLI59/Person-Search-with-Natural-Language-Description). We thank the authors for releasing their code, models and data.

## License

- Code: [MIT](LICENSE). The files in `models/wave/` are under the Apache License 2.0 of WAVE (see [`third_party_licenses/`](third_party_licenses/)).
- Speech-PEDES speech recordings and annotations: [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/), for non-commercial research only. The CUHK-PEDES images remain under the CUHK-PEDES terms.
