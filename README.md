<h1 align="center">Speech-based Person Retrieval</h1>

<p align="center">
  <a href="https://arxiv.org/abs/2611.35952"><b>Paper</b></a> ·
  <a href="https://github.com/Flame-Chasers/Speech-Based-Person-Retrieval"><b>Code</b></a> ·
  <a href="https://huggingface.co/datasets/YangLi20041203/Speech-PEDES"><b>Speech-PEDES Dataset</b></a> ·
  <a href="https://huggingface.co/YangLi20041203/Pro-SPA"><b>Checkpoints</b></a>
</p>

This is the official implementation of the paper [[Speech-based Person Retrieval](https://arxiv.org/abs/2611.35952)].
**We introduce Speech-based Person Retrieval (SPR), which retrieves target pedestrians directly from spoken descriptions, build Speech-PEDES, the first large-scale SPR benchmark, and propose Pro-SPA (Progressive Speech-Person Alignment), a simple and reproducible baseline that matches speech to pedestrian images without any intermediate transcription.**

## Highlights

- **Speech-based Person Retrieval (SPR).** Retrieve target pedestrians directly from spoken descriptions without intermediate ASR transcription.
- **Speech-PEDES.** 74,282 spoken descriptions of 37,128 images (12,003 identities) from 912 speakers across 13 countries/regions.
- **Pro-SPA.** Progressive Speech-Person Alignment via global speaker-invariant adaptation (ISA), fine-grained segment alignment (LSSA), and dual-granularity score calibration (DGSC).

<p align="center">
  <img src="figs/framework.png" alt="Overview of Pro-SPA" width="100%">
</p>

## Updates

- **[2026-12-14]** Speech-PEDES audio files and Pro-SPA checkpoints released on Hugging Face ([dataset](https://huggingface.co/datasets/YangLi20041203/Speech-PEDES), [checkpoints](https://huggingface.co/YangLi20041203/Pro-SPA)).
- **[2026-12-06]** Code and Speech-PEDES released. Audio files and checkpoints coming soon on Hugging Face.
- **[2026-11-26]** Paper released on [arXiv](https://arxiv.org/abs/2611.35952).

## Setup

Experiments are run on NVIDIA A40 GPUs with Python 3.10.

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

Download our checkpoints from [Hugging Face](https://huggingface.co/YangLi20041203/Pro-SPA) to `checkpoints/`: `checkpoints/isa/` is the ISA adapter (LoRA + global head on WAVE-7B) and `checkpoints/lssa.safetensors` holds the LSSA weights.

```bash
hf download YangLi20041203/Pro-SPA --local-dir checkpoints
```

## Dataset Preparation

1. **CUHK-PEDES images.** Request [CUHK-PEDES](https://github.com/ShuangLI59/Person-Search-with-Natural-Language-Description). Please request CUHK-PEDES from its authors and place `imgs/` under `dataset_root/CUHK-PEDES/`.
2. **Speech-PEDES.** Download the audio archives (~41 GB) from [Hugging Face](https://huggingface.co/datasets/YangLi20041203/Speech-PEDES) and extract them into `dataset_root/` (members are prefixed with `Speech-PEDES/audio/`). `train.json` and `test.json` are also in [`annotations/`](annotations/) of this repository.

```bash
hf download YangLi20041203/Speech-PEDES --repo-type dataset --local-dir Speech-PEDES-hf
(cd Speech-PEDES-hf && sha256sum -c SHA256SUMS)   # optional integrity check
mkdir -p dataset_root
for f in Speech-PEDES-hf/*.tar; do tar -xf "$f" -C dataset_root; done
cp Speech-PEDES-hf/*.json dataset_root/Speech-PEDES/
```

The final layout:

```
dataset_root/
├── CUHK-PEDES/
│   └── imgs/
└── Speech-PEDES/
    ├── train.json          
    ├── test.json           
    └── audio/
        ├── train/          
        └── test/
```

<details>
<summary>Annotation format & evaluation protocol</summary>

Each entry pairs one spoken description with one CUHK-PEDES image:

```json
{"query_id": "test:568126", "split": "test", "pid": 12004, "audio_path": "audio/test/568126.wav", "image_path": "train_query/p8848_s17661.jpg"}
```

At test time, the gallery consists of all distinct images in `test.json`, and a retrieval is correct if its `pid` matches the query.

</details>


## Training and Evaluation

### 1. Configure paths

Configure paths (and hyperparameters) in [`configs/pro_spa.yaml`](configs/pro_spa.yaml):

```yaml
paths:
  dataset_root: /path/to/dataset_root
  base_model: checkpoints/WAVE-7B
  isa_checkpoint: checkpoints/isa                 
  lssa_checkpoint: checkpoints/lssa.safetensors   
  feature_dir: output/features
  output_dir: output
```
Adjust `CUDA_VISIBLE_DEVICES` and `--nproc_per_node` in `shell/` to match your GPUs, then run:

```bash
# 1. Stage 1 — Train ISA
bash shell/train_isa.sh

# 2. Extract frozen ISA features & Top-200 candidates
bash shell/extract_features.sh

# 3. Stage 2 — Train LSSA
bash shell/train_lssa.sh

# 4. Evaluate ISA, LSSA, and Pro-SPA (DGSC); saves Top-10 predictions to output/eval/
bash shell/eval.sh
```

> **Eval only:** To evaluate released checkpoints directly, place them in `checkpoints/` and run **steps 2 and 4** only.


## Main Results

Results (%) on the Speech-PEDES test set (all baselines reproduced from official code/checkpoints; see the paper for full backbone details):

| Method | R@1 | R@5 | R@10 | mAP |
|:---|:---:|:---:|:---:|:---:|
| ***General speech-image retrieval*** | | | | |
| FaST-VGS<sub>CO</sub> (TASLP 22) | 31.09 | 55.39 | 65.95 | 29.99 |
| FaST-VGS<sub>CTF</sub> (TASLP 22) | 33.89 | 58.22 | 68.37 | 32.03 |
| Parallel SpeechCLIP (SLT 22) | 12.49 | 27.32 | 36.06 | 12.57 |
| Hybrid SpeechCLIP+ (ICASSPW 24) | 12.36 | 27.91 | 37.23 | 12.69 |
| ***ASR + text-based person retrieval (two-stage)*** | | | | |
| IRRA (CVPR 23) | 56.68 | 76.48 | 83.09 | 52.18 |
| TBPS-CLIP (AAAI 24) | 57.26 | 75.60 | 81.94 | 51.75 |
| RDE (CVPR 24) | 61.61 | 79.99 | 85.66 | 55.07 |
| DM-Adapter (AAAI 25) | 57.00 | 75.96 | 83.01 | 51.84 |
| HCA (MM 25) | 59.67 | 78.15 | 84.37 | 54.83 |
| GA-DMS (EMNLP 25) | 60.92 | 79.27 | 84.86 | 55.02 |
| MRA (PR 26) | 61.24 | 79.00 | 85.32 | 55.13 |
| CECA (CVPR 26) | 57.98 | 76.59 | 83.27 | 52.11 |
| OMRE (TIFS 26) | 58.63 | 77.76 | 84.10 | 52.69 |
| ***Direct speech-based person retrieval*** | | | | |
| **Pro-SPA (Ours)** | **63.42** | **81.90** | **88.37** | **55.21** |

## Demos

Click any preview below to play the video.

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

<details>
<summary>Video chapters</summary>

| Stage | Chapters |
|---|---|
| **Overview** | `0:00` Intro · `0:07` Method overview · `0:34` Spoken query |
| **① ISA** | `0:53` Global score · `1:10` Global ranking |
| **② LSSA** | `1:39` Last-layer tokens · `1:50` Pool & project · `2:09` MSA + BMCA · `2:39` BCA · `3:21` Local score · `3:38` Attribute check |
| **③ DGSC** | `4:00` Z-score & fusion · `4:22` Re-ranking · `4:41` Final result |

</details>

## Citation
```bibtex
@article{ji2026speech,
  title={Speech-based Person Retrieval},
  author={Ji, Yucheng and Li, Yang and Tang, Yueqiao and Bai, Yang and Zhou, Xinyu and Ye, Mang and Cao, Min},
  journal={arXiv preprint arXiv:2611.35952},
  year={2026}
}
```
## Acknowledgements & License
- Built upon [WAVE](https://github.com/TCL606/WAVE) ([`models/wave/`](models/wave/), Apache-2.0, see [`third_party_licenses/`](third_party_licenses/)) and [CUHK-PEDES](https://github.com/ShuangLI59/Person-Search-with-Natural-Language-Description) images (subject to CUHK-PEDES terms).
- **Code:** [MIT License](LICENSE). **Speech-PEDES audio & annotations:** [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/) (non-commercial research only).
