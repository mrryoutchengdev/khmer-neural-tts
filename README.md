# ប្រព័ន្ធ AI អក្សរទៅសំឡេងខ្មែរ (Khmer Neural TTS Studio)

Repo នេះមាន **២ ជម្រើសពេញលេញ** សម្រាប់អ្នក៖

## ជម្រើស 1 — បង្កើត & បង្ហាត់ **VITS ពីសូន្យ ១០០%** (`train_vits.py`, មិនប្រើ VoxPocket ឬ MMS ទេ!)

[![Open VITS From Scratch In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/mrryoutchengdev/khmer-neural-tts/blob/main/Khmer_VITS_From_Scratch_Colab.ipynb)

ស្ថាបត្យកម្ម **`khmer_neural_tts/vits/`** (Pure PyTorch, មិនបាច់ compile Cython ឬ MFA!):
- `audio_torch.py` — Linear STFT & Log-Mel Spectrogram
- `mas.py` — **Monotonic Alignment Search (MAS)** (Numba JIT + NumPy fallback)
- `modules.py` — WaveNet `WN`, Residual Coupling Flow, Relative-Position Multi-Head Attention, HiFi-GAN `ResBlock1`
- `model.py` — `TextEncoder` + `PosteriorEncoder` + `DurationPredictor` + `HiFiGANDecoder`
- `discriminator.py` — **Multi-Period + Multi-Scale Discriminator (MPD + MSD)**
- `losses.py` — LSGAN + Feature Matching + KL + Mel L1 + Duration MSE

```bash
pip install -r requirements-vits-scratch.txt -r requirements-data.txt khmer-asr
python3 prepare_real_data.py --source openslr42 --slr42-speaker khm_0308 --output-dir data/khmer_single
python3 eval_with_asr.py filter --dataset-dir data/khmer_single --output-meta data/khmer_clean/metadata.csv --max-cer 0.15
python3 -m khmer_neural_tts.dataset_tools --dataset-dir data/khmer_clean --output-dir data/prepared_vits
python3 train_vits.py --data-dir data/prepared_vits --output-dir runs/vits_khm0308 --epochs 200 --fp16 --verify-asr
python3 synthesize_vits.py --checkpoint runs/vits_khm0308/vits_latest.pt --text "សួស្តី! នេះជាម៉ូដែល VITS ផ្ទាល់ខ្លួនរបស់ខ្ញុំ។" --verify-asr
```

*(រត់លើ Google Colab T4 GPU ហើយដាក់ `--output-dir /content/drive/MyDrive/khmer_vits_khm0308` ដើម្បី save/resume ស្វ័យប្រវត្តិ!)*

---

## ជម្រើស 2 — សំឡេងខ្មែរច្បាស់ 44.1 kHz ភ្លាមៗ (`VoxPocket-TTS-Khmer`, Apache-2.0)

[![Open VoxPocket In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/mrryoutchengdev/khmer-neural-tts/blob/main/Khmer_Neural_TTS_Colab.ipynb)

ប្រើ `tts_voxpocket.py` ([`muyleanging/VoxPocket-TTS-Khmer`](https://huggingface.co/muyleanging/VoxPocket-TTS-Khmer)) រួមជាមួយ `eval_with_asr.py` ([`mrryoutchengdev/khmer-asr-small`](https://huggingface.co/mrryoutchengdev/khmer-asr-small)) ដើម្បីវាស់ **CER %**។
