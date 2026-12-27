# ប្រព័ន្ធបង្ហាត់ AI Neural TTS ភាសាខ្មែរពីសូន្យ (លីហេង & លីហួរ)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/mrryoutchengdev/khmer-neural-tts/blob/main/Khmer_Neural_TTS_Colab.ipynb)

ប្រព័ន្ធនេះត្រូវបានសរសេរពីសូន្យទាំងស្រុង (**មិនប្រើ `edge-tts`, `gTTS`, ឬ API ខាងក្រៅទេ**) ជាមួយ **Multi-Speaker FastSpeech-style Transformer** សម្រាប់បង្ហាត់សំឡេងខ្មែរ ២ រូប៖

| ID | Key | ឈ្មោះ | ភេទ | រចនាបថ (Style Guide) |
|---:|---|---|---|---|
| `0` | `lyheng` | **លីហេង** | ប្រុស (Male) | សំឡេងបុរសកក់ក្តៅ អានច្បាស់លាស់ (យកលំនាំរចនាបថចង្វាក់អានពីសំឡេងស្រីមុំ) |
| `1` | `lyhour` | **លីហួរ** | ស្រី (Female) | សំឡេងស្ត្រីភ្លឺស្រទន់ អានច្បាស់មួយៗ (យកលំនាំរចនាបថពីសំឡេងស្រីមុំ) |

## ទិន្នន័យសំឡេងខ្មែរពិត (Open-License Datasets)

`prepare_real_data.py` គាំទ្រការទាញយក និងបម្លែងទិន្នន័យសំឡេងខ្មែរពិតដោយស្វ័យប្រវត្តិ (22,050 Hz mono PCM16)៖

| Source flag | Dataset | ទំហំ / ប្រវែង | អាជ្ញាប័ណ្ណ | ភេទ / Mapping |
|---|---|---|---|---|
| `openslr42` | [OpenSLR SLR42](https://openslr.org/42/) (`km_kh_male.zip`) | ~2,906 clips (826 MiB) | CC BY-SA 4.0 | ប្រុស → `lyheng` |
| `fleurs` | [Google FLEURS `km_kh`](https://huggingface.co/datasets/google/fleurs) | ~1,654+ train clips (~7 ម៉ោង) | CC BY 4.0 | ប្រុស → `lyheng`, ស្រី → `lyhour` |
| `km_corpus` | [`seanghay/km-speech-corpus`](https://huggingface.co/datasets/seanghay/km-speech-corpus) | ~14,838 clips (~10.4 ម៉ោង) | CC BY 4.0 | Khmer speech corpus |
| `both` | OpenSLR SLR42 + FLEURS `km_kh` | បញ្ចូលគ្នា | CC BY-SA 4.0 / CC BY 4.0 | `lyheng` (ប្រុស) + `lyhour` (ស្រី) |

> **ចំណាំ**: អ្នកក៏អាចប្រើទិន្នន័យថតផ្ទាល់ខ្លួន និង `rinabuoy/khm-asr-open` (~8.7 ម៉ោង) ដោយរៀបចំជា `metadata.csv` (`utt_id|speaker|raw_text`) + `wavs/*.wav`។

## ដំណើរការលើ Google Colab (GPU)

```python
!git clone https://github.com/mrryoutchengdev/khmer-neural-tts.git
%cd khmer-neural-tts
!git pull origin main
!pip install -q -r requirements-train.txt -r requirements-data.txt

# ទាញយកទិន្នន័យសំឡេងខ្មែរពិត (OpenSLR SLR42 + Google FLEURS km_kh)
!python3 prepare_real_data.py --source both --output-dir data/khmer_real
!python3 -m khmer_neural_tts.dataset_tools --dataset-dir data/khmer_real --output-dir data/prepared_real

# បង្ហាត់ម៉ូដែលលើ GPU
!python3 train.py --data-dir data/prepared_real --preset base --epochs 150 --batch-size 16 --output-dir runs/lyheng_lyhour_real

# បង្កើតសំឡេងលីហេង (ប្រុស), លីហួរ (ស្រី) និងសន្ទនា
!python3 synthesize.py --checkpoint runs/lyheng_lyhour_real/best.pt --speaker lyheng --text "សួស្តី! ខ្ញុំឈ្មោះលីហេង។" --output outputs/lyheng.wav
!python3 synthesize.py --checkpoint runs/lyheng_lyhour_real/best.pt --speaker lyhour --text "ចាស សួស្តី! ខ្ញុំឈ្មោះលីហួរ។" --output outputs/lyhour.wav
!python3 synthesize.py --checkpoint runs/lyheng_lyhour_real/best.pt --dialogue dialogue_sample.txt --output outputs/dialogue.wav
```

*(បើចង់សាកល្បងលឿនលើទិន្នន័យ demo ដំបូង សូមរត់ `generate_demo_dataset.py` ហើយប្រើ `--preset tiny`)*។

## ស្ថាបត្យកម្ម (Architecture)

```text
អត្ថបទខ្មែរ (Raw Text)
   └─> text_norm.py      (សម្អាត Unicode, បំប្លែងលេខ → ពាក្យ, លេខទោ ៗ, វណ្ណយុត្តិ)
   └─> g2p.py            (ព្យញ្ជនៈ + ជើង + ស្រៈ សំឡេង អ/អ៊ + វណ្ណយុត្តិ → Phonemes)
   └─> tokenizer.py      (Phonemes ↔ Token IDs, vocab.json)
   └─> model.py          (Embedding → FFT Encoder + Speaker Embedding [លីហេង/លីហួរ]
                          → Duration Predictor → Length Regulator → FFT Decoder → PostNet)
   └─> audio.py          (Inverse Mel + Griffin-Lim Vocoder → .wav)
```

## គន្លឹះដើម្បីឱ្យសំឡេងច្បាស់ដូចមនុស្ស

1. **Multi-speaker vs Single-speaker**: បើចង់បានសំឡេងប្រុសលីហេងច្បាស់បំផុតពី OpenSLR42 អាចដាក់ `--slr42-speaker khm_0308` ដើម្បីរក្សាតែអ្នកអានម្នាក់។
2. **Alignment**: ជំនួស `estimate_heuristic_durations(...)` ដោយ duration ពិតពី **Montreal Forced Aligner (MFA)**។
3. **Vocoder**: ដំឡើងពី **Griffin-Lim** ទៅ **HiFi-GAN** ឬ **BigVGAN** ដើម្បីបានគុណភាពស្ទូឌីយោ។
4. **Lexicon**: បន្ថែមពាក្យអានពិសេសក្នុង `lexicon.json` ហើយផ្ដល់តាម `--lexicon lexicon.json`។
