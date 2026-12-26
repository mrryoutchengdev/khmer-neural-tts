# ប្រព័ន្ធបង្ហាត់ AI Neural TTS ភាសាខ្មែរពីសូន្យ

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/mrryoutchengdev/khmer-neural-tts/blob/main/Khmer_Neural_TTS_Colab.ipynb)

ប្រព័ន្ធនេះត្រូវបានសរសេរពីសូន្យទាំងស្រុង (**មិនប្រើ `edge-tts`, `gTTS`, ឬ API ខាងក្រៅទេ**) សម្រាប់រៀបចំទិន្នន័យ បំប្លែងអក្សរខ្មែរទៅជាសូរសព្ទ (**G2P**) បង្ហាត់ម៉ូដែល **FastSpeech-style Transformer** ក្នុង PyTorch និងបម្លែង Mel-Spectrogram ត្រឡប់ជាឯកសារសំឡេង `.wav` តាម **Griffin-Lim Vocoder**។

## ដំណើរការលើ Google Colab

```python
!git clone https://github.com/mrryoutchengdev/khmer-neural-tts.git
%cd khmer-neural-tts
!pip install -r requirements-train.txt
!python3 generate_demo_dataset.py --output-dir data/demo_khmer
!python3 -m khmer_neural_tts.dataset_tools --dataset-dir data/demo_khmer --output-dir data/prepared
!python3 train.py --data-dir data/prepared --preset tiny --epochs 50 --output-dir runs/demo_tiny
```

## ស្ថាបត្យកម្ម (Architecture)

```text
អត្ថបទខ្មែរ (Raw Text)
   └─> text_norm.py      (សម្អាត Unicode, បំប្លែងលេខ → ពាក្យ, លេខទោ ៗ, វណ្ណយុត្តិ)
   └─> g2p.py            (វិភាគព្យញ្ជនៈ + ជើង + ស្រៈ សំឡេង អ/អ៊ + វណ្ណយុត្តិ → Phonemes)
   └─> tokenizer.py      (បំប្លែង Phonemes ↔ Token IDs, vocab.json)
   └─> model.py          (Embedding → FFT Encoder → Duration Predictor → Length Regulator → FFT Decoder → PostNet)
   └─> audio.py          (Inverse Mel + Griffin-Lim Vocoder → .wav)
```

## ជំហានប្រើប្រាស់

### 1. សាកល្បង Khmer Normalizer, G2P & Dataset Pipeline (មិនត្រូវការ PyTorch ទេ)

```bash
cd khmer-neural-tts
python3 generate_demo_dataset.py --output-dir data/demo_khmer
python3 -m khmer_neural_tts.dataset_tools --dataset-dir data/demo_khmer --output-dir data/prepared
```

### 2. ដំឡើង PyTorch និងបង្ហាត់ម៉ូដែល

```bash
pip install -r requirements-train.txt
python3 train.py --data-dir data/prepared --preset tiny --epochs 50 --output-dir runs/demo_tiny
```

សម្រាប់ការបង្ហាត់ពិតប្រាកដលើ GPU ជាមួយទិន្នន័យសំឡេងខ្មែរ (ឧ. **OpenSLR SLR42 Khmer** ឬទិន្នន័យថតផ្ទាល់ខ្លួនទម្រង់ `metadata.csv` + `wavs/*.wav`)៖

```bash
python3 train.py --data-dir data/openslr42_prepared --preset base --epochs 200 --batch-size 16 --output-dir runs/khmer_base
```

### 3. បង្កើតសំឡេង `.wav` ពីម៉ូដែលដែលបានបង្ហាត់

```bash
python3 synthesize.py \
  --checkpoint runs/demo_tiny/best.pt \
  --text "សួស្តី! ខ្ញុំកំពុងសាកល្បងម៉ូដែល TTS ភាសាខ្មែរ។" \
  --output outputs/hello_km.wav
```

## គន្លឹះដើម្បីឱ្យសំឡេងខ្មែរច្បាស់ដូចមនុស្ស

1. **ទិន្នន័យ (Dataset)**: ប្រើសំឡេងអ្នកនិយាយតែម្នាក់ច្បាស់ៗ គ្មានសំឡេងរំខាន យ៉ាងតិច **3–10 ម៉ោង** (22,050 Hz mono PCM16)។
2. **Alignment**: ជំនួស `estimate_heuristic_durations(...)` ដោយ duration ពិតពី **Montreal Forced Aligner (MFA)**។
3. **Vocoder**: ដំឡើងពី **Griffin-Lim** ទៅ **HiFi-GAN** ឬ **BigVGAN** ដើម្បីបានគុណភាពសំឡេងស្ទូឌីយោ។
4. **Lexicon**: បន្ថែមពាក្យខ្ចី ឬពាក្យអានពិសេសចូលក្នុងឯកសារ `lexicon.json` ហើយផ្ដល់តាម `--lexicon lexicon.json`។
