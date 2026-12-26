# ប្រព័ន្ធបង្ហាត់ AI Neural TTS ភាសាខ្មែរពីសូន្យ (លីហេង & លីហួរ)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/mrryoutchengdev/khmer-neural-tts/blob/main/Khmer_Neural_TTS_Colab.ipynb)

ប្រព័ន្ធនេះត្រូវបានសរសេរពីសូន្យទាំងស្រុង (**មិនប្រើ `edge-tts`, `gTTS`, ឬ API ខាងក្រៅទេ**) ជាមួយ **Multi-Speaker FastSpeech-style Transformer** សម្រាប់បង្ហាត់សំឡេងខ្មែរ ២ រូប៖

| ID | Key | ឈ្មោះ | ភេទ | រចនាបថ (Style Guide) |
|---:|---|---|---|---|
| `0` | `lyheng` | **លីហេង** | ប្រុស (Male) | សំឡេងបុរសកក់ក្តៅ អានច្បាស់លាស់ (យកលំនាំរចនាបថចង្វាក់អានពីសំឡេងស្រីមុំ) |
| `1` | `lyhour` | **លីហួរ** | ស្រី (Female) | សំឡេងស្ត្រីភ្លឺស្រទន់ អានច្បាស់មួយៗ (យកលំនាំរចនាបថពីសំឡេងស្រីមុំ) |

> **ចំណាំសំខាន់**: ប្រព័ន្ធនេះមិនចម្លង ឬប្រើទម្ងន់ម៉ូដែលពាណិជ្ជកម្មរបស់ស្រីមុំទេ។ ដើម្បីឱ្យ **លីហេង** និង **លីហួរ** និយាយដូចមនុស្សពិត សូមថតទិន្នន័យសំឡេងខ្មែរពិតរបស់អ្នកអានប្រុសម្នាក់ និងស្រីម្នាក់ (ប្រហែល 1–5 ម៉ោងក្នុងម្នាក់) ដោយយកចង្វាក់អានច្បាស់ៗជាគំរូ។

## ដំណើរការលើ Google Colab

```python
!git clone https://github.com/mrryoutchengdev/khmer-neural-tts.git
%cd khmer-neural-tts
!pip install -q -r requirements-train.txt
!python3 generate_demo_dataset.py --output-dir data/demo_khmer
!python3 -m khmer_neural_tts.dataset_tools --dataset-dir data/demo_khmer --output-dir data/prepared
!python3 train.py --data-dir data/prepared --preset tiny --epochs 50 --output-dir runs/lyheng_lyhour
!python3 synthesize.py --checkpoint runs/lyheng_lyhour/best.pt --speaker lyheng --text "សួស្តី! ខ្ញុំឈ្មោះលីហេង។" --output outputs/lyheng.wav
!python3 synthesize.py --checkpoint runs/lyheng_lyhour/best.pt --speaker lyhour --text "ចាស សួស្តី! ខ្ញុំឈ្មោះលីហួរ។" --output outputs/lyhour.wav
```

បើអ្នកបាន `git clone` រួចហើយ សូមរត់ `!git pull origin main` ដើម្បីទាញយកការអាប់ដេតម៉ូដែលលីហេង & លីហួរ។

## ទម្រង់ Dataset សម្រាប់សំឡេងពិត (`metadata.csv`)

```text
lyheng_0001|lyheng|សួស្តី! សូមស្វាគមន៍មកកាន់ប្រទេសកម្ពុជា។
lyhour_0001|lyhour|ចាស សួស្តី! ថ្ងៃនេះអាកាសធាតុល្អណាស់។
```

ដាក់ឯកសារ `.wav` (22,050 Hz, mono, PCM16) ក្នុងថត `wavs/` ហើយរត់៖

```bash
python3 -m khmer_neural_tts.dataset_tools --dataset-dir data/my_voices --output-dir data/prepared_real
python3 train.py --data-dir data/prepared_real --preset base --epochs 200 --batch-size 16 --output-dir runs/lyheng_lyhour_base
```

## សំយោគសន្ទនារវាងលីហេង & លីហួរ

```bash
python3 synthesize.py \
  --checkpoint runs/lyheng_lyhour/best.pt \
  --dialogue dialogue_sample.txt \
  --output outputs/dialogue.wav
```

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

1. **ទិន្នន័យ (Dataset)**: ថតសំឡេងអ្នកអានលីហេង (ប្រុស) និងលីហួរ (ស្រី) ក្នុងបន្ទប់ស្ងាត់ គ្មានសំឡេងរំខាន យ៉ាងតិច **3–5 ម៉ោងក្នុងម្នាក់**។
2. **Alignment**: ជំនួស `estimate_heuristic_durations(...)` ដោយ duration ពិតពី **Montreal Forced Aligner (MFA)**។
3. **Vocoder**: ដំឡើងពី **Griffin-Lim** ទៅ **HiFi-GAN** ឬ **BigVGAN**។
4. **Lexicon**: បន្ថែមពាក្យអានពិសេសក្នុង `lexicon.json` ហើយផ្ដល់តាម `--lexicon lexicon.json`។
