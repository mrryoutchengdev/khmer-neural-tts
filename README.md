# ប្រព័ន្ធ AI Neural TTS ភាសាខ្មែរ (លីហេង & លីហួរ)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/mrryoutchengdev/khmer-neural-tts/blob/main/Khmer_Neural_TTS_Colab.ipynb)

## 1. បង្កើតសំឡេងខ្មែរច្បាស់ភ្លាមៗ (ណែនាំ!) — `tts_mms_vits.py`

ប្រើ **VITS + HiFi-GAN (`facebook/mms-tts-khm`, CC BY-NC 4.0)** ភ្ជាប់ជាមួយ **Khmer Text Normalizer របស់យើង (`text_norm.py`)** ដើម្បីអានលេខខ្មែរ/អារ៉ាប់ រូបិយប័ណ្ណ (`៛`, `$`), `%`, អក្សរកាត់ (`ភ.ព.`, `គ.ម.`) និង `ៗ` បានច្បាស់ ដោយគ្មានសំឡេងរហ៊ឹម/ងឿងៗ៖

```python
!git clone https://github.com/mrryoutchengdev/khmer-neural-tts.git
%cd khmer-neural-tts
!git pull origin main
!pip install -q -r requirements-vits.txt

# សំឡេងខ្មែរច្បាស់ (default VITS)
!python3 tts_mms_vits.py --speaker default --text "សួស្តី! តម្លៃ ២៥,០០០ ៛ ឬ $6.25។" --output outputs/khmer_clear.wav

# លីហេង (ប្រុស) & លីហួរ (ស្រី) & សន្ទនា
!python3 tts_mms_vits.py --speaker lyheng --text "សួស្តី! ខ្ញុំឈ្មោះលីហេង។" --output outputs/lyheng.wav
!python3 tts_mms_vits.py --speaker lyhour --text "ចាស សួស្តី! ខ្ញុំឈ្មោះលីហួរ។" --output outputs/lyhour.wav
!python3 tts_mms_vits.py --dialogue dialogue_sample.txt --output outputs/dialogue.wav
```

## 2. ហេតុអ្វីម៉ូដែល FastSpeech ពីសូន្យ (`train.py`) ឮតែ «ងឿងៗ»?

1. `data/demo_khmer` គឺជាសំឡេង **sine-wave សិប្បនិម្មិត** មិនមែនសំឡេងមនុស្សទេ។
2. `train.py` ប្រើ **uniform heuristic alignment** (`estimate_heuristic_durations`) ជំនួសឱ្យ forced alignment (MFA)។
3. **Griffin-Lim vocoder** បង្កើតសំឡេងរហ៊ឹម/លោហៈ មិនច្បាស់ដូច **HiFi-GAN**។
4. ការលាយអ្នកអានច្រើននាក់ក្នុង `speaker_id` តែមួយធ្វើឱ្យសំឡេងព្រាល។

ដើម្បីបង្ហាត់សំឡេង **លីហេង (ប្រុស)** ឬ **លីហួរ (ស្រី)** ឱ្យច្បាស់ដូចមនុស្សពិត៖
- ប្រើទិន្នន័យ **អ្នកអានតែម្នាក់** (ឧ. `python3 prepare_real_data.py --source openslr42 --slr42-speaker khm_0308`) ឬសំឡេងថតផ្ទាល់ខ្លួន។
- Fine-tune `facebook/mms-tts-khm` តាម [`ylacombe/finetune-hf-vits`](https://github.com/ylacombe/finetune-hf-vits) (~80–150+ clips ស្អាតៗ, ~20 នាទីលើ T4 GPU) រួចដាក់ path ម៉ូដែលនោះក្នុង `tts_mms_vits.py --model <path>`។

## 3. ទិន្នន័យសំឡេងខ្មែរពិត (Open-License Datasets)

| `--source` | Dataset | ប្រវែង | អាជ្ញាប័ណ្ណ |
|---|---|---|---|
| `openslr42` | [OpenSLR SLR42](https://openslr.org/42/) (`km_kh_male.zip`) | ~2,906 clips (826 MiB) | CC BY-SA 4.0 |
| `fleurs` | [Google FLEURS `km_kh`](https://huggingface.co/datasets/google/fleurs) | ~1,654+ clips (~7 ម៉ោង) | CC BY 4.0 |
| `km_corpus` | [`seanghay/km-speech-corpus`](https://huggingface.co/datasets/seanghay/km-speech-corpus) | ~14,838 clips (~10.4 ម៉ោង) | CC BY 4.0 |

## 4. ផ្នែកបង្ហាត់ពីសូន្យ (Experimental / Educational)

- `khmer_neural_tts/text_norm.py` — Khmer text normalizer (numbers, currency, abbreviations, `ៗ`)
- `khmer_neural_tts/g2p.py` — Rule-based Khmer Grapheme-to-Phoneme (Series 1/2, coeng, diacritics)
- `khmer_neural_tts/model.py` — Multi-speaker FastSpeech-style PyTorch model
- `train.py` & `synthesize.py` — Training/inference loop (ត្រូវការ MFA alignment + HiFi-GAN ដើម្បីឱ្យច្បាស់)
