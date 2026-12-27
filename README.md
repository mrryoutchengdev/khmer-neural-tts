# ប្រព័ន្ធ AI អក្សរទៅសំឡេងខ្មែរ (Khmer Neural TTS Studio — 8 Voices)

## គ្រួសារសំឡេងទាំង ៨ (`speakers.json`)

យកលំនាំរចនាបថអានច្បាស់លាស់ ទន់ភ្លន់ ពីសំឡេងស្រីមុំ (មិនចម្លងទម្ងន់ម៉ូដែលពាណិជ្ជកម្ម)៖

| ID | Key | ឈ្មោះ | ភេទ | លក្ខណៈសំឡេង |
|---:|---|---|---|---|
| 0 | `lyheng` | **លីហេង** | ប្រុស | កក់ក្តៅ ច្បាស់លាស់ (សំឡេងប្រុសគោល) |
| 1 | `lyhour` | **លីហួរ** | ស្រី | ភ្លឺស្រទន់ អានច្បាស់មួយៗ (សំឡេងស្រីគោល) |
| 2 | `lyheng_deep` | **លីហេង-ធ្ងន់** | ប្រុស | សំឡេងធ្ងន់ មាំទាំ (ព័ត៌មាន/ឯកសារ/រឿង) |
| 3 | `lyheng_elder` | **លីហេង-ចាស់** | ប្រុស | វ័យចំណាស់ ទន់ភ្លន់ យឺតៗ |
| 4 | `lyheng_young` | **លីហេង-ថ្មី** | ប្រុស | វ័យក្មេង ស្វាហាប់ រួសរាយ |
| 5 | `lyhour_mature` | **លីហួរ-ចាស់** | ស្រី | វ័យចំណាស់/ចាស់ទុំ ស្រទន់ ថ្លៃថ្នូរ |
| 6 | `lyhour_soft` | **លីហួរ-ស្រទន់** | ស្រី | ខ្ពស់ស្រាល ផ្អែមល្ហែម |
| 7 | `lyhour_news` | **លីហួរ-ព័ត៌មាន** | ស្រី | ច្បាស់ម៉ត់ចត់ អានព័ត៌មាន |

## 1. បង្ហាត់ AFK **VITS ផ្ទាល់ខ្លួន** (Auto-Resume, Dashboard & Auto-Export)

[![Open AFK VITS Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/mrryoutchengdev/khmer-neural-tts/blob/main/Khmer_VITS_From_Scratch_Colab.ipynb)

```bash
# 1) បង្កើត Multi-Voice Dataset (Apache-2.0 VoxPocket teacher + khmer-asr-small filter)
python3 generate_voice_pack.py --corpus corpus_khmer.txt --voices all --output-dir data/voice_pack --verify-asr --max-cer 0.14
python3 -m khmer_neural_tts.dataset_tools --dataset-dir data/voice_pack --output-dir data/prepared_vits

# 2) រត់ AFK Trainer (ឬ ./run_afk.sh លើ Linux/RunPod/Vast.ai)
python3 afk_trainer.py --data-dir data/prepared_vits --output-dir runs/vits_voices --epochs 400 --batch-size 8 --fp16 --verify-asr --export-on-finish --export-name lyhour_lyheng_pack

# 3) សំយោគសំឡេងណាមួយក្នុងចំណោម 8 សំឡេង
python3 synthesize_vits.py --checkpoint runs/vits_voices/lyhour_lyheng_pack.pt --speaker lyheng_deep --text "សួស្តី! ខ្ញុំឈ្មោះលីហេងសំឡេងធ្ងន់។"
```

## 2. ប្រើ **VoxPocket 44.1 kHz** ភ្លាមៗ (8 Voices!)

[![Open VoxPocket Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/mrryoutchengdev/khmer-neural-tts/blob/main/Khmer_Neural_TTS_Colab.ipynb)

```bash
python3 tts_voxpocket.py --speaker lyhour_mature --text "សួស្តីកូនចៅទាំងអស់គ្នា។" --verify-asr
```

## 3. កម្មវិធី Android APK (`Khmer TTS & AFK`)

ទាញយក **`khmer-tts-afk-debug.apk`** (57 KB): [Download APK](https://github.com/mrryoutchengdev/khmer-neural-tts/raw/main/releases/khmer-tts-afk-debug.apk) • [Release v1.0.0](https://github.com/mrryoutchengdev/khmer-neural-tts/releases/tag/v1.0.0)
