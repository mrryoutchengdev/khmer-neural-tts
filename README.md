# ប្រព័ន្ធ AI អក្សរទៅសំឡេងខ្មែរ (Khmer Neural TTS Studio)

Repo នេះមាន **កម្មវិធី AFK បង្ហាត់ Khmer VITS ពីសូន្យ** (មិនប្រើ VoxPocket ឬ MMS ទេ) និង **VoxPocket 44.1 kHz** សម្រាប់ប្រើភ្លាមៗ៖

## 1. កម្មវិធី AFK បង្ហាត់ **VITS ពីសូន្យ** (Auto-Resume, Auto-OOM, Dashboard & Auto-Export)

[![Open AFK VITS Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/mrryoutchengdev/khmer-neural-tts/blob/main/Khmer_VITS_From_Scratch_Colab.ipynb)

- **`afk_trainer.py`** — កម្មវិធីមើលការខុសត្រូវការបង្ហាត់ដោយស្វ័យប្រវត្តិ (AFK)៖
  - Auto-resume ពី checkpoint ចុងក្រោយដែលនៅល្អ (atomic save `.tmp` → `os.replace`)
  - បន្ថយ `batch_size` ស្វ័យប្រវត្តិបើ CUDA Out-Of-Memory
  - Exponential backoff retry + `afk_train.log` + rotating `keep_last` checkpoints
  - **`dashboard.html`** — ផ្ទាំង HTML អាប់ដេតរៀងរាល់ 15 វិនាទី (ក្រាហ្វ Mel Loss, CER%, ETA, sample `.wav`)
  - Auto-export **`my_khmer_voice.pt`** ពេលបង្ហាត់ចប់ (`export_voice.py`, តូចជាង ~4×)
- **VITS Quality Upgrades** (`train_vits.py`) — KL warmup (10 epochs), Discriminator warmup (5 epochs), NaN/Inf batch guard, `vits_best.pt` & `vits_best_asr.pt` (តាម `mrryoutchengdev/khmer-asr-small`)។

### រត់ AFK នៅផ្ទៃខាងក្រោយលើ Linux / RunPod / Vast.ai / Local GPU
```bash
chmod +x run_afk.sh
./run_afk.sh data/prepared_vits runs/vits_afk 300 8
tail -f runs/vits_afk/afk_train.log
```

### Export & យកសំឡេងទៅប្រើប្រាស់វិញ
```bash
python3 export_voice.py --checkpoint runs/vits_afk/vits_best.pt --output exports/my_khmer_voice.pt --name my_khmer_voice
python3 synthesize_vits.py --checkpoint exports/my_khmer_voice.pt --text "សួស្តី! នេះជាសំឡេងរបស់ខ្ញុំ។" --verify-asr
```

## 2. ជម្រើសសំឡេង 44.1 kHz ភ្លាមៗ (`VoxPocket-TTS-Khmer`, Apache-2.0)

[![Open VoxPocket Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/mrryoutchengdev/khmer-neural-tts/blob/main/Khmer_Neural_TTS_Colab.ipynb)

## 3. កម្មវិធី Android APK (`Khmer TTS & AFK`)

ទាញយក **`khmer-tts-afk-debug.apk`** (57 KB) ផ្ទាល់៖ [Download APK](https://github.com/mrryoutchengdev/khmer-neural-tts/raw/main/releases/khmer-tts-afk-debug.apk) • [Release v1.0.0](https://github.com/mrryoutchengdev/khmer-neural-tts/releases/tag/v1.0.0)៖
- **និយាយ (TTS)** — អក្សរខ្មែរទៅសំឡេង (ប្រើ Android Native `TextToSpeech`, ជ្រើស `km-KH`, speed/pitch, ប្រវត្តិអាន)
- **AFK Monitor** — តាមដាន `status.json`, `metrics.json`, ក្រាហ្វ Mel Loss, Best CER% និងចាក់ `sample_epXXXX.wav` ផ្ទាល់ពីម៉ាស៊ីនបង្ហាត់
- **G2P Offline** — បំប្លែងលេខ/`៛`/`$` និងបង្ហាញ Khmer phoneme tokens

Build ដោយខ្លួនឯង៖
```bash
bash android/build_apk.sh
```

