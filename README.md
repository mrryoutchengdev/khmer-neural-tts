# ប្រព័ន្ធ AI អក្សរទៅសំឡេងខ្មែរ (Khmer Neural TTS Studio)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/mrryoutchengdev/khmer-neural-tts/blob/main/Khmer_Neural_TTS_Colab.ipynb)

## 1. សំឡេងខ្មែរគុណភាពស្ទូឌីយោ 44.1 kHz (ណែនាំ!) — `tts_voxpocket.py`

ប្រើ **[`muyleanging/VoxPocket-TTS-Khmer`](https://huggingface.co/muyleanging/VoxPocket-TTS-Khmer) (Apache-2.0, 0.89B, 44.1 kHz)** ដែលបង្ហាត់លើ **~1,010 ម៉ោង** ភាសាខ្មែរ (អក្សរខុសត្រឹម ~3.7%), គាំទ្រ៖
- **Voice Design** សម្រាប់ **លីហេង (ប្រុស)** និង **លីហួរ (ស្រី)** ភ្លាមៗ (មិនចាំបាច់មានឯកសារសំឡេងគំរូទេ)
- **Emotion / Style** (`calm, slow and steady`, `happy, smiling tone`, `serious and clear news-reader tone`, `whispering quietly`, `sad, low and slow tone`, ...)
- **Voice Cloning** ពីឃ្លីបស្អាត **4–9 វិនាទី** (ប្រើតែសំឡេងដែលអ្នកមានសិទ្ធិប្រើ!)
- **Khmer Text Normalizer (`text_norm.py`)** បំប្លែងលេខខ្មែរ/អារ៉ាប់, `៛`, `$`, `%`, អក្សរកាត់ និង `ៗ` ដោយស្វ័យប្រវត្តិ

```python
!pip install -q -r requirements-voxpocket.txt khmer-asr
!python3 tts_voxpocket.py --speaker lyhour --style "calm, slow and steady" --text "សួស្តី! តម្លៃ ២៥,០០០ ៛ ឬ $6.25។" --verify-asr --output outputs/lyhour.wav
!python3 tts_voxpocket.py --speaker lyheng --text "សួស្តី! ខ្ញុំឈ្មោះលីហេង។" --output outputs/lyheng.wav
!python3 tts_voxpocket.py --dialogue dialogue_sample.txt --output outputs/dialogue.wav
```

## 2. ការប្រើប្រាស់ [`mrryoutchengdev/khmer-asr-small`](https://huggingface.co/mrryoutchengdev/khmer-asr-small) (`eval_with_asr.py`)

`khmer-asr-small` គឺជាម៉ូដែល **ASR (សំឡេង → អក្សរ)** (24M params, Zipformer-Transducer ONNX, Apache-2.0, mirror ពី `kiritts/kiri-asr-small`)។ វាមិនអាចបង្កើតសំឡេងផ្ទាល់បានទេ តែមានប្រយោជន៍ខ្លាំងសម្រាប់៖

1. **វាស់គុណភាពសំឡេង TTS (Round-trip CER%)**៖
   ```bash
   python3 eval_with_asr.py eval --wav outputs/lyhour.wav --text "សួស្តី! តម្លៃ ២៥,០០០ ៛ ឬ $6.25។"
   ```
2. **ចម្រោះទិន្នន័យស្អាតៗមុនបង្ហាត់ TTS** (ដកឃ្លីបមានសំឡេងរំខាន/អក្សរខុសចេញ)៖
   ```bash
   python3 eval_with_asr.py filter --dataset-dir data/khmer_single --output-meta data/khmer_clean/metadata.csv --max-cer 0.15
   ```

## 3. ម៉ូដែល និងឧបករណ៍ផ្សេងទៀតក្នុង Repo នេះ

- `tts_mms_vits.py` — ជម្រើសស្រាល (`facebook/mms-tts-khm`, 16 kHz, CC BY-NC 4.0)
- `prepare_real_data.py` — ទាញយកទិន្នន័យសំឡេងខ្មែរ OpenSLR SLR42, Google FLEURS `km_kh`, `seanghay/km-speech-corpus`
- `khmer_neural_tts/` — Khmer Text Normalizer, Rule-based G2P, Tokenizer, Audio DSP & FastSpeech-style PyTorch model (experimental/educational)
