# CLI Reference — all modes of the multi-speaker ASR system

This document lists every command-line mode of the system, grouped by entry
point. Run any of them from the project root.

```text
C:\Users\HomePC\Documents\reportwritingprojects\ASR
```

All commands assume the editable package is installed:

```bash
pip install -e .
```

---

## 1. Main pipeline — transcription + LLM refinement + evaluation

Entry point: `python -m msasr.pipeline`

### Help

```bash
python -m msasr.pipeline --help
```

### Single audio file with reference (full WER/CER)

```bash
python -m msasr.pipeline \
  --audio data/raw/mixtures/mix_0000.wav \
  --reference data/raw/mixtures/mix_0000.txt \
  --output outputs/single \
  --whisper-model base \
  --device cpu \
  --prompt-strategy dialogue
```

### Single audio file without reference (raw + refined only)

```bash
python -m msasr.pipeline \
  --audio data/raw/mixtures/mix_0000.wav \
  --output outputs/single_no_ref \
  --whisper-model base
```

### Batch folder of `(wav, txt)` pairs

```bash
python -m msasr.pipeline \
  --audio data/raw/mixtures \
  --output outputs/full_run \
  --whisper-model base \
  --device cpu
```

### LibriMix root directory mode

```bash
python -m msasr.pipeline \
  --audio data/raw/librimix \
  --output outputs/librimix_run \
  --librimix \
  --whisper-model base \
  --device cpu
```

### Quick batch with a sample cap (Chapter 4 results table)

```bash
python -m msasr.pipeline \
  --audio data/raw/mixtures \
  --output outputs/sample_test \
  --whisper-model base \
  --limit 10
```

### YAML config override

```bash
python -m msasr.pipeline \
  --audio data/raw/mixtures \
  --output outputs/run_yaml \
  --config configs/default.yaml
```

### Verbose logs

```bash
python -m msasr.pipeline \
  --audio data/raw/mixtures \
  --output outputs/v_run \
  --whisper-model small \
  -v
```

### Flag reference

| Flag | Meaning |
| --- | --- |
| `--audio` | audio file or directory of `(wav, txt)` pairs (required) |
| `--reference` | reference transcript for a single file |
| `--output` | output directory (created if missing) |
| `--config` | YAML config file (optional) |
| `--whisper-model` | `tiny` \| `base` \| `small` \| `medium` \| `large-v3` |
| `--device` | `cpu` \| `cuda` |
| `--language` | ISO language code (e.g. `en`) — optional |
| `--prompt-strategy` | `dialogue` \| `generic` \| `minimal` |
| `--librimix` | treat `--audio` as a LibriMix root |
| `--limit` | process at most N samples (0 = all) |
| `-v` | verbose logging |

---

## 2. Generate LibriMix-style mixtures

Entry point: `python -m msasr.data.librimix_generator`

### Help

```bash
python -m msasr.data.librimix_generator --help
```

### Generate 100 two-speaker mixtures

```bash
python -m msasr.data.librimix_generator \
  --parquet data/raw/librispeech/all/test_clean.parquet \
  --output data/raw/mixtures \
  --n-pairs 100 \
  --seed 42
```

### Smaller smoke-test set

```bash
python -m msasr.data.librimix_generator \
  --parquet data/raw/librispeech/all/test_clean.parquet \
  --output data/raw/mixtures_smoke \
  --n-pairs 5 \
  --seed 0
```

---

## 3. Inspect / verify the dataset

Entry point: `python -m msasr.data.librimix`

```bash
python -m msasr.data.librimix --help
```

---

## 4. Streamlit UI — feature-rich web interface

Entry point: `python -m streamlit run streamlit_app.py`

```bash
python -m streamlit run streamlit_app.py
```

Opens at http://localhost:8501 (or the Network URL it prints).

### Custom port

```bash
python -m streamlit run streamlit_app.py --server.port 8502
```

---

## 5. Gradio UI — minimal alternative interface

Entry point: `python gradio_app.py`

```bash
python gradio_app.py
```

Opens at http://localhost:7860.

### Public share link

```bash
# Inside gradio_app.py set `share=True`, then run:
python gradio_app.py
```

---

## 6. Tests

Entry point: `python -m pytest`

### Quick run

```bash
python -m pytest -q
```

### Verbose

```bash
python -m pytest -v
```

### Single file

```bash
python -m pytest tests/test_evaluate.py -v
```

---

## 7. Python API (no CLI)

```python
from msasr.audio import load_audio_file
from msasr.preprocess import preprocess
from msasr.asr import transcribe, TranscribeConfig
from msasr.llm import Refiner
from msasr.evaluate import evaluate_pair

record = preprocess(load_audio_file("path/to.wav"))
raw = transcribe(record, cfg=TranscribeConfig(model="base", device="cpu")).text
refined, backend = Refiner(config=None, client=None).refine(raw)

result = evaluate_pair(reference, raw, refined, utterance_id="utt1")
print(result["wer_raw"], result["wer_refined"], result["wer_raw_vs_refined"])
```