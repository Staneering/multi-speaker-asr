---
title: Multi-Speaker ASR
emoji: 🎙️
colorFrom: blue
colorTo: purple
sdk: streamlit
sdk_version: 1.60.0
app_file: streamlit_app.py
pinned: false
---

# End-to-End Multi-Speaker ASR using Large Language Models

An end-to-end multi-speaker automatic speech recognition system that
integrates a pre-trained Whisper model with a Large Language Model (LLM)
for transcription refinement. Whisper handles the acoustics; the LLM
cleans up the transcript; WER/CER evaluation closes the loop.

> The repo ships with an offline rule-based refiner, so the full pipeline
> runs without any API key — set `LLM_API_KEY` in `.env` to switch the
> refinement stage to a hosted LLM.

**Live demo:** [huggingface.co/spaces/StanleyO/multi-speaker-asr](https://huggingface.co/spaces/StanleyO/multi-speaker-asr)

---

## Quick Start with UI

### Option 1: Streamlit (recommended) — feature-rich web interface

```bash
pip install streamlit
streamlit run streamlit_app.py
```

Then open http://localhost:8501 in your browser. Features:
- Drag-and-drop audio upload (WAV, MP3, FLAC, OGG, M4A)
- Whisper model and prompt strategy selectors
- Side-by-side raw vs refined transcript view
- Live WER/CER evaluation when you provide a reference transcript
- Batch processing for multiple files
- Session history and download buttons

### Option 2: Gradio — minimal interface

```bash
pip install gradio
python gradio_app.py
```

Opens at http://localhost:7860. Simpler UI, same backend.

### Option 3: Command-line — for scripts and automation

```bash
python -m msasr.pipeline --audio my_recording.wav --output outputs/ --whisper-model base
```

See [CLI documentation](#cli-usage) below.

---

```
                  ┌──────────────────────────────────────────┐
   multi-speaker │                                          │  final
   audio  ─────► │  Audio  ►  Preprocess  ►  Whisper  ►  ...│ ─────►
       wav       │  Input     (16kHz mono    ASR        │   readable
                  │            normalize)                │   transcript
                  └──────────────────────────────────────────┘
                                          │
                                          ▼
                                Prompt Engineering (LLM)
                                          │
                                          ▼
                                     LLM Refiner
                                          │
                                          ▼
                                    Evaluation (WER / CER)
```

Whisper operates only on audio; the LLM operates only on text. The two
never share a layer — they communicate through a fixed prompt. This keeps
acoustic modelling and language reasoning cleanly decoupled and lets the
LLM be swapped without touching the ASR side.

## Pipeline stages

| # | Stage            | Module                         | Output                |
|---|------------------|--------------------------------|-----------------------|
| 1 | Audio input      | `audio.loader`                 | Raw waveform          |
| 2 | Preprocessing    | `preprocess.pipeline`          | 16 kHz mono float32   |
| 3 | Whisper ASR      | `asr.whisper_runner`           | Raw transcript        |
| 4 | Prompt builder   | `llm.prompts`                  | Structured prompt     |
| 5 | LLM refinement   | `llm.client` / `llm.offline`   | Refined transcript    |
| 6 | Evaluation       | `evaluate.metrics`             | WER, CER, qualitative |

## Quickstart

```bash
# 1. Install
pip install -r requirements.txt
pip install openai-whisper jiwer librosa soundfile python-dotenv pyyaml

# 2. Configure
cp .env.example .env
# edit .env to set LLM_API_KEY (optional - leave blank for the offline refiner)

# 3. Run on the bundled sample (no dataset download required)
python -m msasr.pipeline --audio data/sample_audio/sample.wav \
                         --reference data/sample_audio/reference.txt \
                         --output outputs/

# 4. Run on a folder of wavs + matching .txt files
python -m msasr.pipeline --audio data/processed/ --reference data/references/ \
                         --output outputs/ --config configs/default.yaml
```

If no `LLM_API_KEY` is set, the pipeline automatically uses the
**offline rule-based refiner** so you can still demonstrate the
end-to-end pipeline on machines without internet access. The same code
path and prompts are used either way; only the refinement backend
changes.

## Project layout

```
msasr/                 # Python package
├── audio/             # audio loading & I/O
├── preprocess/        # resample, mono, normalize
├── asr/               # Whisper wrapper
├── llm/               # prompt engineering + LLM clients
├── evaluate/          # WER / CER metrics
├── data/              # LibriMix loader + bundled sample
└── pipeline.py        # CLI orchestrator

configs/default.yaml      # pipeline configuration
prompts/                 # prompt templates
data/sample_audio/       # tiny bundled sample for quick testing
tests/                   # pytest unit tests
outputs/                 # generated transcripts + reports
```

## Evaluation

Both raw Whisper output and LLM-refined output are scored against the
LibriMix reference transcripts:

- **Word Error Rate (WER)** = (S + D + I) / N
- **Character Error Rate (CER)** = (S + D + I) / N_chars
- **Qualitative** readability / grammar / structure (manual)

The evaluation report is written to `outputs/report.csv` (per-utterance)
and `outputs/summary.json` (aggregate statistics).

## Reproducibility

- Python ≥ 3.10
- Whisper model sizes: `tiny`, `base`, `small`, `medium`, `large-v3`
- LibriMix dataset: <https://github.com/JorisCosentino/LibriMix>
- Random seed is set by the orchestrator; deterministic CPU/CUDA flags
  are honoured where possible.

## References (selected)

1. Radford, A. et al. (2022). *Robust Speech Recognition via Large-Scale
   Weak Supervision.* — Whisper.
2. Vaswani, A. et al. (2017). *Attention Is All You Need.*
3. Cosentino, J. et al. (2020). *LibriMix: An Open-Source Dataset for
   Generalizable Speech Separation.*
4. Ma, R. et al. (2023). *Can Generative Large Language Models Perform
   ASR Error Correction?*
5. Yang, C-H. H. et al. (2023). *Generative Speech Recognition Error
   Correction with LLMs and Task-Activating Prompting.*
6. Radhakrishnan, S. et al. (2023). *Whispering LLaMA.*