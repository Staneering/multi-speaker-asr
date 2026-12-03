# UI Launch Guide — Two Interfaces Available

Both interfaces use the same `msasr` pipeline backend, so results are identical.

---

## Option 1: Streamlit (recommended)

**Features:**
- Drag-and-drop audio upload
- Whisper model and prompt strategy pickers
- Side-by-side raw vs refined transcript view
- Live WER/CER evaluation when reference provided
- Batch processing for multiple files
- Session history with download buttons
- Audio player on results page

**Launch:**

```bash
cd C:/Users/HomePC/Documents/reportwritingprojects/ASR
streamlit run streamlit_app.py
```

Opens at: http://localhost:8501

**Requirements:**
- streamlit >= 1.28 (already installed)

---

## Option 2: Gradio

**Features:**
- Minimal, clean interface
- Upload or record audio directly
- Simple dropdowns for model settings
- Copy buttons for transcripts
- Public share link option (if you have `share=True`)

**Launch:**

```bash
cd C:/Users/HomePC/Documents/reportwritingprojects/ASR
pip install gradio
python gradio_app.py
```

Opens at: http://localhost:7860

**Requirements:**
- gradio >= 4.0 (install with `pip install gradio`)

---

## Option 3: Command-line (still available)

```bash
python -m msasr.pipeline --audio file.wav --output outputs/ --whisper-model base
```

---

## What the UIs do

Both UIs are thin wrappers around your existing `msasr` pipeline:

1. **Upload audio** → saves to temp file
2. **Call `load_audio_file` → `preprocess` → `transcribe`** → returns raw text
3. **Call `Refiner().refine(raw_text)`** → returns cleaned text + backend name
4. **If reference provided:** call `evaluate_pair` → compute WER/CER
5. **Display** side-by-side with download buttons

The same six-stage pipeline architecture from your dissertation is preserved — the UI just replaces the CLI orchestrator with buttons.

---

## Tips for your demo

1. **For a quick demo:** Use the Streamlit UI with `whisper_model="base"` and a short (~30s) test audio. It'll finish in ~2–3 minutes and show both raw and refined outputs side-by-side.

2. **For evaluation:** Paste a reference transcript into the "Reference transcript" box to show live WER/CER metrics — this demonstrates your quantitative evaluation chapter.

3. **For multi-speaker proof:** Use one of the generated LibriMix mixtures from `data/raw/mixtures/` — they contain actual two-speaker overlapping speech.

4. **LLM backend status:** Check the sidebar in Streamlit to see whether the online LLM (gpt-5.4-mini) or the offline fallback is being used.

---

## Screenshots (what you'll see)

**Streamlit upload screen:**
```
┌─────────────────────────────────────────────┐
│  🎙️ Multi-Speaker ASR                       │
│  Upload audio → transcribe → refine → evaluate │
├─────────────────────────────────────────────┤
│  Sidebar:                                    │
│  • Model: [tiny | base | small | medium]    │
│  • Strategy: [dialogue | generic | minimal] │
│  • LLM Backend: ✅ Online: gpt-5.4-mini     │
├─────────────────────────────────────────────┤
│  Single Audio tab:                          │
│  [Drag & drop WAV/MP3/FLAC/M4A]             │
│  Reference transcript (optional):            │
│  [Paste ground truth for WER/CER...]          │
│  [▶️ Transcribe]                             │
└─────────────────────────────────────────────┘
```

**Results view:**
```
┌─────────────────────────────────────────────┐
│  Results                                     │
├──────────────────────┬──────────────────────┤
│  Raw (Whisper)       │  Refined (LLM)       │
│  [text area]         │  [text area]         │
│  [📥 Download]        │  [📥 Download]        │
├──────────────────────┴──────────────────────┤
│  Audio Player: [play button]                 │
├─────────────────────────────────────────────┤
│  Evaluation Metrics:                         │
│  WER (raw): 0.632 | WER (refined): 0.655   │
│  CER (raw): 0.495 | CER (refined): 0.506   │
│  [▼ Error breakdown]                         │
└─────────────────────────────────────────────┘
```
