# UI Comparison — Streamlit vs Gradio vs CLI

| Feature | Streamlit | Gradio | CLI |
|---------|-----------|--------|-----|
| **Drag & drop audio** | ✅ | ✅ | ❌ (file paths only) |
| **Audio recording** | ❌ | ✅ microphone | ❌ |
| **Model pickers** | ✅ | ✅ | ✅ (--whisper-model) |
| **Prompt strategy picker** | ✅ | ✅ | ✅ (via config) |
| **Side-by-side raw vs refined** | ✅ | ✅ | ❌ |
| **Live WER/CER evaluation** | ✅ | ✅ | ✅ (CSV) |
| **Batch processing** | ✅ | ❌ | ✅ (--audio folder/) |
| **Session history** | ✅ | ❌ | ❌ |
| **Download buttons** | ✅ | ✅ | ❌ |
| **Audio player** | ✅ | ✅ | ❌ |
| **LLM backend status** | ✅ | ❌ | ⚠️ (in logs) |
| **Public share link** | ❌ | ✅ | ❌ |
| **No-install launch** | ❌ (need pip install) | ❌ (need pip install) | ✅ (pure Python) |

**Recommendation for demo day:**

- **Live demo with audio samples:** Use **Streamlit** — it looks professional, shows the architecture in the UI, and has history for quick re-runs.
- **Remote demo via link:** Use **Gradio** with `--share` — generates a temporary public URL so your supervisor can test from their office.
- **Automated evaluation runs:** Use **CLI** — simpler for generating the full 100-sample CSV for your dissertation.

---

## Launch Times (approximate)

| Whisper Model | Single file (30s audio) |
|---------------|--------------------------|
| tiny          | ~1 min                    |
| base          | ~2–3 min                  |
| small         | ~5–7 min                  |

These times include: preprocessing (~3s), Whisper transcription (80–90% of time), LLM refinement (~10–20s per file on ultimateai).

---

## Installation Commands

```bash
# Streamlit
pip install streamlit
streamlit run streamlit_app.py

# Gradio
pip install gradio
python gradio_app.py

# CLI (no install beyond requirements.txt)
python -m msasr.pipeline --audio file.wav --output outputs/ --whisper-model base
```
