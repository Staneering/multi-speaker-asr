"""
End-to-End Multi-Speaker ASR — Streamlit UI

A web interface for transcribing multi-speaker audio using Whisper + LLM refinement.

Run: streamlit run streamlit_app.py
"""

import io
import logging
import sys
import tempfile
from pathlib import Path

import numpy as np
import soundfile as sf
import streamlit as st

from msasr.evaluate import evaluate_pair

# Configure logging
logging.basicConfig(level=logging.INFO)
log = logging.getLogger(__name__)

# --------------------------------------------------------------------------- #
#                                    SESSION STATE                            #
# --------------------------------------------------------------------------- #

if "history" not in st.session_state:
    st.session_state.history = []
if "current_result" not in st.session_state:
    st.session_state.current_result = None

# --------------------------------------------------------------------------- #
#                                  SIDEBAR CONFIG                            #
# --------------------------------------------------------------------------- #

with st.sidebar:
    st.title("🎙️ Multi-Speaker ASR")
    st.markdown("---")

    st.markdown("### Model Settings")
    whisper_model = st.selectbox(
        "Whisper model size",
        options=["tiny", "base", "small", "medium", "large-v3"],
        index=0,
        help="Tiny: fastest, lowest memory - recommended on free cloud hosting. "
             "Base: balanced (~2 min). Small/Medium: better accuracy, slower and RAM-heavy.",
    )

    prompt_strategy = st.selectbox(
        "Prompt strategy",
        options=["dialogue", "generic", "minimal"],
        index=0,
        help="Dialogue: conversational output with turn breaks. Generic: flat cleanup. Minimal: bare punctuation only.",
    )

    # Only offer cuda when a GPU is actually present (crashes on CPU-only hosts)
    import torch as _torch

    device = st.selectbox(
        "Device",
        options=["cpu", "cuda"] if _torch.cuda.is_available() else ["cpu"],
        index=0,
        help="Use cuda if you have an NVIDIA GPU — much faster.",
    )

    st.markdown("---")
    st.markdown("### LLM Backend")

    from msasr.llm import LLMClient

    client = LLMClient()
    if client.is_configured:
        st.success(f"✅ Online: {client.config.model}")
        st.caption(f"Provider: {client.config.provider}")
    else:
        st.warning("⚠️ Offline refiner (no API key)")

    st.markdown("---")
    st.markdown("### About")
    st.caption("End-to-end multi-speaker ASR using Whisper + LLM refinement.")
    st.caption("Built for ATBU undergraduate final year project.")

# --------------------------------------------------------------------------- #
#                                     MAIN LAYOUT                             #
# --------------------------------------------------------------------------- #

st.title("🎙️ Multi-Speaker Speech Recognition")
st.markdown("Upload audio → transcribe with Whisper → refine with LLM → evaluate")

# Tabs: Single | Batch | History
tab1, tab2, tab3 = st.tabs(["Single Audio", "Batch Upload", "History"])

# --------------------------------------------------------------------------- #
#                                     TAB 1: SINGLE                           #
# --------------------------------------------------------------------------- #

with tab1:
    st.header("Transcribe a single audio file")

    uploaded_file = st.file_uploader(
        "Upload audio file",
        type=["wav", "mp3", "flac", "ogg", "m4a"],
        help="WAV, MP3, FLAC, OGG, or M4A. For MP3/M4A, ffmpeg must be installed.",
    )

    reference_text = st.text_area(
        "Reference transcript (optional)",
        placeholder="Paste the ground-truth transcript here to compute WER/CER...",
        help="Leave blank to show Raw vs Refined metrics only.",
        height=100,
    )

    col_run, col_reset = st.columns([1, 4])
    with col_run:
        run_clicked = st.button("▶️ Transcribe", type="primary", use_container_width=True)

    if run_clicked and uploaded_file is None:
        st.error("Please upload an audio file first.")

    if run_clicked and uploaded_file is not None:
        st.info("⏳ Processing... This may take 1–3 minutes depending on model size.")

        # Save uploaded file to temp
        with tempfile.NamedTemporaryFile(delete=False, suffix=Path(uploaded_file.name).suffix) as tmp:
            tmp.write(uploaded_file.getbuffer())
            tmp_path = Path(tmp.name)

        try:
            # Run pipeline
            from msasr.audio import load_audio_file
            from msasr.preprocess import preprocess
            from msasr.asr import transcribe, TranscribeConfig
            from msasr.llm import Refiner
            from msasr.evaluate import normalise_text, evaluate_pair

            # Load + preprocess
            record = preprocess(load_audio_file(tmp_path, target_sr=16_000))

            # Transcribe
            cfg = TranscribeConfig(model=whisper_model, device=device)
            asr_result = transcribe(record, cfg=cfg)
            raw_text = asr_result.text

            # Refine
            from msasr.llm.prompts import PromptStrategy

            refiner = Refiner(config=None, client=client)
            refined_text, backend = refiner.refine(raw_text)

            # Evaluate every transcription. Raw-vs-refined metrics do not need
            # ground truth; reference-based metrics remain hidden until a
            # reference transcript is provided.
            eval_result = evaluate_pair(
                reference_text,
                raw_text,
                refined_text,
                utterance_id=uploaded_file.name,
            )

            # Store in session
            st.session_state.current_result = {
                "filename": uploaded_file.name,
                "raw": raw_text,
                "refined": refined_text,
                "backend": backend,
                "eval": eval_result,
                "has_reference": bool(reference_text.strip()),
            }

            # Add to history
            st.session_state.history.append(st.session_state.current_result)

            # Warn if transcription was empty (real-audio data quality issue)
            if not raw_text.strip():
                st.warning(
                    "⚠️ Whisper returned empty text. This usually means the audio is too quiet, "
                    "too short, or contains tones the model doesn't recognise as speech. "
                    "Try a longer utterance or switch to a 'small'/'medium' model for better robustness."
                )
            else:
                st.success("✅ Transcription complete!")

        except Exception as e:
            st.error(f"❌ Error: {e}")
            log.exception("Transcription failed")

        finally:
            # Cleanup temp file
            try:
                tmp_path.unlink()
            except:
                pass

    # Display current result
    if st.session_state.current_result is not None:
        r = st.session_state.current_result

        st.markdown("---")
        st.subheader("Results")

        col_raw, col_refined = st.columns(2)

        with col_raw:
            st.markdown("#### Raw (Whisper)")
            st.text_area(
                "Raw transcript",
                r["raw"],
                height=300,
                key="raw_display",
                label_visibility="collapsed",
            )

        with col_refined:
            st.markdown(f"#### Refined ({r['backend']})")
            st.text_area(
                "Refined transcript",
                r["refined"],
                height=300,
                key="refined_display",
                label_visibility="collapsed",
            )

        # Audio player (if file still accessible)
        try:
            st.audio(uploaded_file if uploaded_file else None, format="audio/wav")
        except:
            pass

        # Metrics (if evaluation ran)
        if r["eval"] is not None:
            st.markdown("---")
            st.subheader("Evaluation Metrics")

            eval_row = r["eval"]
            has_reference = r.get("has_reference", False)

            # View 1 (Raw vs Refined) is always meaningful; views 2 & 3 need a reference.
            view_options = (
                ["Raw vs Refined", "Raw vs Reference", "Refined vs Reference"]
                if has_reference
                else ["Raw vs Refined"]
            )
            view = st.radio(
                "Compare:",
                view_options,
                index=0,
                horizontal=True,
                key=f"eval_view_{Path(r['filename']).stem}",
                help=(
                    "**Raw vs Refined** — how much the LLM changed the Whisper output. "
                    "**Raw vs Reference** / **Refined vs Reference** — classical ASR "
                    "metrics vs ground truth (need a reference transcript)."
                ),
            )

            # Show metrics for the chosen view
            if view == "Raw vs Refined":
                wer_val = eval_row["wer_raw_vs_refined"]
                cer_val = eval_row["cer_raw_vs_refined"]
                wer_sub = eval_row["wer_rr_substitutions"]
                wer_del = eval_row["wer_rr_deletions"]
                wer_ins = eval_row["wer_rr_insertions"]
                caption = "Edit distance from Whisper output to LLM-refined output."
            elif view == "Raw vs Reference":
                wer_val = eval_row["wer_raw"]
                cer_val = eval_row["cer_raw"]
                wer_sub = eval_row["wer_raw_substitutions"]
                wer_del = eval_row["wer_raw_deletions"]
                wer_ins = eval_row["wer_raw_insertions"]
                caption = "Whisper baseline against ground truth."
            else:  # Refined vs Reference
                wer_val = eval_row["wer_refined"]
                cer_val = eval_row["cer_refined"]
                wer_sub = eval_row["wer_refined_substitutions"]
                wer_del = eval_row["wer_refined_deletions"]
                wer_ins = eval_row["wer_refined_insertions"]
                caption = "End-to-end (Whisper + LLM) against ground truth."

            m1, m2 = st.columns(2)
            m1.metric("WER", f"{wer_val:.3f}")
            m2.metric("CER", f"{cer_val:.3f}")
            st.caption(caption)

            # Error breakdown reflects the chosen view
            with st.expander("Error breakdown"):
                st.json({
                    "substitutions": wer_sub,
                    "deletions": wer_del,
                    "insertions": wer_ins,
                })

        # Download buttons
        col_dl1, col_dl2 = st.columns(2)
        with col_dl1:
            st.download_button(
                "📥 Download raw transcript",
                r["raw"],
                file_name=f"{Path(r['filename']).stem}_raw.txt",
                mime="text/plain",
                use_container_width=True,
            )
        with col_dl2:
            st.download_button(
                "📥 Download refined transcript",
                r["refined"],
                file_name=f"{Path(r['filename']).stem}_refined.txt",
                mime="text/plain",
                use_container_width=True,
            )

# --------------------------------------------------------------------------- #
#                                     TAB 2: BATCH                            #
# --------------------------------------------------------------------------- #

with tab2:
    st.header("Batch transcription")
    st.markdown("Upload multiple audio files for batch processing.")

    uploaded_files = st.file_uploader(
        "Upload audio files",
        type=["wav", "mp3", "flac", "ogg", "m4a"],
        accept_multiple_files=True,
        help="All files will be processed with the same settings.",
    )

    col_run_batch, _ = st.columns([1, 4])
    with col_run_batch:
        run_batch_clicked = st.button("▶️ Process batch", type="primary", use_container_width=True)

    if run_batch_clicked and uploaded_files:
        st.info(f"⏳ Processing {len(uploaded_files)} files... This will take several minutes.")

        batch_results = []
        progress_bar = st.progress(0, text="Starting...")

        for i, uploaded_file in enumerate(uploaded_files):
            try:
                with tempfile.NamedTemporaryFile(delete=False, suffix=Path(uploaded_file.name).suffix) as tmp:
                    tmp.write(uploaded_file.getbuffer())
                    tmp_path = Path(tmp.name)

                from msasr.audio import load_audio_file
                from msasr.preprocess import preprocess
                from msasr.asr import transcribe, TranscribeConfig
                from msasr.llm import Refiner

                record = preprocess(load_audio_file(tmp_path, target_sr=16_000))
                cfg = TranscribeConfig(model=whisper_model, device=device)
                raw_text = transcribe(record, cfg=cfg).text
                refined_text, backend = Refiner(config=None, client=client).refine(raw_text)

                batch_results.append({
                    "filename": uploaded_file.name,
                    "raw": raw_text,
                    "refined": refined_text,
                    "backend": backend,
                })

                tmp_path.unlink()
                progress_bar.progress((i + 1) / len(uploaded_files), text=f"Processed {i+1}/{len(uploaded_files)}")

            except Exception as e:
                log.exception("Failed to process %s", uploaded_file.name)
                batch_results.append({"filename": uploaded_file.name, "error": str(e)})

        st.success(f"✅ Processed {len(batch_results)} files")

        # Results table
        st.dataframe(
            [
                {
                    "File": r["filename"],
                    "Backend": r.get("backend", "ERROR"),
                    "Raw length": len(r.get("raw", "")),
                    "Refined length": len(r.get("refined", "")),
                    "Status": "✅" if "error" not in r else "❌",
                }
                for r in batch_results
            ]
        )

        # Download all
        if batch_results:
            import zipfile

            zip_path = Path("outputs/batch_transcripts.zip")
            zip_path.parent.mkdir(exist_ok=True)

            with zipfile.ZipFile(zip_path, "w") as zf:
                for r in batch_results:
                    if "error" in r:
                        continue
                    stem = Path(r["filename"]).stem
                    zf.writestr(f"{stem}_raw.txt", r["raw"])
                    zf.writestr(f"{stem}_refined.txt", r["refined"])

            with open(zip_path, "rb") as f:
                st.download_button(
                    "📥 Download all transcripts (ZIP)",
                    f,
                    file_name="batch_transcripts.zip",
                    mime="application/zip",
                    use_container_width=True,
                )

# --------------------------------------------------------------------------- #
#                                    TAB 3: HISTORY                             #
# --------------------------------------------------------------------------- #

with tab3:
    st.header("Session History")
    st.markdown("Transcripts from earlier this session.")

    if not st.session_state.history:
        st.info("No history yet. Run a transcription to see it here.")
    else:
        for i, r in enumerate(reversed(st.session_state.history)):
            with st.expander(f"📄 {r['filename']} — {r['backend']}"):
                col_h1, col_h2 = st.columns(2)
                col_h1.markdown("**Raw (Whisper)**")
                col_h1.text(r["raw"])
                col_h2.markdown("**Refined**")
                col_h2.text(r["refined"])

                if r["eval"] is not None:
                    st.caption(f"WER: {r['eval']['wer_raw']:.3f} → {r['eval']['wer_refined']:.3f} (Δ {r['eval']['wer_delta']:+.3f})")

                col_ha, col_hb = st.columns(2)
                col_ha.download_button(
                    "📥 Raw",
                    r["raw"],
                    file_name=f"{Path(r['filename']).stem}_raw.txt",
                    mime="text/plain",
                    key=f"hist_raw_{i}",
                )
                col_hb.download_button(
                    "📥 Refined",
                    r["refined"],
                    file_name=f"{Path(r['filename']).stem}_refined.txt",
                    mime="text/plain",
                    key=f"hist_ref_{i}",
                )

# --------------------------------------------------------------------------- #
#                                      FOOTER                                  #
# --------------------------------------------------------------------------- #

st.markdown("---")
st.caption(
    "Built for ATBU undergraduate final year project: "
    "End-to-End Multi-Speaker Automatic Speech Recognition using Large Language Models."
)
