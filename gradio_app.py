"""
Simple Gradio UI for Multi-Speaker ASR

A minimal interface: upload audio → transcribe → show results.

Run: python gradio_app.py
"""

from pathlib import Path
import tempfile

import gradio as gr

# Import msasr components
from msasr.audio import load_audio_file
from msasr.preprocess import preprocess
from msasr.asr import transcribe, TranscribeConfig
from msasr.llm import Refiner, LLMClient


def transcribe_audio(
    audio_file,
    whisper_model="base",
    prompt_strategy="dialogue",
    device="cpu",
    reference_text="",
):
    """
    Transcribe a single audio file and return outputs.
    """
    if audio_file is None:
        return "No audio uploaded", "", "", ""

    try:
        # Save uploaded file to temp
        suffix = Path(audio_file).suffix or ".wav"
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            if isinstance(audio_file, str):
                # File path
                import shutil
                shutil.copy(audio_file, tmp.name)
                tmp_path = Path(tmp.name)
            else:
                # Bytes
                tmp.write(audio_file)
                tmp_path = Path(tmp.name)

        # Load + preprocess
        record = preprocess(load_audio_file(tmp_path, target_sr=16_000))

        # Transcribe
        cfg = TranscribeConfig(model=whisper_model, device=device)
        asr_result = transcribe(record, cfg=cfg)
        raw_text = asr_result.text

        # Refine
        from msasr.llm.prompts import PromptStrategy

        refiner = Refiner()
        refined_text, backend = refiner.refine(raw_text)

        # Evaluate if reference provided
        metrics = ""
        if reference_text and reference_text.strip():
            from msasr.evaluate import evaluate_pair

            eval_result = evaluate_pair(
                reference_text.strip(), raw_text, refined_text, utterance_id=Path(tmp_path).stem
            )
            metrics = (
                f"WER (raw): {eval_result['wer_raw']:.3f}\n"
                f"WER (refined): {eval_result['wer_refined']:.3f}\n"
                f"CER (raw): {eval_result['cer_raw']:.3f}\n"
                f"CER (refined): {eval_result['cer_refined']:.3f}"
            )

        # Cleanup
        try:
            tmp_path.unlink()
        except:
            pass

        return raw_text, refined_text, backend, metrics

    except Exception as e:
        return f"Error: {e}", "", "", ""


# Create Gradio interface
with gr.Blocks(title="Multi-Speaker ASR", theme=gr.themes.Soft()) as demo:
    gr.Markdown("# 🎙️ Multi-Speaker Speech Recognition")
    gr.Markdown("Transcribe multi-speaker audio using Whisper + LLM refinement")

    with gr.Row():
        with gr.Column(scale=2):
            audio_input = gr.Audio(
                sources=["upload", "microphone"],
                type="filepath",
                label="Upload or record audio",
            )
            reference_input = gr.Textbox(
                label="Reference transcript (optional)",
                placeholder="Paste ground truth for WER/CER evaluation...",
                lines=3,
            )
        with gr.Column(scale=1):
            whisper_model = gr.Dropdown(
                choices=["tiny", "base", "small", "medium", "large-v3"],
                value="base",
                label="Whisper model",
            )
            prompt_strategy = gr.Dropdown(
                choices=["dialogue", "generic", "minimal"],
                value="dialogue",
                label="Prompt strategy",
            )
            device = gr.Dropdown(
                choices=["cpu", "cuda"],
                value="cpu",
                label="Device",
            )

    transcribe_btn = gr.Button("▶️ Transcribe", variant="primary", size="lg")

    with gr.Row():
        with gr.Column():
            gr.Markdown("### Raw (Whisper)")
            raw_output = gr.Textbox(
                label="Raw transcript",
                lines=10,
                show_copy_button=True,
            )

        with gr.Column():
            gr.Markdown("### Refined (LLM)")
            refined_output = gr.Textbox(
                label="Refined transcript",
                lines=10,
                show_copy_button=True,
            )

    with gr.Row():
        backend_output = gr.Textbox(label="LLM Backend", interactive=False)
        metrics_output = gr.Textbox(label="Evaluation Metrics", interactive=False)

    transcribe_btn.click(
        fn=transcribe_audio,
        inputs=[audio_input, whisper_model, prompt_strategy, device, reference_input],
        outputs=[raw_output, refined_output, backend_output, metrics_output],
    )

    gr.Markdown("---")
    gr.Markdown(
        "Built for ATBU undergraduate final year project: "
        "End-to-End Multi-Speaker Automatic Speech Recognition using Large Language Models."
    )


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Launch Gradio UI for Multi-Speaker ASR")
    parser.add_argument("--share", action="store_true", help="Create a public link")
    parser.add_argument("--port", type=int, default=7860, help="Port to run on")
    args = parser.parse_args()

    print("Starting Gradio server...")
    print(f"Local URL: http://localhost:{args.port}")
    if args.share:
        print("Generating public share link...")

    demo.launch(share=args.share, server_name="0.0.0.0", server_port=args.port)
