"""Streamlit web interface for the Image-to-Audio Agent."""

from __future__ import annotations

from io import BytesIO
from pathlib import Path

import streamlit as st
from PIL import Image

from core.config import GenerationConfig, load_settings
from pipeline import ImageToAudioPipeline, PipelineStage, StageEvent, StageStatus

st.set_page_config(page_title="Image-to-Audio Agent", page_icon="🎧", layout="wide")

st.markdown(
    """
    <style>
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    [data-testid="stDeployButton"] {display: none;}
    #stDecoration {display: none;}
    div[data-testid="stAudio"] audio {
        width: 100%;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def _detect_device_label() -> str:
    try:
        import torch

        if torch.cuda.is_available():
            return f"CUDA ({torch.cuda.get_device_name(0)})"
    except Exception:
        pass
    return "CPU (CUDA required for Stable Audio)"


def _init_session_state() -> None:
    defaults = {
        "uploaded_image_bytes": None,
        "uploaded_image_name": None,
        "caption": "",
        "audio_prompt": "",
        "audio_bytes": None,
        "audio_filename": None,
        "stage_timings": {},
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


_init_session_state()
settings = load_settings()
pipeline = ImageToAudioPipeline(settings)

st.title("Image-to-Audio Agent")
st.caption(
    "Upload an image to generate a realistic ambient soundscape via "
    "Florence-2, Phi-3.5, and Stable Audio Open."
)

uploaded_file = st.file_uploader(
    "Upload image",
    type=["png", "jpg", "jpeg", "webp"],
    label_visibility="collapsed",
)

if uploaded_file is not None:
    raw_bytes = uploaded_file.getvalue()
    if st.session_state.uploaded_image_bytes != raw_bytes:
        st.session_state.uploaded_image_bytes = raw_bytes
        st.session_state.uploaded_image_name = uploaded_file.name
        st.session_state.caption = ""
        st.session_state.audio_prompt = ""
        st.session_state.audio_bytes = None
        st.session_state.audio_filename = None
        st.session_state.stage_timings = {}

with st.sidebar:
    st.header("Generation Settings")
    duration_s = st.slider(
        "Audio duration (seconds)",
        min_value=4,
        max_value=30,
        value=int(settings.defaults.duration_s),
    )
    inference_steps = st.slider(
        "Inference steps",
        min_value=50,
        max_value=250,
        value=int(settings.defaults.num_inference_steps),
        step=10,
    )
    guidance_scale = st.slider(
        "Guidance scale",
        min_value=1.0,
        max_value=12.0,
        value=float(settings.defaults.guidance_scale),
        step=0.5,
    )
    seed = st.number_input(
        "Seed",
        min_value=0,
        max_value=999999,
        value=int(settings.defaults.seed),
    )

    st.divider()
    st.subheader("Negative Prompt")
    custom_negative = st.text_area(
        "Extra terms to avoid",
        value="",
        height=76,
        placeholder="e.g., sirens, crowd chatter, barking",
    )
    override_negative = st.checkbox(
        "Override built-in quality & anti-music guards",
        value=False,
    )
    with st.expander("View built-in negative prompt"):
        st.caption(pipeline.default_negative_prompt)

    st.divider()
    st.caption(f"Device: {_detect_device_label()}")
    vram_mode = (
        "Sequential unload (low VRAM)"
        if settings.unload_models_between_stages
        else "Keep resident"
    )
    st.caption(f"Memory mode: {vram_mode}")

col_preview, col_results = st.columns([1.0, 1.25], gap="large")

with col_preview:
    with st.container(border=True):
        if st.session_state.uploaded_image_bytes is None:
            st.markdown(
                """
                <div style="display:flex; align-items:center; justify-content:center;
                            height:360px; border:1px dashed rgba(128,128,128,0.35);
                            border-radius:0.75rem;">
                    <span style="opacity:0.65;">Upload an image to preview it here</span>
                </div>
                """,
                unsafe_allow_html=True,
            )
        else:
            preview_image = Image.open(BytesIO(st.session_state.uploaded_image_bytes)).convert(
                "RGB"
            )
            st.image(preview_image, use_container_width=True)

    run_full = st.button(
        "Generate Ambient Audio",
        type="primary",
        use_container_width=True,
        disabled=st.session_state.uploaded_image_bytes is None,
    )

with col_results:
    status_slot = st.empty()

    with st.container(border=True):
        st.markdown("**1. Scene Description (Vision)**")
        caption_slot = st.empty()
        caption_slot.text_area(
            "Scene description",
            value=st.session_state.caption or "Waiting to generate...",
            height=110,
            disabled=True,
            label_visibility="collapsed",
        )

    with st.container(border=True):
        st.markdown("**2. Acoustic Prompt (Sound Design)**")
        edited_prompt = st.text_area(
            "Acoustic prompt",
            value=st.session_state.audio_prompt,
            height=90,
            placeholder="Generated soundscape prompt will appear here (editable for re-synthesis)...",
            label_visibility="collapsed",
        )
        resynth_clicked = st.button(
            "Re-synthesize Audio From Edited Prompt",
            use_container_width=True,
            disabled=not edited_prompt.strip(),
        )

    with st.container(border=True):
        st.markdown("**3. Ambient Audio Output**")
        audio_slot = st.empty()
        if st.session_state.audio_bytes is None:
            audio_slot.caption("Waiting to generate...")
        else:
            audio_slot.audio(st.session_state.audio_bytes, format="audio/wav")
            st.download_button(
                label="Download WAV",
                data=st.session_state.audio_bytes,
                file_name=st.session_state.audio_filename or "ambient_audio.wav",
                mime="audio/wav",
                use_container_width=True,
            )

    if st.session_state.stage_timings:
        timing_summary = " | ".join(
            f"{stage.title()}: {elapsed:.1f}s"
            for stage, elapsed in st.session_state.stage_timings.items()
        )
        st.caption(f"Stage timings — {timing_summary}")

gen_config = GenerationConfig(
    duration_s=float(duration_s),
    num_inference_steps=int(inference_steps),
    guidance_scale=float(guidance_scale),
    seed=int(seed),
    negative_prompt=custom_negative.strip() or None,
)


def _handle_stage_event(event: StageEvent) -> None:
    labels = {
        PipelineStage.VISION: "Stage 1/3: Analyzing scene with Florence-2...",
        PipelineStage.PROMPT: "Stage 2/3: Designing acoustic prompt with Phi-3.5...",
        PipelineStage.AUDIO: "Stage 3/3: Synthesizing audio with Stable Audio Open...",
    }
    if event.status == StageStatus.RUNNING:
        status_slot.info(labels[event.stage])
    elif event.status == StageStatus.COMPLETED and event.stage == PipelineStage.VISION:
        caption_slot.text_area(
            "Scene description",
            value=event.output or "",
            height=110,
            disabled=True,
            label_visibility="collapsed",
        )


if run_full and st.session_state.uploaded_image_bytes is not None:
    try:
        image = Image.open(BytesIO(st.session_state.uploaded_image_bytes)).convert("RGB")
        result = pipeline.run(
            image=image,
            output_dir=Path("outputs"),
            config=gen_config,
            override_negative_defaults=override_negative,
            on_stage_update=_handle_stage_event,
        )
        st.session_state.caption = result.caption
        st.session_state.audio_prompt = result.audio_prompt
        st.session_state.audio_bytes = result.audio_path.read_bytes()
        st.session_state.audio_filename = result.audio_path.name
        st.session_state.stage_timings = result.stage_timings
        status_slot.success(f"Audio generated: {result.audio_path.name}")
        st.rerun()
    except Exception as exc:
        status_slot.error(str(exc))

elif resynth_clicked and edited_prompt.strip():
    try:
        result = pipeline.synthesize_from_prompt(
            audio_prompt=edited_prompt.strip(),
            caption=st.session_state.caption,
            output_dir=Path("outputs"),
            config=gen_config,
            override_negative_defaults=override_negative,
            on_stage_update=_handle_stage_event,
        )
        st.session_state.audio_prompt = result.audio_prompt
        st.session_state.audio_bytes = result.audio_path.read_bytes()
        st.session_state.audio_filename = result.audio_path.name
        st.session_state.stage_timings = {
            **st.session_state.stage_timings,
            **result.stage_timings,
        }
        status_slot.success(f"Re-synthesized audio: {result.audio_path.name}")
        st.rerun()
    except Exception as exc:
        status_slot.error(str(exc))
