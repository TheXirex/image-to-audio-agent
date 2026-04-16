import sys
import wave
import base64
from io import BytesIO
from pathlib import Path

import streamlit as st
from PIL import Image

# Make src package importable when app is started from repository root.
ROOT_DIR = Path(__file__).resolve().parent
SRC_DIR = ROOT_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from image_to_audio_agent.core.io_utils import build_output_audio_path, save_wav
from image_to_audio_agent.core.settings import load_settings
from image_to_audio_agent.services import FlorenceService as VisionService
from image_to_audio_agent.services import PhiService as TextService
from image_to_audio_agent.services import StableAudioService as AudioService


st.set_page_config(page_title="Image to Audio Agent", page_icon="🎧", layout="wide")

st.markdown(
    """
    <style>
    .reportview-container {
        margin-top: -2em;
    }
    #MainMenu {visibility: hidden;}
    .stDeployButton {display:none;}
    footer {visibility: hidden;}
    #stDecoration {display:none;}
    
    html, body, [data-testid="stAppViewContainer"], [data-testid="stApp"] {
        height: 100vh;
        overflow: hidden;
    }
    [data-testid="stHeader"] {
        height: 2.25rem;
        background: transparent;
    }
    [data-testid="collapsedControl"] {
        display: flex;
    }
    [data-testid="stDeployButton"] {
        display: none;
    }
    [data-testid="stAppViewContainer"] > .main {
        height: 100vh;
        overflow: hidden;
    }
    [data-testid="stMainBlockContainer"] {
        max-height: 100vh;
        overflow: hidden;
        padding-top: 3.5rem;
        padding-bottom: 0.5rem;
    }
    [data-testid="stSidebarContent"] {
        overflow: auto;
        max-height: 100vh;
        padding-top: -1.75rem !important;
    }
    div[data-testid="stSidebarUserContent"] {
        padding-top: -2.5rem !important;
    }
    div[data-testid="stAudio"] {
        margin-bottom: 22px;
    }
    div[data-testid="stAudio"] audio {
        width: 100%;
        height: 48px;
    }
    div[data-testid="stImage"] {
        display: flex;
        justify-content: center;
        align-items: center;
        height: 380px;
    }
    div[data-testid="stImage"] img {
        max-height: 380px;
        object-fit: contain;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown("<h3 style='margin:0;'>Image-to-Audio Agent</h3>", unsafe_allow_html=True)

if "uploaded_image_bytes" not in st.session_state:
    st.session_state.uploaded_image_bytes = None
if "uploaded_image_name" not in st.session_state:
    st.session_state.uploaded_image_name = None

uploaded_file = st.file_uploader(
    "Upload image",
    type=["png", "jpg", "jpeg", "webp"],
    label_visibility="collapsed",
)

if uploaded_file is not None:
    uploaded_image_bytes = uploaded_file.getvalue()
    if st.session_state.uploaded_image_bytes != uploaded_image_bytes:
        st.session_state.uploaded_image_bytes = uploaded_image_bytes
        st.session_state.uploaded_image_name = uploaded_file.name

with st.sidebar:
    st.header("Generation Settings")
    duration_s = st.slider("Audio duration (seconds)", min_value=4, max_value=20, value=15)
    inference_steps = st.slider("Inference steps", min_value=50, max_value=350, value=250)
    guidance_scale = st.slider("Guidance scale", min_value=1.0, max_value=10.0, value=5.0, step=0.5)
    seed = st.number_input("Seed", min_value=0, max_value=999999, value=0)
    negative_prompt = st.text_input("Negative prompt", value="")

col_preview, col_results = st.columns([1.0, 1.25], gap="large")

with col_preview:
    with st.container(border=True):
        if st.session_state.uploaded_image_bytes is None:
            st.markdown(
                """
                <div style="display:flex; align-items:center; justify-content:center; height:380px; border:1px dashed rgba(49, 51, 63, 0.25); border-radius:0.75rem; background:rgba(49, 51, 63, 0.04); overflow:hidden;">
                    <div style="text-align:center; color:rgba(49, 51, 63, 0.65); font-size:1rem;">
                        Upload an image to preview it here
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        else:
            img_b64 = base64.b64encode(st.session_state.uploaded_image_bytes).decode("ascii")
            st.markdown(
                f"""
                <div style="display:flex; align-items:center; justify-content:center; height:380px; border:1px solid rgba(49, 51, 63, 0.1); border-radius:0.75rem; background:rgba(49, 51, 63, 0.04); overflow:hidden; padding: 0.25rem;">
                    <img src="data:image/jpeg;base64,{img_b64}" style="max-width:100%; max-height:100%; object-fit:contain;" />
                </div>
                """,
                unsafe_allow_html=True,
            )
    run = st.button("Generate Ambient Audio", type="primary", use_container_width=True)

with col_results:
    vision_slot = st.empty()
    text_slot = st.empty()
    audio_slot = st.empty()

    def render_audio_field(slot, status_text: str = "", audio_bytes: bytes | None = None) -> None:
        with slot.container(border=True, height=138):
            st.markdown("**Audio output**")
            if audio_bytes is None:
                st.markdown(
                    f'''
                    <div style="height: 48px; display: flex; align-items: center; padding-left: 10px; margin-bottom: 14px;">
                        <span style="opacity: 0.6; font-size: 1rem;">{status_text}</span>
                    </div>
                    ''',
                    unsafe_allow_html=True,
                )
            else:
                st.audio(audio_bytes, format="audio/wav")

    def render_field(slot, title: str, value: str, height: int = 48) -> None:
        with slot.container(border=True, height=138):
            st.markdown(f"**{title}**")
            st.text_area(
                label=title,
                value=value,
                height=height,
                disabled=True,
                label_visibility="collapsed",
            )

    render_field(vision_slot, "Vision output", "Waiting to generate...", height=48)
    render_field(text_slot, "Text output", "Waiting to generate...", height=48)
    render_audio_field(audio_slot, status_text="Waiting to generate...")

if st.session_state.uploaded_image_bytes is None:
    st.stop()

image = Image.open(BytesIO(st.session_state.uploaded_image_bytes)).convert("RGB")

if not run:
    st.stop()

try:
    settings = load_settings()

    render_field(vision_slot, "Vision output", "Generating...", height=48)
    florence_service = VisionService(settings)
    try:
        caption = florence_service.caption_image(image)
        render_field(vision_slot, "Vision output", caption, height=48)
    finally:
        florence_service.unload()

    render_field(text_slot, "Text output", "Generating...", height=48)
    phi_service = TextService(settings)
    try:
        audio_prompt = phi_service.build_audio_prompt(caption)
        render_field(text_slot, "Text output", audio_prompt, height=48)
    finally:
        phi_service.unload()

    render_audio_field(audio_slot, status_text="Generating...")
    stable_audio_service = AudioService(settings)
    try:
        audio_tensor = stable_audio_service.generate_audio(
            prompt=audio_prompt,
            negative_prompt=negative_prompt or None,
            duration_s=float(duration_s),
            num_inference_steps=int(inference_steps),
            guidance_scale=float(guidance_scale),
            seed=int(seed),
        )
        audio_path = build_output_audio_path(Path("outputs"))
        save_wav(audio_path, audio_tensor, stable_audio_service.sampling_rate)
        audio_bytes = audio_path.read_bytes()
        render_audio_field(audio_slot, audio_bytes=audio_bytes)
    finally:
        stable_audio_service.unload()

except Exception as exc:
    st.error(str(exc))
    st.stop()
