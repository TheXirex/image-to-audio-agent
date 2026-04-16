# image-to-audio-agent

Image -> text -> audio pipeline with Streamlit UI.

## Python version

This project is pinned to Python 3.10.

- `.python-version` is set to `3.10`
- `pyproject.toml` requires `>=3.10,<3.11`

## Quick start (Windows)

```powershell
cd d:\Coding\repositories\image-to-audio-agent
py -3.10 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Create `.env` in project root:

```env
HF_TOKEN=hf_xxx
```

## Run Streamlit UI

```powershell
streamlit run app.py
```

## Run CLI

```powershell
$env:PYTHONPATH="src"
python -m image_to_audio_agent.cli --image .\your_image.jpg --duration 10 --steps 150 --seed 0
```
