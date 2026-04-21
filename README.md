# Privacy Mirror 🛡️

Dual-stream workflow to transform sensitive research logs into an open-science-safe mirror package:

- **Stream A (Statistical Twin)**: metadata fingerprint → blueprint agent → synthetic CSV generation (NumPy/TabGAN + Faker)
- **Stream B (Methodological Abstractor)**: entity scrubbing + quantitative sync to synthetic distributions
- **Auditor**: leakage and utility checks

## Run

1. Create Python 3.11+ environment
2. Install dependencies:
   - `pip install -r requirements.txt`
3. Launch app:
   - `streamlit run app.py`

## LLM support

In the sidebar, choose:
- `none` (fully local heuristic mode)
- `llama_cpp` (local `llama.cpp` server)

### llama.cpp setup

Run a local server (example):

- `llama-server -m /path/to/model.gguf --port 8080`

Then set in the app sidebar:

- Server URL: `http://127.0.0.1:8080`
- Model: any identifier accepted by your server (default `local-model`)
- API key: optional (only if your proxy/gateway requires it)

## Safety model

- Raw files are processed in-memory.
- Optional `temp_data/` workspace can be cleared from UI.
- No raw tabular rows are sent to LLM calls; only metadata fingerprint.
