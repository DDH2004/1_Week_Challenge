from __future__ import annotations

import io
import json

import pandas as pd
import streamlit as st

from privacy_mirror.auditor import audit_package
from privacy_mirror.blueprint_agent import design_generation_blueprint
from privacy_mirror.llm_clients import LLMConfig
from privacy_mirror.narrative_pipeline import synchronize_narrative
from privacy_mirror.profiler import build_metadata_fingerprint, dataframe_summary
from privacy_mirror.security import clear_temp_data, ensure_temp_dir
from privacy_mirror.synthetic_generator import generate_synthetic_tabular, quick_numeric_mapping
from privacy_mirror.visuals import overlay_histogram


st.set_page_config(page_title="Privacy Mirror", page_icon="🛡️", layout="wide")

st.title("🛡️ Privacy Mirror")
st.caption("Dual-stream agentic workflow: Raw → Profile → Blueprint → Synthesis → Audit")

with st.sidebar:
    st.header("Configuration")
    provider = st.selectbox("LLM Provider", ["none", "llama_cpp"], index=0)
    base_url = st.text_input("llama.cpp Server URL", value="http://127.0.0.1:8080")
    model = st.text_input("Model", value="local-model")
    api_key = st.text_input("API Key (optional)", type="password")
    synth_method = st.selectbox("Tabular Generator", ["numpy", "tabgan"], index=0)
    st.divider()
    if st.button("Clear temp_data", use_container_width=True):
        clear_temp_data()
        st.success("temp_data cleared.")

ensure_temp_dir()

st.subheader("1) Upload Original Package")
left_upl, right_upl = st.columns(2)

with left_upl:
    csv_file = st.file_uploader("Tabular Sensor CSV", type=["csv"])
with right_upl:
    txt_file = st.file_uploader("Narrative Lab Notes (.txt)", type=["txt"])

run = st.button("Run Privacy Mirror", type="primary", use_container_width=True, disabled=not (csv_file and txt_file))

if run and csv_file and txt_file:
    original_df = pd.read_csv(csv_file)
    original_text = txt_file.read().decode("utf-8", errors="ignore")

    llm_config = LLMConfig(
        provider=provider,
        api_key=api_key or None,
        model=model or None,
        base_url=base_url or None,
    )

    # Stream A: Statistical Twin
    fingerprint = build_metadata_fingerprint(original_df)
    blueprint = design_generation_blueprint(fingerprint.to_dict(), llm_config)
    synthetic_df, pii_cols = generate_synthetic_tabular(
        original_df=original_df,
        blueprint=blueprint,
        method=synth_method,
        target_col=None,
    )

    # Stream B: Methodological Abstractor
    numeric_mapping = quick_numeric_mapping(original_df, synthetic_df)
    mirrored_text = synchronize_narrative(original_text, numeric_mapping, llm_config)

    # Audit
    audit = audit_package(
        original_df=original_df,
        synthetic_df=synthetic_df,
        original_text=original_text,
        mirrored_text=mirrored_text,
    )

    st.success("Mirror package generated.")

    st.subheader("2) Before vs After (Tabular)")
    col_a, col_b = st.columns(2)
    with col_a:
        st.markdown("**Original (sample)**")
        st.dataframe(original_df.head(12), use_container_width=True)
        st.markdown("**Original profile**")
        st.dataframe(dataframe_summary(original_df), use_container_width=True)
    with col_b:
        st.markdown("**Synthetic (sample)**")
        st.dataframe(synthetic_df.head(12), use_container_width=True)
        st.markdown("**Synthetic profile**")
        st.dataframe(dataframe_summary(synthetic_df), use_container_width=True)

    st.subheader("3) Distribution Mirror")
    numeric_cols = [c for c in original_df.columns if pd.api.types.is_numeric_dtype(original_df[c]) and c in synthetic_df.columns]
    selected_cols = st.multiselect(
        "Select numeric columns for overlay histograms",
        options=numeric_cols,
        default=numeric_cols[: min(3, len(numeric_cols))],
    )
    for col in selected_cols:
        st.plotly_chart(overlay_histogram(original_df, synthetic_df, col), use_container_width=True)

    st.subheader("4) Narrative Mirror")
    note_col1, note_col2 = st.columns(2)
    with note_col1:
        st.markdown("**Original Lab Notes**")
        st.text_area("Original", original_text, height=280, disabled=True, label_visibility="collapsed")
    with note_col2:
        st.markdown("**Mirrored Lab Notes**")
        st.text_area("Mirrored", mirrored_text, height=280, disabled=True, label_visibility="collapsed")

    st.subheader("5) Auditor Report")
    row1, row2, row3 = st.columns(3)
    row1.metric("Exact Row Overlap %", f"{audit.tabular_row_overlap_pct:.2f}%")
    leak_count = len(audit.narrative_sensitive_token_leaks)
    row2.metric("Narrative Token Leaks", f"{leak_count}")
    avg_overlap = sum(audit.tabular_column_value_overlap_pct.values()) / max(len(audit.tabular_column_value_overlap_pct), 1)
    row3.metric("Avg Column Value Overlap", f"{avg_overlap:.2f}%")

    with st.expander("Detailed audit JSON"):
        st.json(audit.to_dict())

    if pii_cols:
        st.info(f"PII-like columns replaced with Faker mocks: {', '.join(pii_cols.keys())}")

    st.subheader("6) Download Mirror Package")
    csv_buffer = io.StringIO()
    synthetic_df.to_csv(csv_buffer, index=False)

    package = {
        "blueprint": blueprint,
        "audit": audit.to_dict(),
        "numeric_mapping": numeric_mapping,
    }

    d1, d2, d3 = st.columns(3)
    with d1:
        st.download_button(
            "Download synthetic_data.csv",
            data=csv_buffer.getvalue(),
            file_name="synthetic_data.csv",
            mime="text/csv",
            use_container_width=True,
        )
    with d2:
        st.download_button(
            "Download mirrored_notes.txt",
            data=mirrored_text,
            file_name="mirrored_notes.txt",
            mime="text/plain",
            use_container_width=True,
        )
    with d3:
        st.download_button(
            "Download mirror_report.json",
            data=json.dumps(package, indent=2),
            file_name="mirror_report.json",
            mime="application/json",
            use_container_width=True,
        )

    st.caption("Safety: raw uploads processed in-memory. Optional temp_data is user-clearable from sidebar.")
else:
    st.info("Upload both a CSV and a TXT file, then run Privacy Mirror.")
