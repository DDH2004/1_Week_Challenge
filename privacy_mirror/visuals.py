from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go


def overlay_histogram(original_df: pd.DataFrame, synthetic_df: pd.DataFrame, column: str) -> go.Figure:
    fig = go.Figure()

    fig.add_trace(
        go.Histogram(
            x=pd.to_numeric(original_df[column], errors="coerce"),
            name="Original",
            opacity=0.58,
            nbinsx=28,
        )
    )
    fig.add_trace(
        go.Histogram(
            x=pd.to_numeric(synthetic_df[column], errors="coerce"),
            name="Synthetic",
            opacity=0.58,
            nbinsx=28,
        )
    )

    fig.update_layout(
        barmode="overlay",
        template="plotly_dark",
        title=f"Distribution Mirror: {column}",
        xaxis_title=column,
        yaxis_title="Count",
        legend_title="Dataset",
    )
    return fig
