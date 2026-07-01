# app/components/explanation_panel.py
# ─────────────────────────────────────────────────────────────
# Renders SHAP-based score explanations in the UI.
# ─────────────────────────────────────────────────────────────

import streamlit as st
import plotly.graph_objects as go


def show_explanations(explanations: list[dict]):
    """
    Render a list of score explanations.

    Args:
        explanations: list of dicts from pipeline/explainer.py:
            {contact_id, name, score, explanation, shap_values}
    """
    if not explanations:
        st.info("No explanations generated. Enable explanations and re-run the agent.")
        return

    st.markdown(f"#### Score explanations — top {len(explanations)} contacts")

    for item in explanations:
        label = f"**{item.get('name', item['contact_id'])}** — score: {item['score']:.3f}"
        with st.expander(label):
            st.markdown(f"_{item['explanation']}_")

            shap_vals = item.get("shap_values", {})
            if shap_vals:
                sorted_items = sorted(
                    shap_vals.items(), key=lambda x: x[1], reverse=True
                )
                features = [k.replace("_", " ") for k, _ in sorted_items]
                values   = [v for _, v in sorted_items]
                colors   = ["#1D9E75" if v >= 0 else "#D85A30" for v in values]

                fig = go.Figure(go.Bar(
                    x=values,
                    y=features,
                    orientation="h",
                    marker_color=colors,
                ))
                fig.update_layout(
                    title="Feature contributions (SHAP values)",
                    xaxis_title="Impact on score",
                    height=220,
                    margin=dict(l=10, r=10, t=35, b=20),
                    showlegend=False,
                )
                st.plotly_chart(fig, use_container_width=True)
