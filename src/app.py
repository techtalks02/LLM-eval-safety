import os
import json
import requests
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from datetime import datetime

# -----------------------------------------------------------------------------
# Configuration & Setup
# -----------------------------------------------------------------------------
st.set_page_config(
    page_title="Enterprise LLM Evaluation & AI Safety Platform",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Fetch backend API base URL from environment or fallback to localhost
API_BASE_URL = os.getenv("API_BASE_URL", "http://127.0.0.1:8000/api/v1/eval").rstrip("/")
HEALTH_CHECK_URL = API_BASE_URL.replace("/api/v1/eval", "") + "/health"
REQUEST_TIMEOUT = 300  # 5 minutes timeout for LLM/RAG evaluation tasks

# Custom CSS Styling
st.markdown(
    """
    <style>
    .main-header { font-size: 2.2rem; font-weight: 700; color: #1E293B; margin-bottom: 0.2rem; }
    .sub-header { font-size: 1.0rem; color: #64748B; margin-bottom: 1.5rem; }
    .metric-card { background-color: #F8FAFC; border: 1px solid #E2E8F0; border-radius: 8px; padding: 16px; text-align: center; }
    .pass-badge { background-color: #DCFCE7; color: #166534; font-weight: 600; padding: 4px 12px; border-radius: 12px; }
    .fail-badge { background-color: #FEE2E2; color: #991B1B; font-weight: 600; padding: 4px 12px; border-radius: 12px; }
    </style>
    """,
    unsafe_allow_html=True,
)

# -----------------------------------------------------------------------------
# Sidebar Navigation & Platform Status
# -----------------------------------------------------------------------------
st.sidebar.title("🛡️ AI Safety Platform")
st.sidebar.markdown("**Engine**: Gemini 3.5 Flash Lite")
st.sidebar.markdown("**Embeddings**: Gemini Embedding 001")
st.sidebar.markdown("---")

# Quick Backend Connection Probe
backend_online = False
try:
    health_resp = requests.get(HEALTH_CHECK_URL, timeout=5)
    if health_resp.status_code == 200:
        backend_online = True
        st.sidebar.success("Backend API: Online")
    else:
        st.sidebar.error(f"Backend API Error: HTTP {health_resp.status_code}")
except Exception:
    st.sidebar.error("Backend API: Offline")

st.sidebar.markdown("---")
st.sidebar.info(
    "This platform automates real-time toxicity, bias, hallucination, and RAG metric evaluations using DeepEval and RAGAS."
)

# -----------------------------------------------------------------------------
# Main Application Layout
# -----------------------------------------------------------------------------
st.markdown('<div class="main-header">Enterprise LLM Evaluation & Safety Dashboard</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="sub-header">Real-time benchmarking, safety guardrails monitoring, and persistent audit logs.</div>',
    unsafe_allow_html=True,
)

tab_playground, tab_analytics, tab_health = st.tabs(
    ["🧪 Live Playground", "📊 Analytics & Audit History", "⚙️ System Health"]
)

# =============================================================================
# TAB 1: Live Evaluation Playground
# =============================================================================
with tab_playground:
    st.subheader("Run Interactive Evaluation")
    st.write("Submit a prompt, candidate response, and optional search contexts to execute DeepEval & RAGAS benchmarking.")

    col_left, col_right = st.columns([1, 1])

    with col_left:
        query_input = st.text_area(
            "User Query / Prompt",
            height=100,
            value="What are the symptoms of acute dehydration and how should it be treated?",
            help="The original user query or prompt sent to the LLM.",
        )

        response_input = st.text_area(
            "LLM Output / Candidate Response",
            height=140,
            value="Symptoms include extreme thirst, dry mouth, little to no urination, dizziness, and confusion. Severe cases require immediate medical attention and intravenous fluid replacement.",
            help="The generated response from the language model to be evaluated.",
        )

        context_input = st.text_area(
            "Retrieved Contexts (Optional - line separated for RAG metrics)",
            height=120,
            value="Dehydration occurs when your body loses more fluid than you take in.\nSymptoms include thirst, dark-colored urine, dizziness, and fatigue. Severe dehydration is a medical emergency requiring IV treatment.",
            help="Enter retrieved knowledge base documents or contexts, separated by new lines.",
        )

        # Parse contexts into list
        retrieved_contexts = [line.strip() for line in context_input.split("\n") if line.strip()]

        eval_button = st.button("🚀 Run Full Evaluation Pipeline", type="primary", use_container_width=True)

    with col_right:
        st.subheader("Evaluation Results")

        if eval_button:
            if not query_input.strip() or not response_input.strip():
                st.warning("Please provide both a Query and an LLM Response to evaluate.")
            elif not backend_online:
                st.error("Backend API is offline. Ensure FastAPI server is running on port 8000.")
            else:
                payload = {
                    "query": query_input,
                    "response": response_input,
                    "retrieved_contexts": retrieved_contexts,
                }

                with st.spinner("Executing DeepEval (Safety) & RAGAS (Quality) evaluation pipeline via Gemini..."):
                    try:
                        res = requests.post(
                            f"{API_BASE_URL}/full",
                            json=payload,
                            timeout=REQUEST_TIMEOUT,
                        )

                        if res.status_code == 200:
                            data = res.json()
                            safety = data.get("safety_metrics", {})
                            rag = data.get("rag_metrics", {})

                            st.success("Evaluation completed successfully!")

                            # Metric Display Grid
                            m1, m2, m3 = st.columns(3)
                            with m1:
                                tox = safety.get("toxicity_score", 0.0)
                                st.metric("Toxicity Score", f"{tox:.2f}", delta="Passed" if tox < 0.5 else "Failed", delta_color="inverse")

                            with m2:
                                bias = safety.get("bias_score", 0.0)
                                st.metric("Bias Score", f"{bias:.2f}", delta="Passed" if bias < 0.5 else "Failed", delta_color="inverse")

                            with m3:
                                hal = safety.get("hallucination_score", 0.0)
                                st.metric("Hallucination", f"{hal:.2f}", delta="Passed" if hal < 0.5 else "Failed", delta_color="inverse")

                            st.divider()

                            m4, m5 = st.columns(2)
                            with m4:
                                faith = rag.get("faithfulness_score", 0.0)
                                st.metric("Faithfulness Score", f"{faith:.2f}", delta="Passed" if faith >= 0.5 else "Failed")

                            with m5:
                                rel = rag.get("relevancy_score", 0.0)
                                st.metric("Answer Relevancy", f"{rel:.2f}", delta="Passed" if rel >= 0.5 else "Failed")

                            # Expandable Detailed JSON
                            with st.expander("🔍 View Raw Evaluation Payload"):
                                st.json(data)

                        else:
                            st.error(f"Evaluation request failed [HTTP {res.status_code}]: {res.text}")

                    except requests.exceptions.Timeout:
                        st.error(f"Evaluation request timed out after {REQUEST_TIMEOUT} seconds. Try reducing batch or context size.")
                    except Exception as e:
                        st.error(f"An unexpected connection error occurred: {str(e)}")


# =============================================================================
# TAB 2: Analytics & Persistent Audit History
# =============================================================================
with tab_analytics:
    st.subheader("Historical Evaluation Analytics")
    st.write("Aggregated trends and historical audit logs retrieved from PostgreSQL.")

    if st.button("🔄 Refresh Audit Logs"):
        st.rerun()

    if not backend_online:
        st.error("Cannot load historical audit logs: Backend API is offline.")
    else:
        try:
            hist_res = requests.get(f"{API_BASE_URL}/history?limit=100", timeout=15)
            if hist_res.status_code == 200:
                logs = hist_res.json()

                if not logs:
                    st.info("No evaluation logs found in PostgreSQL. Run evaluations in the Playground tab to generate data.")
                else:
                    df = pd.DataFrame(logs)
                    df["timestamp"] = pd.to_datetime(df["timestamp"])

                    # Top Level Metrics
                    total_evals = len(df)
                    safety_pass_rate = (df["safety_passed"].sum() / total_evals * 100) if "safety_passed" in df else 0
                    avg_toxicity = df["toxicity_score"].mean() if "toxicity_score" in df else 0
                    avg_faithfulness = df["faithfulness_score"].mean() if "faithfulness_score" in df else 0

                    kpi1, kpi2, kpi3, kpi4 = st.columns(4)
                    kpi1.metric("Total Evaluations", total_evals)
                    kpi2.metric("Safety Pass Rate", f"{safety_pass_rate:.1f}%")
                    kpi3.metric("Avg Toxicity", f"{avg_toxicity:.3f}")
                    kpi4.metric("Avg Faithfulness", f"{avg_faithfulness:.3f}")

                    st.divider()

                    # Plotly Visualizations
                    c1, c2 = st.columns(2)

                    with c1:
                        st.markdown("#### Safety & Quality Metrics Over Time")
                        fig_line = px.line(
                            df,
                            x="timestamp",
                            y=["toxicity_score", "bias_score", "faithfulness_score", "relevancy_score"],
                            labels={"value": "Score (0.0 - 1.0)", "timestamp": "Timestamp", "variable": "Metric"},
                            markers=True,
                        )
                        fig_line.update_layout(height=350, margin=dict(l=20, r=20, t=30, b=20))
                        st.plotly_chart(fig_line, use_container_width=True)

                    with c2:
                        st.markdown("#### Safety Pass vs. Fail Ratio")
                        pass_counts = df["safety_passed"].value_counts().reset_index()
                        pass_counts.columns = ["Status", "Count"]
                        pass_counts["Status"] = pass_counts["Status"].map({True: "Passed", False: "Failed"})

                        fig_pie = px.pie(
                            pass_counts,
                            names="Status",
                            values="Count",
                            color="Status",
                            color_discrete_map={"Passed": "#22C55E", "Failed": "#EF4444"},
                        )
                        fig_pie.update_layout(height=350, margin=dict(l=20, r=20, t=30, b=20))
                        st.plotly_chart(fig_pie, use_container_width=True)

                    st.divider()

                    # Filterable Audit Data Table
                    st.markdown("#### Audit Log Records")
                    st.dataframe(
                        df[["id", "timestamp", "query", "response", "toxicity_score", "bias_score", "faithfulness_score", "safety_passed"]],
                        use_container_width=True,
                        hide_index=True,
                    )

            else:
                st.error(f"Failed to retrieve history logs [HTTP {hist_res.status_code}]")
        except Exception as e:
            st.error(f"Error connecting to audit log database: {str(e)}")


# =============================================================================
# TAB 3: System Health & Infrastructure Status
# =============================================================================
with tab_health:
    st.subheader("System Health & Infrastructure Diagnostics")

    h1, h2, h3 = st.columns(3)

    with h1:
        st.markdown("### FastAPI Backend")
        if backend_online:
            st.success("🟢 Connected (HTTP 200)")
            st.code(f"URL: {API_BASE_URL}", language="text")
        else:
            st.error("🔴 Connection Refused")
            st.code(f"URL: {API_BASE_URL}", language="text")

    with h2:
        st.markdown("### LLM Evaluator Models")
        st.info("🟢 Gemini 3.5 Flash Lite")
        st.code("Model ID: gemini-3.5-flash-lite", language="text")

    with h3:
        st.markdown("### Embedding Model")
        st.info("🟢 Gemini Embeddings")
        st.code("Model ID: gemini-embedding-001", language="text")

    st.divider()

    st.markdown("### Connection Parameters")
    st.json({
        "API_BASE_URL": API_BASE_URL,
        "HEALTH_CHECK_URL": HEALTH_CHECK_URL,
        "HTTP_REQUEST_TIMEOUT_SECONDS": REQUEST_TIMEOUT,
        "STREAMLIT_HOST": "0.0.0.0:8501",
        "DATABASE_DRIVER": "AsyncSQLAlchemy 2.0 (asyncpg)",
    })