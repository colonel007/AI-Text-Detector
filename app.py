import streamlit as st
import pandas as pd
from processor import analyze_single_text

# Page configuration
st.set_page_config(
    page_title="AI Text Detector",
    layout="centered"
)

# Title
st.title("AI Text Detector")
st.markdown("Detect whether a text is AI-generated or human-written using stylometric features.")

# Input box
user_text = st.text_area("Paste text for analysis:", height=250)

# Run button
if st.button("Run Analysis"):

    if user_text.strip():

        # Loading spinner
        with st.spinner("Analyzing text..."):
            stats, divergence, ai_score = analyze_single_text(user_text)

        st.markdown("---")

        # ================= RESULT =================
        st.subheader("Result")

        if ai_score > 60:
            st.error("Likely AI-Generated")
        elif ai_score > 40:
            st.warning("Uncertain (Mixed Signals)")
        else:
            st.success("Likely Human-Written")

        # ================= CONFIDENCE =================
        st.subheader("Prediction Confidence")

        col1, col2 = st.columns(2)

        with col1:
            st.metric("AI Probability", f"{ai_score}%")

        with col2:
            st.metric("Human Probability", f"{100 - ai_score}%")

        # Progress bar
        st.progress(ai_score / 100)

        st.markdown("---")

        # ================= ANALYSIS =================
        st.subheader("Analysis Details")

        col1, col2 = st.columns(2)

        with col1:
            st.metric("Avg Word Length", stats['Avg Word Len'])
            st.metric("Vocab Richness", f"{stats['Vocab Richness (%)']}%")

        with col2:
            st.metric("Stopword Ratio", f"{stats['Stopword Ratio (%)']}%")
            st.metric("Punctuation Density", f"{stats['Punctuation (%)']}%")

        st.markdown("---")

        # ================= TABLE =================
        st.subheader("Stylometric Deviation Report")
        df = pd.DataFrame(divergence)
        st.dataframe(df, use_container_width=True)

        st.markdown("---")

        # ================= INFO =================
        st.info(
            "This detector uses stylometric heuristics such as word complexity, vocabulary richness, and sentence patterns. "
            "It provides an estimated probability and may not be 100% accurate, especially for short or well-written text."
        )

    else:
        st.warning("Please enter text before running analysis.")