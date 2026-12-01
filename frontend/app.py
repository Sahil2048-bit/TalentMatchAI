import sys, os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import streamlit as st
from src.resume_parser import extract_text
from src.job_recommender import predict_top_categories, recommend_jobs
from src.gemini_service import resume_feedback

st.set_page_config(page_title="TalentMatchAI", page_icon="🎯", layout="wide")
st.title("🎯 TalentMatchAI")
st.caption("Upload a resume to get matching jobs, skill gaps and AI career advice.")

with st.sidebar:
    st.header("Settings")
    k = st.slider("Number of jobs", 3, 10, 5)
    st.info("Gemini's free tier may use prompts to improve Google products. "
            "While testing, use sample resumes only, not real personal data.")

tab_upload, tab_paste = st.tabs(["📄 Upload file", "✍️ Paste text"])
text = ""
with tab_upload:
    uploaded = st.file_uploader("PDF, DOCX or TXT", type=["pdf", "docx", "txt"])
    if uploaded:
        text = extract_text(uploaded)
with tab_paste:
    pasted = st.text_area("Paste resume text", height=250)
    if pasted.strip():
        text = pasted

if st.button("Analyze resume", type="primary"):
    if len(text.strip()) < 50:
        st.warning("Please add a longer resume text first.")
    else:
        with st.spinner("Analyzing..."):
            st.session_state["text"] = text
            st.session_state["cats"] = predict_top_categories(text)
            st.session_state["jobs"] = recommend_jobs(text, k)
            st.session_state.pop("advice", None)

if "jobs" in st.session_state:
    st.subheader("Closest resume categories")
    st.caption("Labels come from the public LiveCareer dataset, which has no "
               "Data Science category, so treat these as rough hints.")
    cols = st.columns(3)
    for col, (name, _) in zip(cols, st.session_state["cats"]):
        col.metric("Category", name)

    st.subheader("Top job matches")
    jobs = st.session_state["jobs"]
    for job in jobs:
        label = f"{job['title']} | {job['company']} | match {job['score']}"
        with st.expander(label):
            st.write(f"📍 {job['location']}")
            st.progress(min(job["skill_match_pct"], 100) / 100,
                        text=f"Skills match: {job['skill_match_pct']}%")
            st.write("✅ You have:", ", ".join(job["matched"]) or "none found")
            st.write("❌ Missing:", ", ".join(job["missing"]) or "none")
            if isinstance(job["url"], str):
                st.link_button("Open job posting", job["url"])

    st.subheader("AI career advice")
    choice = st.selectbox(
        "Choose a job", range(len(jobs)),
        format_func=lambda i: f"{jobs[i]['title']} | {jobs[i]['company']}")
    if st.button("Get AI advice"):
        with st.spinner("Asking Gemini..."):
            j = jobs[choice]
            st.session_state["advice"] = resume_feedback(
                st.session_state["text"], j["title"], j["description"],
                j["matched"], j["missing"])
    if "advice" in st.session_state:
        st.markdown(st.session_state["advice"])