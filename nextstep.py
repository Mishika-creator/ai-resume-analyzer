import streamlit as st
import pandas as pd
import PyPDF2
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# PAGE SETTINGS
st.set_page_config(
    page_title="NextStep AI Resume Analyzer",
    page_icon= "🚀",
    layout="wide"
)

# ---------- UI STYLE ---------- 

st.markdown("""
<style>

.stApp{
background: radial-gradient(circle at top, #0f172a, #020617);
color:#e2e8f0;
font-family: 'Segoe UI', sans-serif;
}

.main-title{
font-size:52px;
font-weight:800;
text-align:center;
background: linear-gradient(90deg,#38bdf8,#22c55e,#a855f7);
-webkit-background-clip:text;
-webkit-text-fill-color:transparent;
margin-bottom:5px;
}

.tagline{
text-align:center;
font-size:18px;
color:#94a3b8;
margin-bottom:40px;
}

.card{
background:rgba(15,23,42,0.7);
padding:30px;
border-radius:16px;
margin-bottom:25px;
border:1px solid rgba(148,163,184,0.15);
backdrop-filter: blur(10px);
box-shadow:0px 10px 30px rgba(0,0,0,0.6);
}

.section-title{
font-size:26px;
font-weight:600;
margin-bottom:10px;
color:#38bdf8;
}

.stButton>button{
background: linear-gradient(90deg,#22c55e,#4ade80);
color:#020617;
font-size:16px;
border:none;
padding:12px 28px;
border-radius:10px;
box-shadow:0px 4px 20px rgba(34,197,94,0.6);
transition:0.3s;
}

.stButton>button:hover{
transform:scale(1.05);
box-shadow:0px 6px 25px rgba(34,197,94,0.9);
}

textarea, input{
background:#0f172a !important;
color:#e2e8f0 !important;
border-radius:8px !important;
border:1px solid #334155 !important;
}

</style>
""", unsafe_allow_html=True)


# ---------- HEADER ----------
st.markdown('<div class="main-title">🚀 NextStep AI Resume Analyzer</div>', unsafe_allow_html=True)
st.markdown('<div class="tagline">Helping candidates avoid silent rejection from ATS systems</div>', unsafe_allow_html=True)
st.caption("Built with Streamlit • NLP • TF-IDF • Cosine Similarity")

# ---------- PROBLEM ----------
st.markdown('<div class="card">', unsafe_allow_html=True)

st.subheader("📌 Problem Statement")

st.write("""
Many job applicants face rejection because their resumes are not optimized for 
Applicant Tracking Systems (ATS). Even qualified candidates fail to pass 
initial screening due to missing keywords or poor resume structure.
""")

st.markdown('</div>', unsafe_allow_html=True)

# ---------- SOLUTION ----------
st.markdown('<div class="card">', unsafe_allow_html=True)

st.subheader("💡 Solution")

st.write("""
NextStep AI Resume Analyzer compares resumes with job descriptions and provides:

✔ ATS match score  
✔ Missing skills detection  
✔ Resume improvement suggestions  
✔ Skill insights
""")

st.markdown('</div>', unsafe_allow_html=True)

# ---------- INPUT SECTION ----------
st.markdown('<div class="card">', unsafe_allow_html=True)

uploaded_file = st.file_uploader("📂 Upload your Resume (PDF)", type="pdf")
job_description = st.text_area("📄 Paste Job Description")

st.markdown('</div>', unsafe_allow_html=True)

skills_db = [
"python","java","sql","machine learning","data analysis",
"communication","leadership","excel","tableau","deep learning"
]

def extract_text_from_pdf(file):
    reader = PyPDF2.PdfReader(file)
    text = ""
    for page in reader.pages:
        text += page.extract_text()
    return text

# ---------- ANALYZE ----------
if st.button("🔍 Analyze Resume"):

    if uploaded_file and job_description:

        resume_text = extract_text_from_pdf(uploaded_file)

        texts = [resume_text, job_description]

        vectorizer = TfidfVectorizer()
        matrix = vectorizer.fit_transform(texts)

        similarity = cosine_similarity(matrix[0:1], matrix[1:2])
        score = int(similarity[0][0]*100)

        st.markdown('<div class="card">', unsafe_allow_html=True)

        st.subheader("📊 ATS Match Score")
        st.progress(score)
        st.write(f"Match Score: {score}%")

        detected_skills = []
        for skill in skills_db:
            if skill in resume_text.lower():
                detected_skills.append(skill)

        st.subheader("🧠 Detected Skills")
        st.write(detected_skills)

        jd_words = set(job_description.lower().split())
        resume_words = set(resume_text.lower().split())

        missing_skills = list(jd_words - resume_words)

        st.subheader("⚠ Missing Skills")
        st.write(missing_skills[:10])

        st.subheader("📊 Skill Analysis")

        data = pd.DataFrame({
            "Category":["Detected Skills","Missing Skills"],
            "Count":[len(detected_skills),len(missing_skills)]
        })

        st.bar_chart(data.set_index("Category"))

        st.subheader("💡 Resume Improvement Suggestions")

        suggestions = [
        "Add measurable achievements",
        "Include relevant technical projects",
        "Use action verbs like Developed, Built, Designed",
        "Ensure resume has a Skills section",
        "Customize resume for each job description"
        ]

        for s in suggestions:
            st.write("✔",s)

        st.subheader("💼 Recommended Job Roles")

        if "python" in detected_skills:
            st.write("• Python Developer")

        if "data analysis" in detected_skills:
            st.write("• Data Analyst")

        if "machine learning" in detected_skills:
            st.write("• AI / ML Engineer")

        report = f"""
ATS Match Score: {score}%

Detected Skills: {detected_skills}

Missing Skills: {missing_skills[:10]}

Suggestions:
- Add measurable achievements
- Include technical projects
- Customize resume for job
"""

        st.download_button(
            label="📄 Download Feedback Report",
            data=report,
            file_name="resume_feedback.txt",
            mime="text/plain"
        )

        st.markdown('</div>', unsafe_allow_html=True)

    else:
        st.warning("Please upload resume and paste job description.")