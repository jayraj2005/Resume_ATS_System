"""
Resume Screening ATS System - Streamlit Application
"""
import os
import sys
import io
import json
import time
import streamlit as st
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
from datetime import datetime

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from utils.file_parser import parse_uploaded_file
from utils.skills_extractor import SkillsExtractor
from models.preprocess import TextPreprocessor
from models.similarity import SimilarityEngine

# ── Page Configuration ─────────────────────────────────────────────────────────
st.set_page_config(
    page_title="ATS Resume Screener",
    page_icon="🎯",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ── Custom CSS ──────────────────────────────────────────────────────────────────
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@300;400;500;600;700&family=JetBrains+Mono:wght@400;500&display=swap');

    :root {
        --bg-primary: #0a0e1a;
        --bg-card: #111827;
        --bg-card2: #1a2235;
        --accent-blue: #3b82f6;
        --accent-cyan: #06b6d4;
        --accent-green: #10b981;
        --accent-yellow: #f59e0b;
        --accent-red: #ef4444;
        --text-primary: #f1f5f9;
        --text-secondary: #94a3b8;
        --border: #1e293b;
        --strong: #10b981;
        --moderate: #f59e0b;
        --weak: #ef4444;
    }

    html, body, [class*="css"] {
        font-family: 'Space Grotesk', sans-serif;
    }

    .stApp {
        background: var(--bg-primary);
        color: var(--text-primary);
    }

    /* Hide default Streamlit elements */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    .stDeployButton {display: none;}

    /* Header */
    .ats-header {
        background: linear-gradient(135deg, #0f172a 0%, #1e293b 50%, #0f172a 100%);
        border: 1px solid #1e3a5f;
        border-radius: 16px;
        padding: 2.5rem;
        margin-bottom: 1.5rem;
        position: relative;
        overflow: hidden;
    }
    .ats-header::before {
        content: '';
        position: absolute;
        top: -50%;
        left: -50%;
        width: 200%;
        height: 200%;
        background: radial-gradient(circle at 70% 30%, rgba(59,130,246,0.08) 0%, transparent 50%);
        pointer-events: none;
    }
    .ats-title {
        font-size: 2.4rem;
        font-weight: 700;
        background: linear-gradient(135deg, #60a5fa, #06b6d4, #34d399);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        background-clip: text;
        margin: 0;
        line-height: 1.2;
    }
    .ats-subtitle {
        color: var(--text-secondary);
        font-size: 0.95rem;
        margin-top: 0.5rem;
        font-weight: 400;
    }

    /* Metric cards */
    .metric-card {
        background: var(--bg-card);
        border: 1px solid var(--border);
        border-radius: 12px;
        padding: 1.2rem 1.5rem;
        text-align: center;
    }
    .metric-value {
        font-size: 2rem;
        font-weight: 700;
        color: var(--accent-blue);
        font-family: 'JetBrains Mono', monospace;
    }
    .metric-label {
        font-size: 0.8rem;
        color: var(--text-secondary);
        text-transform: uppercase;
        letter-spacing: 0.08em;
        margin-top: 0.2rem;
    }

    /* Score badge */
    .score-badge {
        display: inline-block;
        padding: 0.3rem 0.8rem;
        border-radius: 20px;
        font-size: 0.78rem;
        font-weight: 600;
        letter-spacing: 0.05em;
    }
    .badge-strong { background: rgba(16,185,129,0.15); color: #10b981; border: 1px solid rgba(16,185,129,0.3); }
    .badge-moderate { background: rgba(245,158,11,0.15); color: #f59e0b; border: 1px solid rgba(245,158,11,0.3); }
    .badge-weak { background: rgba(239,68,68,0.15); color: #ef4444; border: 1px solid rgba(239,68,68,0.3); }

    /* Resume card */
    .resume-card {
        background: var(--bg-card);
        border: 1px solid var(--border);
        border-radius: 14px;
        padding: 1.5rem;
        margin-bottom: 1rem;
        transition: border-color 0.2s;
    }
    .resume-card:hover { border-color: var(--accent-blue); }
    .resume-card.rank-1 { border-left: 3px solid var(--accent-green); }
    .resume-card.rank-2 { border-left: 3px solid var(--accent-blue); }
    .resume-card.rank-3 { border-left: 3px solid var(--accent-yellow); }

    .candidate-name {
        font-size: 1.1rem;
        font-weight: 600;
        color: var(--text-primary);
    }
    .score-bar-bg {
        background: var(--border);
        border-radius: 4px;
        height: 8px;
        width: 100%;
        margin: 0.5rem 0;
    }
    .score-bar-fill {
        height: 100%;
        border-radius: 4px;
        transition: width 0.5s ease;
    }

    /* Keyword pills */
    .keyword-pill {
        display: inline-block;
        padding: 0.2rem 0.6rem;
        border-radius: 20px;
        font-size: 0.72rem;
        font-weight: 500;
        margin: 0.15rem;
    }
    .pill-match { background: rgba(16,185,129,0.15); color: #10b981; }
    .pill-missing { background: rgba(239,68,68,0.12); color: #f87171; }
    .pill-skill { background: rgba(59,130,246,0.15); color: #60a5fa; }

    /* Section header */
    .section-header {
        font-size: 1.1rem;
        font-weight: 600;
        color: var(--text-primary);
        padding-bottom: 0.5rem;
        border-bottom: 1px solid var(--border);
        margin-bottom: 1rem;
    }

    /* Info box */
    .info-box {
        background: rgba(59,130,246,0.08);
        border: 1px solid rgba(59,130,246,0.2);
        border-radius: 10px;
        padding: 1rem 1.2rem;
        color: #93c5fd;
        font-size: 0.88rem;
        margin: 0.5rem 0;
    }

    /* Upload area */
    .upload-zone {
        background: var(--bg-card);
        border: 2px dashed #1e3a5f;
        border-radius: 12px;
        padding: 2rem;
        text-align: center;
        margin: 0.5rem 0;
    }

    /* Sidebar */
    section[data-testid="stSidebar"] {
        background: #080d18;
        border-right: 1px solid var(--border);
    }

    /* Streamlit overrides */
    .stTextArea textarea {
        background: var(--bg-card2) !important;
        color: var(--text-primary) !important;
        border: 1px solid var(--border) !important;
        border-radius: 10px !important;
        font-family: 'Space Grotesk', sans-serif !important;
    }
    .stButton > button {
        background: linear-gradient(135deg, #3b82f6, #06b6d4) !important;
        color: white !important;
        border: none !important;
        border-radius: 10px !important;
        font-weight: 600 !important;
        font-family: 'Space Grotesk', sans-serif !important;
        padding: 0.6rem 2rem !important;
        transition: all 0.2s !important;
    }
    .stButton > button:hover {
        transform: translateY(-1px);
        box-shadow: 0 4px 20px rgba(59,130,246,0.35) !important;
    }
    .stFileUploader {
        background: var(--bg-card) !important;
    }
    .stTabs [data-baseweb="tab-list"] {
        gap: 0.5rem;
        background: transparent;
    }
    .stTabs [data-baseweb="tab"] {
        background: var(--bg-card);
        border-radius: 8px;
        color: var(--text-secondary);
        border: 1px solid var(--border);
    }
    .stTabs [aria-selected="true"] {
        background: linear-gradient(135deg, #1d4ed8, #0891b2) !important;
        color: white !important;
    }
    div[data-testid="stExpander"] {
        background: var(--bg-card);
        border: 1px solid var(--border);
        border-radius: 10px;
    }
    .stProgress > div > div {
        background: linear-gradient(90deg, #3b82f6, #06b6d4) !important;
    }
    .streamlit-expanderHeader {
        color: var(--text-primary) !important;
    }
</style>
""", unsafe_allow_html=True)


# ── Initialize session state ────────────────────────────────────────────────────
if 'results' not in st.session_state:
    st.session_state.results = []
if 'jd_text' not in st.session_state:
    st.session_state.jd_text = ""
if 'processed' not in st.session_state:
    st.session_state.processed = False


# ── Header ──────────────────────────────────────────────────────────────────────
st.markdown("""
<div class="ats-header">
    <div class="ats-title">🎯 ATS Resume Screener</div>
    <div class="ats-subtitle">AI-powered resume analysis · TF-IDF Semantic Matching · Skills Intelligence · Instant Ranking</div>
</div>
""", unsafe_allow_html=True)


# ── Sidebar ─────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("### ⚙️ Configuration")
    st.markdown("---")

    min_score = st.slider("🎯 Minimum Match Score (%)", 0, 100, 30, 5,
                          help="Filter candidates below this threshold")

    top_n = st.slider("📋 Show Top N Candidates", 1, 50, 10, 1)

    st.markdown("---")
    st.markdown("### 📊 Display Options")
    show_keywords = st.checkbox("Show Matched Keywords", True)
    show_missing = st.checkbox("Show Missing Keywords", True)
    show_sections = st.checkbox("Show Section Scores", False)
    show_skills = st.checkbox("Show Skills Analysis", True)

    st.markdown("---")
    st.markdown("### 📁 Export")
    export_format = st.selectbox("Export Format", ["CSV", "JSON"])

    st.markdown("---")
    st.markdown("""
    <div style="color: #64748b; font-size: 0.78rem; line-height: 1.6;">
    <b style="color:#94a3b8">How it works:</b><br>
    1. Paste a Job Description<br>
    2. Upload resume files<br>
    3. Click Screen Resumes<br>
    4. Review ranked results<br><br>
    <b style="color:#94a3b8">Scoring Formula:</b><br>
    TF-IDF Similarity (60%)<br>
    Keyword Overlap (40%)
    </div>
    """, unsafe_allow_html=True)


# ── Main Content ────────────────────────────────────────────────────────────────
tab1, tab2, tab3 = st.tabs(["📝 Upload & Screen", "📊 Analytics", "ℹ️ How It Works"])


# ═══════════════════════════════════════════════════════════════════
# TAB 1: Upload & Screen
# ═══════════════════════════════════════════════════════════════════
with tab1:
    col_left, col_right = st.columns([1, 1], gap="large")

    with col_left:
        st.markdown('<div class="section-header">📄 Job Description</div>', unsafe_allow_html=True)

        # Load sample JD button
        jd_col1, jd_col2 = st.columns([2, 1])
        with jd_col2:
            if st.button("Load Sample JD", type="secondary"):
                try:
                    with open('data/sample_jd.txt', 'r') as f:
                        st.session_state.jd_text = f.read()
                except:
                    st.session_state.jd_text = "Senior Data Scientist with Python, Machine Learning, TensorFlow, PyTorch, NLP, AWS experience required."

        jd_text = st.text_area(
            "Paste Job Description here",
            value=st.session_state.jd_text,
            height=340,
            placeholder="Paste the full job description here...\n\nInclude:\n- Job title & responsibilities\n- Required skills\n- Qualifications\n- Tools & technologies",
            label_visibility="collapsed"
        )
        st.session_state.jd_text = jd_text

        if jd_text:
            word_count = len(jd_text.split())
            st.caption(f"📝 {word_count} words · {len(jd_text)} characters")

    with col_right:
        st.markdown('<div class="section-header">📎 Upload Resumes</div>', unsafe_allow_html=True)

        uploaded_files = st.file_uploader(
            "Upload resumes",
            type=['pdf', 'docx', 'txt'],
            accept_multiple_files=True,
            help="Upload PDF, DOCX, or TXT resume files",
            label_visibility="collapsed"
        )

        if uploaded_files:
            st.success(f"✅ {len(uploaded_files)} resume(s) uploaded")
            for f in uploaded_files:
                size_kb = f.size / 1024 if hasattr(f, 'size') else 0
                ext = f.name.split('.')[-1].upper()
                icon = {"PDF": "🔴", "DOCX": "🔵", "TXT": "⚪"}.get(ext, "📄")
                st.caption(f"{icon} {f.name} · {size_kb:.1f} KB")
        else:
            st.markdown("""
            <div class="upload-zone">
                <div style="font-size:2rem;margin-bottom:.5rem">📁</div>
                <div style="color:#64748b;font-size:.9rem">Drag & drop resumes here<br>PDF · DOCX · TXT</div>
            </div>
            """, unsafe_allow_html=True)

    # ── Screen Button ────────────────────────────────────────────────────────────
    st.markdown("<br>", unsafe_allow_html=True)
    btn_col1, btn_col2, btn_col3 = st.columns([1, 2, 1])

    with btn_col2:
        screen_btn = st.button("🚀 Screen Resumes", use_container_width=True, type="primary")

    if screen_btn:
        if not jd_text.strip():
            st.error("❌ Please provide a Job Description first.")
        elif not uploaded_files:
            st.error("❌ Please upload at least one resume.")
        else:
            with st.spinner("🔍 Analyzing resumes..."):
                progress = st.progress(0, text="Parsing resumes...")
                time.sleep(0.3)

                # Parse all uploaded files
                engine = SimilarityEngine()
                extractor = SkillsExtractor()
                resumes = []

                for i, uploaded_file in enumerate(uploaded_files):
                    progress.progress(
                        int((i / len(uploaded_files)) * 70),
                        text=f"Parsing: {uploaded_file.name}"
                    )
                    parsed = parse_uploaded_file(uploaded_file)
                    if parsed['text'] and 'error' not in parsed['text'].lower():
                        parsed['skills_analysis'] = extractor.get_full_analysis(parsed['text'])
                        resumes.append(parsed)
                    else:
                        st.warning(f"⚠️ Could not parse: {uploaded_file.name}")
                    time.sleep(0.1)

                progress.progress(75, text="Computing similarity scores...")
                time.sleep(0.3)

                # Rank resumes
                if resumes:
                    results = engine.rank_resumes(resumes, jd_text)
                    # Attach skills analysis
                    for r in results:
                        for resume in resumes:
                            if resume['name'] == r['name']:
                                r['skills_analysis'] = resume.get('skills_analysis', {})
                                break
                    st.session_state.results = results
                    st.session_state.processed = True

                progress.progress(100, text="Complete!")
                time.sleep(0.3)
                progress.empty()

            if resumes:
                st.success(f"✅ Screened {len(resumes)} resumes successfully!")
            else:
                st.error("❌ Could not extract text from any uploaded files.")

    # ── Results Section ──────────────────────────────────────────────────────────
    if st.session_state.processed and st.session_state.results:
        results = st.session_state.results

        # Filter & limit
        filtered = [r for r in results if r['score'] >= min_score][:top_n]

        st.markdown("<br>", unsafe_allow_html=True)
        st.markdown('<div class="section-header">🏆 Screening Results</div>', unsafe_allow_html=True)

        # Summary metrics
        m1, m2, m3, m4 = st.columns(4)
        with m1:
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-value">{len(results)}</div>
                <div class="metric-label">Total Resumes</div>
            </div>""", unsafe_allow_html=True)
        with m2:
            qualified = len([r for r in results if r['fit'] == 'Strong Match'])
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-value" style="color:#10b981">{qualified}</div>
                <div class="metric-label">Strong Matches</div>
            </div>""", unsafe_allow_html=True)
        with m3:
            avg_score = sum(r['score'] for r in results) / len(results) if results else 0
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-value" style="color:#f59e0b">{avg_score:.1f}%</div>
                <div class="metric-label">Avg Score</div>
            </div>""", unsafe_allow_html=True)
        with m4:
            top_score = results[0]['score'] if results else 0
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-value" style="color:#06b6d4">{top_score:.1f}%</div>
                <div class="metric-label">Top Score</div>
            </div>""", unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)

        if not filtered:
            st.info(f"No candidates meet the minimum score of {min_score}%. Try lowering the threshold.")
        else:
            for r in filtered:
                rank_class = f"rank-{r['rank']}" if r['rank'] <= 3 else ""
                badge_class = {
                    'Strong Match': 'badge-strong',
                    'Moderate Match': 'badge-moderate',
                    'Weak Match': 'badge-weak'
                }.get(r['fit'], 'badge-weak')

                # Score bar color
                if r['score'] >= 70:
                    bar_color = '#10b981'
                elif r['score'] >= 45:
                    bar_color = '#f59e0b'
                else:
                    bar_color = '#ef4444'

                rank_emoji = {1: "🥇", 2: "🥈", 3: "🥉"}.get(r['rank'], f"#{r['rank']}")

                with st.expander(
                    f"{rank_emoji} {r['name']}  —  Score: {r['score']}%  |  {r['fit']}",
                    expanded=(r['rank'] <= 3)
                ):
                    c1, c2 = st.columns([2, 1])

                    with c1:
                        st.markdown(f"""
                        <div>
                            <div class="candidate-name">{r['name']}</div>
                            <span class="score-badge {badge_class}">{r['fit']}</span>
                            <div class="score-bar-bg" style="margin-top:.8rem">
                                <div class="score-bar-fill" style="width:{r['score']}%; background:{bar_color};"></div>
                            </div>
                            <div style="font-size:.78rem;color:#94a3b8;margin-top:.2rem">
                                Overall Match: <b style="color:{bar_color}">{r['score']}%</b>
                            </div>
                        </div>
                        """, unsafe_allow_html=True)

                        # Score breakdown
                        sc1, sc2, sc3 = st.columns(3)
                        with sc1:
                            st.metric("TF-IDF Score", f"{r['tfidf_score']:.1f}%")
                        with sc2:
                            st.metric("Keyword Match", f"{r['keyword_score']:.1f}%")
                        with sc3:
                            st.metric("Keywords Found", f"{r['matched_count']}/{r['total_jd_keywords']}")

                        # Skills Analysis
                        if show_skills and r.get('skills_analysis'):
                            sa = r['skills_analysis']
                            st.markdown(f"""
                            <div style="margin-top:.8rem;font-size:.85rem;color:#94a3b8">
                            <b style="color:#cbd5e1">Experience Level:</b> {sa.get('experience_level','N/A')} &nbsp;|&nbsp;
                            <b style="color:#cbd5e1">Technical Skills:</b> {sa.get('total_technical_count',0)} found
                            </div>
                            """, unsafe_allow_html=True)

                            tech = sa.get('technical_skills', {})
                            if tech:
                                skills_html = ""
                                for cat, skills in list(tech.items())[:4]:
                                    for skill in skills[:5]:
                                        skills_html += f'<span class="keyword-pill pill-skill">{skill}</span>'
                                st.markdown(skills_html, unsafe_allow_html=True)

                    with c2:
                        # Contact info
                        if r.get('skills_analysis', {}).get('contact'):
                            contact = r['skills_analysis']['contact']
                            contact_lines = []
                            if contact.get('email'):
                                contact_lines.append(f"✉️ {contact['email']}")
                            if contact.get('phone'):
                                contact_lines.append(f"📞 {contact['phone']}")
                            if contact.get('linkedin'):
                                contact_lines.append(f"🔗 {contact['linkedin']}")
                            if contact.get('github'):
                                contact_lines.append(f"💻 {contact['github']}")
                            if contact_lines:
                                st.markdown(
                                    '<div style="font-size:.78rem;color:#94a3b8;line-height:1.8">' +
                                    '<br>'.join(contact_lines) + '</div>',
                                    unsafe_allow_html=True
                                )

                        # Section scores
                        if show_sections and r.get('section_scores'):
                            st.markdown("**Section Scores**")
                            for sec, score in r['section_scores'].items():
                                if score > 0:
                                    st.markdown(
                                        f'<div style="font-size:.78rem;color:#94a3b8">{sec.title()}: '
                                        f'<span style="color:#60a5fa">{score*100:.0f}%</span></div>',
                                        unsafe_allow_html=True
                                    )

                    # Keywords
                    if show_keywords and r.get('matched_keywords'):
                        st.markdown("**✅ Matched Keywords**")
                        pills = ''.join(
                            f'<span class="keyword-pill pill-match">{kw}</span>'
                            for kw in r['matched_keywords'][:20]
                        )
                        st.markdown(pills, unsafe_allow_html=True)

                    if show_missing and r.get('missing_keywords'):
                        st.markdown("**❌ Missing Keywords**")
                        pills = ''.join(
                            f'<span class="keyword-pill pill-missing">{kw}</span>'
                            for kw in r['missing_keywords'][:15]
                        )
                        st.markdown(pills, unsafe_allow_html=True)

        # ── Export ───────────────────────────────────────────────────────────────
        st.markdown("<br>", unsafe_allow_html=True)
        exp_col1, exp_col2 = st.columns([1, 3])
        with exp_col1:
            export_data = []
            for r in results:
                export_data.append({
                    'Rank': r['rank'],
                    'Name': r['name'],
                    'Score (%)': r['score'],
                    'TF-IDF Score (%)': r['tfidf_score'],
                    'Keyword Score (%)': r['keyword_score'],
                    'Fit Level': r['fit'],
                    'Matched Keywords': ', '.join(r['matched_keywords'][:10]),
                    'Missing Keywords': ', '.join(r['missing_keywords'][:10]),
                    'Experience Level': r.get('skills_analysis', {}).get('experience_level', 'N/A')
                })

            df_export = pd.DataFrame(export_data)

            if export_format == "CSV":
                csv = df_export.to_csv(index=False)
                st.download_button(
                    "⬇️ Export CSV",
                    csv,
                    f"ats_results_{datetime.now().strftime('%Y%m%d_%H%M')}.csv",
                    "text/csv",
                    use_container_width=True
                )
            else:
                json_str = json.dumps(export_data, indent=2)
                st.download_button(
                    "⬇️ Export JSON",
                    json_str,
                    f"ats_results_{datetime.now().strftime('%Y%m%d_%H%M')}.json",
                    "application/json",
                    use_container_width=True
                )


# ═══════════════════════════════════════════════════════════════════
# TAB 2: Analytics
# ═══════════════════════════════════════════════════════════════════
with tab2:
    if not st.session_state.processed or not st.session_state.results:
        st.markdown("""
        <div class="info-box" style="margin-top:2rem;text-align:center;padding:2rem">
            📊 Run the screening first to see analytics.<br>
            <span style="color:#64748b;font-size:.85rem">Upload resumes and a job description, then click Screen Resumes.</span>
        </div>
        """, unsafe_allow_html=True)
    else:
        results = st.session_state.results

        # Score distribution chart
        col_a, col_b = st.columns(2)

        with col_a:
            st.markdown('<div class="section-header">📈 Score Distribution</div>', unsafe_allow_html=True)
            names = [r['name'][:20] for r in results]
            scores = [r['score'] for r in results]
            colors = ['#10b981' if s >= 70 else '#f59e0b' if s >= 45 else '#ef4444' for s in scores]

            fig_bar = go.Figure(go.Bar(
                x=scores,
                y=names,
                orientation='h',
                marker_color=colors,
                text=[f"{s:.1f}%" for s in scores],
                textposition='outside',
                hovertemplate='<b>%{y}</b><br>Score: %{x:.1f}%<extra></extra>'
            ))
            fig_bar.update_layout(
                plot_bgcolor='rgba(0,0,0,0)',
                paper_bgcolor='rgba(0,0,0,0)',
                font_color='#94a3b8',
                height=max(300, len(results) * 42),
                margin=dict(l=0, r=60, t=20, b=20),
                xaxis=dict(gridcolor='#1e293b', range=[0, 115]),
                yaxis=dict(autorange='reversed')
            )
            st.plotly_chart(fig_bar, use_container_width=True)

        with col_b:
            st.markdown('<div class="section-header">🥧 Match Distribution</div>', unsafe_allow_html=True)
            strong = len([r for r in results if r['fit'] == 'Strong Match'])
            moderate = len([r for r in results if r['fit'] == 'Moderate Match'])
            weak = len([r for r in results if r['fit'] == 'Weak Match'])

            fig_pie = go.Figure(go.Pie(
                labels=['Strong Match', 'Moderate Match', 'Weak Match'],
                values=[strong, moderate, weak],
                marker_colors=['#10b981', '#f59e0b', '#ef4444'],
                hole=0.45,
                textfont_size=13,
                hovertemplate='<b>%{label}</b><br>Count: %{value}<br>%{percent}<extra></extra>'
            ))
            fig_pie.update_layout(
                plot_bgcolor='rgba(0,0,0,0)',
                paper_bgcolor='rgba(0,0,0,0)',
                font_color='#94a3b8',
                height=300,
                showlegend=True,
                margin=dict(l=0, r=0, t=30, b=0),
                legend=dict(font=dict(color='#94a3b8'))
            )
            st.plotly_chart(fig_pie, use_container_width=True)

        # Score breakdown comparison
        st.markdown('<div class="section-header">📊 Score Component Comparison</div>', unsafe_allow_html=True)
        top_results = results[:min(10, len(results))]

        fig_group = go.Figure()
        fig_group.add_trace(go.Bar(
            name='TF-IDF Score',
            x=[r['name'][:18] for r in top_results],
            y=[r['tfidf_score'] for r in top_results],
            marker_color='#3b82f6',
        ))
        fig_group.add_trace(go.Bar(
            name='Keyword Score',
            x=[r['name'][:18] for r in top_results],
            y=[r['keyword_score'] for r in top_results],
            marker_color='#06b6d4',
        ))
        fig_group.add_trace(go.Bar(
            name='Overall Score',
            x=[r['name'][:18] for r in top_results],
            y=[r['score'] for r in top_results],
            marker_color='#10b981',
        ))
        fig_group.update_layout(
            barmode='group',
            plot_bgcolor='rgba(0,0,0,0)',
            paper_bgcolor='rgba(0,0,0,0)',
            font_color='#94a3b8',
            height=380,
            margin=dict(l=0, r=0, t=20, b=60),
            xaxis=dict(gridcolor='#1e293b', tickangle=-30),
            yaxis=dict(gridcolor='#1e293b', range=[0, 115]),
            legend=dict(font=dict(color='#94a3b8')),
        )
        st.plotly_chart(fig_group, use_container_width=True)

        # Results table
        st.markdown('<div class="section-header">📋 Full Rankings Table</div>', unsafe_allow_html=True)
        table_data = []
        for r in results:
            table_data.append({
                'Rank': r['rank'],
                'Candidate': r['name'],
                'Overall Score': f"{r['score']:.1f}%",
                'TF-IDF': f"{r['tfidf_score']:.1f}%",
                'Keywords': f"{r['keyword_score']:.1f}%",
                'Fit Level': r['fit'],
                'Experience': r.get('skills_analysis', {}).get('experience_level', 'N/A')
            })
        df = pd.DataFrame(table_data)
        st.dataframe(df, use_container_width=True, hide_index=True)


# ═══════════════════════════════════════════════════════════════════
# TAB 3: How It Works
# ═══════════════════════════════════════════════════════════════════
with tab3:
    st.markdown("""
    <div style="max-width:800px;margin:0 auto">
    """, unsafe_allow_html=True)

    st.markdown("### 🧠 How the ATS Screener Works")

    st.markdown("""
    <div class="info-box">
    This system uses Natural Language Processing (NLP) and machine learning techniques to 
    semantically match resumes against job descriptions — far beyond simple keyword matching.
    </div>
    """, unsafe_allow_html=True)

    steps = [
        ("📁", "File Parsing", "Supports PDF, DOCX, and TXT formats. Text is extracted cleanly from all pages and sections."),
        ("🧹", "Text Preprocessing", "Stopword removal, lemmatization, special character cleaning, and normalization using NLTK."),
        ("📊", "TF-IDF Vectorization", "Both the resume and JD are converted into TF-IDF weighted vectors capturing term importance with n-gram support."),
        ("📐", "Cosine Similarity", "Vector space cosine similarity measures semantic closeness between resume and job description (0-1 scale)."),
        ("🔑", "Keyword Analysis", "Extracts and compares domain keywords between JD and resume to find matches and gaps."),
        ("⚖️", "Weighted Scoring", "Final score = TF-IDF (60%) + Keyword Overlap (40%), normalized to 0-100%."),
        ("🏆", "Ranking & Fit Level", "Candidates ranked by score. Strong Match ≥70%, Moderate 45-70%, Weak <45%."),
        ("🔍", "Skills Intelligence", "Identifies 200+ technical skills across 6 categories, soft skills, education, and contact info.")
    ]

    for i, (icon, title, desc) in enumerate(steps):
        st.markdown(f"""
        <div style="display:flex;gap:1rem;margin-bottom:1rem;padding:1rem;background:#111827;border-radius:10px;border:1px solid #1e293b">
            <div style="font-size:1.5rem;min-width:2.5rem;text-align:center;padding-top:.2rem">{icon}</div>
            <div>
                <div style="font-weight:600;color:#e2e8f0;margin-bottom:.2rem">{i+1}. {title}</div>
                <div style="color:#94a3b8;font-size:.88rem;line-height:1.5">{desc}</div>
            </div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("### 📁 Supported Formats")
    st.markdown("""
    | Format | Parser | Notes |
    |--------|--------|-------|
    | PDF | PyPDF2 | Multi-page supported |
    | DOCX | python-docx | Tables & paragraphs extracted |
    | TXT | Built-in | UTF-8 encoding |
    """)

    st.markdown("### 🎯 Scoring Guide")
    st.markdown("""
    <div style="display:grid;grid-template-columns:1fr 1fr 1fr;gap:1rem;margin:1rem 0">
        <div style="background:rgba(16,185,129,0.1);border:1px solid rgba(16,185,129,0.3);border-radius:10px;padding:1rem;text-align:center">
            <div style="font-size:1.5rem;font-weight:700;color:#10b981">70–100%</div>
            <div style="color:#10b981;font-weight:600">Strong Match</div>
            <div style="color:#94a3b8;font-size:.82rem;margin-top:.3rem">Highly relevant — priority shortlist</div>
        </div>
        <div style="background:rgba(245,158,11,0.1);border:1px solid rgba(245,158,11,0.3);border-radius:10px;padding:1rem;text-align:center">
            <div style="font-size:1.5rem;font-weight:700;color:#f59e0b">45–69%</div>
            <div style="color:#f59e0b;font-weight:600">Moderate Match</div>
            <div style="color:#94a3b8;font-size:.82rem;margin-top:.3rem">Partial match — consider for interview</div>
        </div>
        <div style="background:rgba(239,68,68,0.1);border:1px solid rgba(239,68,68,0.3);border-radius:10px;padding:1rem;text-align:center">
            <div style="font-size:1.5rem;font-weight:700;color:#ef4444">0–44%</div>
            <div style="color:#ef4444;font-weight:600">Weak Match</div>
            <div style="color:#94a3b8;font-size:.82rem;margin-top:.3rem">Low alignment — likely not a fit</div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("</div>", unsafe_allow_html=True)
