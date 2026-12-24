
import streamlit as st
import pandas as pd
import joblib
import matplotlib.pyplot as plt

# ==========================================
# PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="EduPredict | Student Analytics",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ==========================================
# CUSTOM PROFESSIONAL CSS
# ==========================================

st.markdown("""
<style>

@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}

.stApp {
    background: #F5F7FB;
    color: #172554;
}

.block-container {
    max-width: 1250px;
    padding-top: 2rem;
    padding-bottom: 3rem;
}

[data-testid="stSidebar"] {
    background: #102344;
}

[data-testid="stSidebar"] * {
    color: #FFFFFF !important;
}

[data-testid="stSidebar"] .stCaption {
    color: #B9C9E2 !important;
}

.hero {
    background: linear-gradient(120deg, #102D59, #2563EB);
    padding: 32px;
    border-radius: 18px;
    color: white;
    margin-bottom: 25px;
}

.hero h1 {
    color: white;
    font-size: 32px;
    font-weight: 800;
    margin-bottom: 8px;
}

.hero p {
    color: #DBEAFE;
    font-size: 15px;
    margin-bottom: 0;
}

.section-heading {
    color: #173B70;
    font-size: 23px;
    font-weight: 750;
    margin-top: 15px;
    margin-bottom: 15px;
}

div[data-testid="stMetric"] {
    background: white;
    border: 1px solid #E2E8F0;
    padding: 20px;
    border-radius: 14px;
    box-shadow: 0 3px 12px rgba(30, 64, 120, 0.05);
}

div[data-testid="stMetricLabel"] {
    color: #64748B;
}

div[data-testid="stMetricValue"] {
    color: #173B70;
    font-weight: 750;
}

.stButton > button,
.stFormSubmitButton > button {
    background: #2563EB;
    color: white;
    border: none;
    border-radius: 10px;
    font-weight: 700;
    padding: 12px;
    min-height: 45px;
    transition: 0.2s;
}

.stButton > button:hover,
.stFormSubmitButton > button:hover {
    background: #1746B5;
    color: white;
    border: none;
}

div[data-testid="stForm"] {
    background: white;
    border: 1px solid #E2E8F0;
    border-radius: 16px;
    padding: 22px;
}

.result-box {
    background: linear-gradient(120deg, #EAF2FF, #F3F7FF);
    border: 1px solid #C7D9FA;
    border-radius: 16px;
    padding: 24px;
}

.result-label {
    color: #526987;
    font-size: 13px;
    font-weight: 700;
    letter-spacing: 1px;
}

.result-value {
    color: #1746B5;
    font-size: 43px;
    font-weight: 800;
    margin-top: 8px;
}

.footer {
    text-align: center;
    color: #718096;
    font-size: 13px;
    padding: 20px;
}

</style>
""", unsafe_allow_html=True)


# ==========================================
# LOAD MACHINE LEARNING MODEL
# ==========================================

@st.cache_resource
def load_model():
    return joblib.load("model/student_model.pkl")


try:
    model = load_model()
except Exception as error:
    st.error("Model could not be loaded. Check model/student_model.pkl.")
    st.code(str(error))
    st.stop()


# ==========================================
# SIDEBAR
# ==========================================

with st.sidebar:

    st.markdown("# 🎓 EduPredict")

    st.caption("STUDENT ANALYTICS PLATFORM")

    st.divider()

    st.markdown("### Navigation")

    page = st.radio(
        "Select Page",
        ["Dashboard", "About Project"],
        label_visibility="collapsed"
    )

    st.divider()

    st.markdown("### Machine Learning")

    st.info("Random Forest Regression")

    st.markdown("### Technologies")

    st.markdown("""
    - Python
    - Pandas
    - NumPy
    - Scikit-learn
    - Streamlit
    - Matplotlib
    """)

    st.divider()

    st.caption("Academic AI Project | 2026")


# ==========================================
# DASHBOARD PAGE
# ==========================================

if page == "Dashboard":

    st.markdown("""
    <div class="hero">
        <h1>Student Performance Analytics</h1>
        <p>
        Intelligent academic performance estimation
        powered by Machine Learning.
        </p>
    </div>
    """, unsafe_allow_html=True)

    # Model metrics

    st.markdown(
        '<div class="section-heading">Model Overview</div>',
        unsafe_allow_html=True
    )

    c1, c2, c3 = st.columns(3)

    c1.metric("AI Algorithm", "Random Forest")

    c2.metric(
        "Mean Absolute Error",
        "1.07",
        help="Measured on the held-out test dataset."
    )

    c3.metric(
        "R² Score",
        "0.87",
        help="Measured on the held-out test dataset."
    )

    st.caption(
        "Evaluation metrics from the earlier model training run."
    )

    st.divider()

    # Student input form

    st.markdown(
        '<div class="section-heading">Student Information</div>',
        unsafe_allow_html=True
    )

    st.write(
        "Enter the academic details to estimate the student's final marks."
    )

    with st.form("prediction_form"):

        col1, col2 = st.columns(2)

        with col1:

            st.markdown("#### 📚 Academic Performance")

            g1 = st.slider(
                "First Period Marks",
                0, 20, 10
            )

            g2 = st.slider(
                "Second Period Marks",
                0, 20, 12
            )

            studytime = st.selectbox(
                "Weekly Study Time",
                [1, 2, 3, 4],
                format_func=lambda x: {
                    1: "Less than 2 hours",
                    2: "2 to 5 hours",
                    3: "5 to 10 hours",
                    4: "More than 10 hours"
                }[x]
            )

        with col2:

            st.markdown("#### 📋 Student Background")

            failures = st.slider(
                "Previous Failures",
                0, 4, 0
            )

            absences = st.slider(
                "Number of Absences",
                0, 100, 5
            )

            st.info(
                "Enter values based on the student's "
                "academic records."
            )

        submitted = st.form_submit_button(
            "🚀 Generate Performance Prediction",
            use_container_width=True
        )

    # ======================================
    # PREDICTION
    # ======================================

    if submitted:

        input_data = pd.DataFrame([{
            "G1": g1,
            "G2": g2,
            "studytime": studytime,
            "absences": absences,
            "failures": failures
        }])

        try:

            prediction = float(model.predict(input_data)[0])

            prediction = max(0, min(20, prediction))

            st.divider()

            st.markdown(
                '<div class="section-heading">Prediction Report</div>',
                unsafe_allow_html=True
            )

            result1, result2 = st.columns([1, 1])

            with result1:

                st.markdown(f"""
                <div class="result-box">
                    <div class="result-label">
                        ESTIMATED FINAL MARKS
                    </div>
                    <div class="result-value">
                        {prediction:.1f} / 20
                    </div>
                    <p style="color:#526987;">
                        AI-generated academic estimate
                    </p>
                </div>
                """, unsafe_allow_html=True)

            with result2:

                st.markdown("#### Performance Assessment")

                if prediction >= 14:
                    st.success("🌟 High estimated performance")
                elif prediction >= 10:
                    st.info("📘 Moderate estimated performance")
                else:
                    st.warning("📖 Needs improvement")

                st.progress(prediction / 20)

                st.caption(
                    f"Estimated marks: {prediction:.1f} out of 20"
                )

            # Performance chart

            st.markdown(
                '<div class="section-heading">Academic Performance Analysis</div>',
                unsafe_allow_html=True
            )

            fig, ax = plt.subplots(figsize=(10, 4))

            labels = [
                "First Period",
                "Second Period",
                "Predicted Final"
            ]

            values = [g1, g2, prediction]

            bars = ax.bar(
                labels,
                values,
                color=["#93C5FD", "#3B82F6", "#173B70"],
                width=0.55
            )

            ax.set_ylim(0, 20)
            ax.set_ylabel("Marks out of 20")
            ax.set_title("Student Marks Comparison", pad=15)

            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)

            ax.grid(axis="y", alpha=0.2)
            ax.set_axisbelow(True)

            for bar in bars:

                height = bar.get_height()

                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    height + 0.35,
                    f"{height:.1f}",
                    ha="center",
                    fontweight="bold"
                )

            fig.tight_layout()

            st.pyplot(fig, use_container_width=True)

            plt.close(fig)

            # Student details

            with st.expander("View Student Input Details"):

                st.dataframe(
                    input_data,
                    use_container_width=True,
                    hide_index=True
                )

            st.warning(
                "This is an educational estimate based on "
                "historical student data. It is not a guaranteed "
                "examination result."
            )

        except Exception as error:

            st.error("Prediction failed. Please check the input.")
            st.code(str(error))


# ==========================================
# ABOUT PROJECT PAGE
# ==========================================

elif page == "About Project":

    st.markdown("""
    <div class="hero">
        <h1>About EduPredict</h1>
        <p>
        An academic performance estimation system
        built using Artificial Intelligence and Machine Learning.
        </p>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("### Project Description")

    st.write("""
    The Student Performance Prediction System uses a
    Random Forest Regression algorithm to estimate
    students' final examination marks.

    It uses academic information such as first-period marks,
    second-period marks, study time, previous failures
    and absences.
    """)

    st.markdown("### Project Objectives")

    st.markdown("""
    - Estimate student final academic marks.
    - Demonstrate the use of machine learning regression.
    - Analyze academic information.
    - Present results through an interactive dashboard.
    """)

    st.markdown("### Machine Learning Details")

    st.write("**Algorithm:** Random Forest Regressor")

    st.write("**Target:** Final grade (G3)")

    st.write(
        "**Input Features:** G1, G2, studytime, "
        "absences and failures."
    )

    st.markdown("### Technology Stack")

    st.write("""
    Python | Pandas | NumPy | Scikit-learn |
    Streamlit | Matplotlib | Joblib
    """)

    st.info(
        "The model is trained using the UCI Student "
        "Performance dataset. Its predictions may not "
        "generalize to other schools or student populations."
    )


# ==========================================
# FOOTER
# ==========================================

st.divider()

st.markdown("""
<div class="footer">
    <b>EduPredict – Student Performance Prediction System</b>
    <br>
    Developed using Python, Machine Learning and Streamlit.
    <br>
    Academic Project | 2026
</div>
""", unsafe_allow_html=True)
