import streamlit as st
import joblib
import re
import nltk

from bs4 import BeautifulSoup
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer
from nltk.tokenize import word_tokenize


# ==========================================
# 1. PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="JobShield AI",
    page_icon="🛡️",
    layout="wide"
)


# ==========================================
# 2. CUSTOM CSS
# ==========================================

st.markdown("""
<style>

.main {
    background-color: #f7f9fc;
}

.title {
    text-align: center;
    font-size: 42px;
    font-weight: bold;
    color: #173b68;
}

.subtitle {
    text-align: center;
    font-size: 17px;
    color: gray;
}

.stButton>button {
    width: 100%;
    background-color: #173b68;
    color: white;
    border-radius: 8px;
    height: 45px;
    font-weight: bold;
}

</style>
""", unsafe_allow_html=True)


# ==========================================
# 3. HEADER
# ==========================================

st.markdown(
    '<div class="title">🛡️ JobShield AI</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">AI-Powered Fake Job Detection System</div>',
    unsafe_allow_html=True
)

st.write("")

st.info(
    "Analyze job postings to identify potentially fraudulent "
    "recruitment activities and suspicious patterns."
)


# ==========================================
# 4. LOAD TRAINED MODEL
# ==========================================

@st.cache_resource
def load_model():

    model = joblib.load("jobshield_model.pkl")

    tfidf = joblib.load("tfidf_vectorizer.pkl")

    return model, tfidf


try:

    model, tfidf = load_model()

except Exception as e:

    st.error(f"Model loading error: {e}")

    st.stop()


# ==========================================
# 5. NLTK SETUP
# ==========================================

@st.cache_resource
def load_nltk_resources():

    for resource in ["stopwords", "punkt", "punkt_tab"]:

        try:

            if resource == "stopwords":
                nltk.data.find("corpora/stopwords")

            else:
                nltk.data.find(f"tokenizers/{resource}")

        except LookupError:

            nltk.download(resource, quiet=True)

    return set(stopwords.words("english"))


try:

    stop_words = load_nltk_resources()

except Exception as e:

    st.error(f"NLTK setup error: {e}")

    st.stop()


ps = PorterStemmer()


# ==========================================
# 6. TEXT PREPROCESSING
# ==========================================

def preprocess_text(text):

    text = str(text)

    text = text.lower()

    text = BeautifulSoup(
        text,
        "html.parser"
    ).get_text()

    text = re.sub(
        r'http\S+|www\S+',
        '',
        text
    )

    text = re.sub(
        r'\S+@\S+',
        '',
        text
    )

    text = re.sub(
        r'[^a-zA-Z0-9\s]',
        ' ',
        text
    )

    text = re.sub(
        r'\s+',
        ' ',
        text
    ).strip()

    tokens = word_tokenize(text)

    tokens = [
        word for word in tokens
        if word not in stop_words
    ]

    tokens = [
        ps.stem(word)
        for word in tokens
    ]

    return ' '.join(tokens)


# ==========================================
# 7. RISK KEYWORDS
# ==========================================

risk_keywords = {

    "Payment Requests": [

        "registration fee",
        "security deposit",
        "processing fee",
        "training fee",
        "pay now",
        "advance payment",
        "refundable fee",
        "payment required",
        "deposit money",
        "joining fee",
        "interview fee"

    ],

    "Suspicious Contact": [

        "whatsapp",
        "telegram",
        "contact on whatsapp",
        "message us on telegram",
        "personal number",
        "contact immediately"

    ],

    "Unrealistic Promises": [

        "guaranteed selection",
        "earn 5000 daily",
        "earn 8000 daily",
        "no experience required",
        "work only 2 hours",
        "easy money",
        "instant income",
        "no interview required",
        "guaranteed job"

    ],

    "Urgency and Pressure": [

        "limited vacancies",
        "apply immediately",
        "urgent hiring",
        "hurry up",
        "last date today",
        "immediate joining",
        "limited seats",
        "act now"

    ],

    "Sensitive Information": [

        "bank account details",
        "credit card details",
        "otp",
        "upi pin",
        "share your password",
        "aadhaar details",
        "pan card details"

    ]

}


# ==========================================
# 8. DETECT RISK INDICATORS
# ==========================================

def detect_risks(text):

    text = text.lower()

    detected = {}

    for category, phrases in risk_keywords.items():

        matches = []

        for phrase in phrases:

            pattern = (
                r'(?<!\w)' +
                re.escape(phrase) +
                r'(?!\w)'
            )

            if re.search(pattern, text):

                matches.append(phrase)

        if matches:

            detected[category] = matches

    return detected


# ==========================================
# 9. CALCULATE RISK SCORE
# ==========================================

def calculate_risk_score(detected):

    weights = {

        "Payment Requests": 30,

        "Suspicious Contact": 15,

        "Unrealistic Promises": 20,

        "Urgency and Pressure": 10,

        "Sensitive Information": 25

    }

    score = 0

    for category, matches in detected.items():

        score += (
            weights[category] *
            min(len(matches), 2)
        )

    return min(score, 100)


# ==========================================
# 10. SAFETY RECOMMENDATIONS
# ==========================================

def get_recommendations(detected):

    recommendations = []

    if "Payment Requests" in detected:

        recommendations.append(
            "Never pay registration, interview or security fees "
            "to secure a job."
        )

    if "Suspicious Contact" in detected:

        recommendations.append(
            "Verify the recruiter's identity and official company "
            "contact details."
        )

    if "Unrealistic Promises" in detected:

        recommendations.append(
            "Be cautious of unusually high salaries and guaranteed "
            "selection claims."
        )

    if "Urgency and Pressure" in detected:

        recommendations.append(
            "Do not rush into sharing personal information or "
            "making payments."
        )

    if "Sensitive Information" in detected:

        recommendations.append(
            "Never share OTPs, UPI PINs, passwords or banking "
            "credentials with recruiters."
        )

    if not recommendations:

        recommendations.append(
            "Always verify the company and recruiter before "
            "sharing personal information."
        )

    return recommendations


# ==========================================
# 11. JOB DESCRIPTION INPUT
# ==========================================

st.markdown("## 🔍 Analyze a Job Posting")

job_description = st.text_area(

    "Paste Job Description Here",

    height=250,

    placeholder="Paste the complete job description here..."

)

st.caption(
    "Enter the complete job description for a more meaningful analysis."
)


# ==========================================
# 12. ANALYZE JOB POSTING
# ==========================================

if st.button("🛡️ Analyze Job Posting"):

    if not job_description.strip():

        st.warning(
            "Please enter a job description first."
        )

    elif len(job_description.split()) < 10:

        st.warning(
            "Please provide a more detailed job description "
            "for meaningful analysis."
        )

    else:

        with st.spinner("Analyzing job posting..."):

            try:

                # TEXT PREPROCESSING

                cleaned_text = preprocess_text(
                    job_description
                )

                if not cleaned_text.strip():

                    st.error(
                        "Unable to process the supplied text."
                    )

                    st.stop()

                # TF-IDF TRANSFORMATION

                text_vector = tfidf.transform(
                    [cleaned_text]
                )

                # ML MODEL PREDICTION

                prediction = model.predict(
                    text_vector
                )[0]

                # RISK DETECTION

                detected = detect_risks(
                    job_description
                )

                risk_score = calculate_risk_score(
                    detected
                )

                # TEXT STATISTICS

                words = len(
                    job_description.split()
                )

                characters = len(
                    job_description
                )

                # ==================================
                # DISPLAY RESULTS
                # ==================================

                st.divider()

                st.markdown("## 📊 Analysis Results")

                col1, col2, col3 = st.columns(3)

                col1.metric(
                    "Total Words",
                    words
                )

                col2.metric(
                    "Characters",
                    characters
                )

                col3.metric(
                    "Risk Categories",
                    len(detected)
                )

                st.divider()

                # ==================================
                # ML PREDICTION
                # ==================================

                st.markdown(
                    "### 🤖 Machine Learning Prediction"
                )

                if prediction == 1:

                    st.error(
                        "🚨 Potential Fake Job Detected"
                    )

                    st.write(
                        "Our machine learning model has classified "
                        "this job posting as potentially fraudulent."
                    )

                else:

                    st.success(
                        "✅ Potential Genuine Job Posting"
                    )

                    st.write(
                        "Our machine learning model has classified "
                        "this job posting as potentially genuine."
                    )

                # ==================================
                # RISK SCORE
                # ==================================

                st.markdown(
                    "### ⚠️ Suspicious Activity Analysis"
                )

                st.metric(
                    "Heuristic Risk Score",
                    f"{risk_score}/100"
                )

                st.progress(
                    risk_score / 100
                )

                st.caption(
                    "This score is based on predefined suspicious "
                    "phrases. It is not the model's probability "
                    "of fraud."
                )

                # ==================================
                # DETECTED KEYWORDS
                # ==================================

                st.markdown(
                    "### 🔎 Detected Risk Indicators"
                )

                if detected:

                    for category, matches in detected.items():

                        with st.expander(
                            f"⚠️ {category}"
                        ):

                            for phrase in matches:

                                st.write(
                                    f"• {phrase}"
                                )

                else:

                    st.success(
                        "No predefined suspicious phrases detected."
                    )

                # ==================================
                # RECOMMENDATIONS
                # ==================================

                st.markdown(
                    "### 🛡️ Safety Recommendations"
                )

                recommendations = get_recommendations(
                    detected
                )

                for recommendation in recommendations:

                    st.write(
                        f"• {recommendation}"
                    )

                # ==================================
                # FINAL ASSESSMENT
                # ==================================

                st.divider()

                st.markdown(
                    "### 📌 Final Assessment"
                )

                if prediction == 1 and risk_score >= 40:

                    st.error(
                        "High Concern: The model flagged this posting "
                        "and multiple risk indicators were identified."
                    )

                elif prediction == 1:

                    st.warning(
                        "The ML model flagged this posting. "
                        "Verify the employer before proceeding."
                    )

                elif risk_score >= 40:

                    st.warning(
                        "The model classified this posting as potentially "
                        "genuine, but several suspicious indicators "
                        "were identified. Manual verification is advised."
                    )

                else:

                    st.success(
                        "No strong warning was identified by the "
                        "current model and keyword checks. "
                        "Still verify the employer independently."
                    )

            except Exception as e:

                st.error(
                    f"Analysis error: {e}"
                )


# ==========================================
# 13. FOOTER
# ==========================================

st.divider()

st.caption(
    "🛡️ JobShield AI | AI-Based Fake Job Detection System"
)

st.caption(
    "This tool provides an automated risk assessment, "
    "not a guarantee that a job posting is genuine or fraudulent."
)