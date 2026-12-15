
import streamlit as st
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

st.set_page_config(
    page_title="AI Answer Evaluation Agent",
    page_icon="🤖",
    layout="wide"
)

# ---------------- DESIGN ----------------

st.markdown("""
<style>
.stApp {
    background: linear-gradient(135deg, #101827, #17243b);
    color: white;
}
.block-container {
    max-width: 1200px;
    padding-top: 2rem;
}
h1, h2, h3, h4, p, label {
    color: white !important;
}
.question-card {
    background: #202f47;
    padding: 20px;
    border-radius: 14px;
    border: 1px solid #435875;
    margin-bottom: 15px;
}
.stTextInput input, .stTextArea textarea {
    background: #202f47 !important;
    color: white !important;
}
.stButton button {
    background: linear-gradient(90deg, #4776e6, #6b55d9);
    color: white;
    border-radius: 10px;
    border: none;
    font-weight: bold;
}
</style>
""", unsafe_allow_html=True)

st.markdown("""
# 🤖 AI Answer Evaluation Agent
### Evaluate multiple programming questions and candidate answers
""")

st.write(
    "Enter your own questions, reference answers, and candidate answers. "
    "The agent evaluates every question separately."
)

# ---------------- SESSION STATE ----------------

if "cases" not in st.session_state:
    st.session_state.cases = [
        {"question": "", "reference": "", "answers": ""}
    ]

# ---------------- SCORING ENGINE ----------------

def evaluate_answer(reference, answer, threshold):

    texts = [reference, answer]

    vectorizer = TfidfVectorizer(
        stop_words="english",
        ngram_range=(1, 2)
    )

    try:
        vectors = vectorizer.fit_transform(texts)

        similarity = cosine_similarity(
            vectors[0:1], vectors[1:2]
        )[0][0]

    except ValueError:
        similarity = 0

    percentage = similarity * 100

    if percentage <= threshold:
        score = 0
        status = "Irrelevant"
    else:
        score = max(1, min(10, round(percentage / 10)))
        status = "Relevant"

    return round(percentage, 2), score, status


# ---------------- INPUT SETTINGS ----------------

threshold = st.slider(
    "Relevance Threshold (%)",
    min_value=0,
    max_value=100,
    value=40
)

st.markdown("---")
st.subheader("📝 Enter Your Question Sets")

# ---------------- MULTIPLE QUESTION INPUTS ----------------

for i, case in enumerate(st.session_state.cases):

    with st.container(border=True):

        st.markdown(f"### Question Set {i + 1}")

        case["question"] = st.text_input(
            "Enter question",
            value=case["question"],
            key=f"question_{i}",
            placeholder="Example: What is Python?"
        )

        case["reference"] = st.text_area(
            "Expected / Reference Answer",
            value=case["reference"],
            key=f"reference_{i}",
            placeholder="Enter the correct expected answer",
            height=90
        )

        case["answers"] = st.text_area(
            "Candidate Answers (one answer per line)",
            value=case["answers"],
            key=f"answers_{i}",
            placeholder="Enter multiple candidate answers here",
            height=130
        )

        if len(st.session_state.cases) > 1:
            if st.button("Remove this question set", key=f"remove_{i}"):
                st.session_state.cases.pop(i)
                st.rerun()


# ---------------- ADD QUESTION ----------------

if st.button("➕ Add Another Question"):

    st.session_state.cases.append({
        "question": "",
        "reference": "",
        "answers": ""
    })

    st.rerun()


# ---------------- EVALUATE ALL ----------------

st.markdown("---")

if st.button("🚀 Evaluate All Answers"):

    all_results = []
    errors = []

    for i, case in enumerate(st.session_state.cases):

        question = case["question"].strip()
        reference = case["reference"].strip()

        answers = [
            a.strip()
            for a in case["answers"].split("\n")
            if a.strip()
        ]

        if not question or not reference or not answers:
            errors.append(f"Question Set {i + 1} is incomplete.")
            continue

        for answer in answers:

            similarity, score, status = evaluate_answer(
                reference, answer, threshold
            )

            all_results.append({
                "Question Set": i + 1,
                "Question": question,
                "Candidate Answer": answer,
                "Similarity (%)": similarity,
                "Score": score,
                "Status": status
            })

    if errors:
        for error in errors:
            st.warning(error)

    if all_results:

        df = pd.DataFrame(all_results)

        st.success("Evaluation completed!")

        # ---------------- SUMMARY ----------------

        st.markdown("## 📊 Overall Dashboard")

        total = len(df)
        relevant = len(df[df["Status"] == "Relevant"])
        irrelevant = total - relevant
        average = round(df["Score"].mean(), 2)

        c1, c2, c3, c4 = st.columns(4)

        c1.metric("Total Answers", total)
        c2.metric("Relevant", relevant)
        c3.metric("Irrelevant", irrelevant)
        c4.metric("Average Score", f"{average}/10")

        # ---------------- INDIVIDUAL RESULTS ----------------

        st.markdown("---")
        st.markdown("## 📋 Question-wise Results")

        for question_number in df["Question Set"].unique():

            group = df[df["Question Set"] == question_number]

            st.markdown(
                f"### Question Set {question_number}: "
                f"{group.iloc[0]['Question']}"
            )

            st.dataframe(
                group[
                    [
                        "Candidate Answer",
                        "Similarity (%)",
                        "Score",
                        "Status"
                    ]
                ],
                use_container_width=True,
                hide_index=True
            )

            score_array = group["Score"].tolist()

            st.write("Final Score Array:")
            st.code(str(score_array), language="python")

            st.markdown("---")

        # ---------------- DOWNLOAD REPORT ----------------

        csv = df.to_csv(index=False).encode("utf-8")

        st.download_button(
            "⬇ Download Complete Evaluation Report",
            data=csv,
            file_name="multiple_question_evaluation.csv",
            mime="text/csv"
        )
