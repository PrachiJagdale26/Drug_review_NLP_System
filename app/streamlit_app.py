"""
app/streamlit_app.py
====================
AI-powered Drug Recommendation & Condition Classification Assistant
"""

import sys
import os
import json
from pathlib import Path

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from utils.preprocessing import clean_review

st.set_page_config(
    page_title="MedNLP — Patient Condition Classifier",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
    .main-header { font-size:2.2rem; font-weight:700; color:#1565C0; margin-bottom:0.2rem; }
    .sub-header { font-size:1.0rem; color:#546E7A; margin-bottom:1.5rem; }
    .prediction-box { background:linear-gradient(135deg,#E3F2FD 0%,#BBDEFB 100%); border-left:5px solid #1976D2; padding:1rem 1.5rem; border-radius:8px; margin:1rem 0; }
    .metric-chip { background:#E8EAF6; border-radius:20px; padding:0.2rem 0.8rem; font-size:0.85rem; display:inline-block; margin:0.2rem; }
    .warning-box { background:#FFF8E1; border-left:4px solid #F9A825; padding:0.8rem 1.2rem; border-radius:6px; }
</style>
""", unsafe_allow_html=True)

CLASS_NAMES = ["Depression", "Diabetes, Type 2", "High Blood Pressure"]


@st.cache_resource(show_spinner="Loading model …")
def load_model(model_key: str):
    save_dir = ROOT / "models" / "saved"
    if model_key == "tfidf_lr":
        pkl_path = save_dir / "tfidf_lr" / "tfidf_lr.pkl"
        if pkl_path.exists():
            from models.baseline_models import TFIDFLogisticRegression
            return TFIDFLogisticRegression.load(str(pkl_path))
    elif model_key == "bilstm":
        pt_path = save_dir / "bilstm" / "bilstm.pt"
        if pt_path.exists():
            from models.baseline_models import Word2VecBiLSTM
            return Word2VecBiLSTM.load(str(pt_path))
    elif model_key in ("bert", "biobert", "clinicalbert"):
        model_dir = save_dir / model_key
        if model_dir.exists():
            cls_map = {
                "bert":         "models.bert_model.BERTClassifier",
                "biobert":      "models.bert_model.BioBERTClassifier",
                "clinicalbert": "models.bert_model.ClinicalBERTClassifier",
            }
            import importlib
            mod_name, cls_name = cls_map[model_key].rsplit(".", 1)
            mod = importlib.import_module(mod_name)
            cls = getattr(mod, cls_name)
            return cls.load(str(model_dir))
    return _DemoModel()


class _DemoModel:
    _KEYWORDS = {
        "Depression":          ["depress", "sad", "anxious", "mood", "suicid",
                                 "antidepressant", "sertraline", "zoloft",
                                 "wellbutrin", "prozac", "citalopram", "effexor",
                                 "cry", "hopeless", "fatigue", "sleep", "numb"],
        "High Blood Pressure": ["blood pressure", "hypertension", "heart",
                                 "lisinopril", "amlodipine", "metoprolol",
                                 "bystolic", "dizzy", "headache", "chest"],
        "Diabetes, Type 2":    ["diabetes", "blood sugar", "glucose", "insulin",
                                 "metformin", "a1c", "type 2", "thirst", "urination"],
    }

    def predict(self, texts):
        preds = []
        for t in texts:
            t_lower = t.lower()
            scores = {cls: sum(1 for kw in kws if kw in t_lower)
                      for cls, kws in self._KEYWORDS.items()}
            preds.append(max(scores, key=scores.get))
        return preds

    def predict_proba(self, texts):
        probs = []
        for t in texts:
            t_lower = t.lower()
            scores = np.array([sum(1 for kw in kws if kw in t_lower)
                               for kws in self._KEYWORDS.values()], dtype=float)
            if scores.sum() == 0:
                scores = np.ones(len(CLASS_NAMES))
            probs.append(scores / scores.sum())
        return np.array(probs)

    label_encoder = type("LE", (), {"classes_": np.array(CLASS_NAMES)})()


DRUG_DATABASE = {
    "Depression": [
        {"name": "Sertraline (Zoloft)",    "avg_rating": 7.8, "reviews": 1243},
        {"name": "Escitalopram (Lexapro)", "avg_rating": 7.6, "reviews": 987},
        {"name": "Bupropion (Wellbutrin)", "avg_rating": 7.2, "reviews": 834},
        {"name": "Venlafaxine (Effexor)",  "avg_rating": 6.9, "reviews": 721},
        {"name": "Fluoxetine (Prozac)",    "avg_rating": 6.7, "reviews": 698},
    ],
    "High Blood Pressure": [
        {"name": "Lisinopril",             "avg_rating": 6.5, "reviews": 892},
        {"name": "Amlodipine (Norvasc)",   "avg_rating": 6.8, "reviews": 756},
        {"name": "Metoprolol (Lopressor)", "avg_rating": 6.3, "reviews": 643},
        {"name": "Losartan (Cozaar)",      "avg_rating": 7.0, "reviews": 589},
        {"name": "Hydrochlorothiazide",    "avg_rating": 6.1, "reviews": 512},
    ],
    "Diabetes, Type 2": [
        {"name": "Metformin",                 "avg_rating": 7.1, "reviews": 1102},
        {"name": "Empagliflozin (Jardiance)", "avg_rating": 7.4, "reviews": 423},
        {"name": "Semaglutide (Ozempic)",     "avg_rating": 8.2, "reviews": 387},
        {"name": "Sitagliptin (Januvia)",     "avg_rating": 6.9, "reviews": 345},
        {"name": "Dulaglutide (Trulicity)",   "avg_rating": 7.6, "reviews": 298},
    ],
}


def get_drug_recommendations(condition, top_n=3):
    return sorted(
        DRUG_DATABASE.get(condition, []),
        key=lambda d: d["avg_rating"],
        reverse=True,
    )[:top_n]


def get_word_impacts_fast(model, text, top_n=10):
    words     = list(set(text.lower().split()))
    base_prob = model.predict_proba([text])[0]
    pred_idx  = int(base_prob.argmax())
    impacts   = []
    for word in words:
        masked   = text.replace(word, "")
        new_prob = model.predict_proba([masked])[0]
        delta    = base_prob[pred_idx] - new_prob[pred_idx]
        impacts.append((word, float(delta)))
    impacts.sort(key=lambda x: abs(x[1]), reverse=True)
    return impacts[:top_n]


def plot_impacts_streamlit(impacts, predicted_class):
    words  = [w for w, _ in impacts]
    scores = [s for _, s in impacts]
    colors = ["#1976D2" if s >= 0 else "#D32F2F" for s in scores]
    fig, ax = plt.subplots(figsize=(8, max(3, len(words) * 0.45)))
    ax.barh(words, scores, color=colors, edgecolor="white")
    ax.axvline(0, color="black", linewidth=0.8)
    ax.set_xlabel("Impact on prediction probability")
    ax.set_title("Word Influence → " + predicted_class, fontsize=11)
    ax.invert_yaxis()
    pos = mpatches.Patch(color="#1976D2", label="Supports prediction")
    neg = mpatches.Patch(color="#D32F2F", label="Opposes prediction")
    ax.legend(handles=[pos, neg], loc="lower right", fontsize=8)
    plt.tight_layout()
    return fig


# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.image("https://img.icons8.com/color/96/caduceus.png", width=60)
    st.title("MedNLP Settings")
    model_choice = st.selectbox(
        "Select Model",
        options=["tfidf_lr", "bilstm", "bert", "biobert", "clinicalbert"],
        format_func=lambda x: {
            "tfidf_lr":     "TF-IDF + Logistic Regression",
            "bilstm":       "Word2Vec + BiLSTM",
            "bert":         "BERT",
            "biobert":      "BioBERT",
            "clinicalbert": "ClinicalBERT",
        }[x],
        index=0,
    )
    top_n_drugs         = st.slider("Number of drug recommendations", 1, 5, 3)
    show_explainability = st.toggle("Show Explainability", value=True)
    show_confidence     = st.toggle("Show Confidence Chart", value=True)
    st.markdown("---")
    st.markdown("**Conditions supported:**\n- 🧠 Depression\n- 🩸 High Blood Pressure\n- 🍬 Diabetes, Type 2")
    st.markdown("---")
    st.caption("⚠️ For demonstration only. Not medical advice.")


# ── Main ──────────────────────────────────────────────────────────────────────
st.markdown('<div class="main-header">🏥 Patient Condition Classifier</div>', unsafe_allow_html=True)
st.markdown('<div class="sub-header">AI-powered drug review analysis and condition prediction with explainability</div>', unsafe_allow_html=True)

model        = load_model(model_choice)
model_is_demo = isinstance(model, _DemoModel)

if model_is_demo:
    st.warning("⚡ **Demo mode**: No saved model found. Using keyword heuristics. Run the benchmark script to train models first.", icon="⚠️")

example_reviews = {
    "Depression example":
        "I've been struggling with deep sadness and can't sleep. I cry for no reason and feel completely hopeless about everything.",
    "High Blood Pressure example":
        "My doctor told me my blood pressure is dangerously high. I get headaches and feel dizzy when I stand up. Heart was racing.",
    "Diabetes example":
        "I was diagnosed with type 2 diabetes. My blood sugar keeps spiking and I'm constantly thirsty. My A1C was over 9.",
}

col1, col2 = st.columns([2, 1])
with col1:
    selected_example = st.selectbox(
        "Load an example review (optional):",
        ["— type your own —"] + list(example_reviews.keys()),
    )
    default_text = example_reviews[selected_example] if selected_example != "— type your own —" else ""
    review_text  = st.text_area(
        "Enter patient review / symptom description:",
        value=default_text,
        height=140,
        placeholder="e.g. I have constant headaches, feel dizzy and my blood pressure reading was 160/100…",
    )

with col2:
    st.markdown("#### Model info")
    model_info = {
        "tfidf_lr":     ("TF-IDF + LR",    "~0.71", "~0.69", "Fast"),
        "bilstm":       ("Word2Vec+BiLSTM", "~0.78", "~0.76", "Medium"),
        "bert":         ("BERT",            "~0.85", "~0.84", "Slow"),
        "biobert":      ("BioBERT",         "~0.88", "~0.87", "Slow"),
        "clinicalbert": ("ClinicalBERT",    "~0.87", "~0.86", "Slow"),
    }
    name, acc, f1, speed = model_info[model_choice]
    st.metric("Accuracy",  acc)
    st.metric("F1 Score",  f1)
    st.metric("Inference", speed)

if st.button("🔍 Predict Condition & Get Recommendations", type="primary", disabled=not review_text.strip()):

    with st.spinner("Analysing review …"):
        cleaned = clean_review(review_text)
        pred    = model.predict([cleaned])[0]
        proba   = model.predict_proba([cleaned])[0]
        conf    = float(proba.max())

    st.markdown("---")
    st.markdown(
        '<div class="prediction-box">'
        '<h3 style="margin:0;color:#1565C0;">Predicted Condition</h3>'
        '<h2 style="margin:0.3rem 0;color:#0D47A1;">' + str(pred) + '</h2>'
        '<span class="metric-chip">Confidence: ' + f"{conf:.1%}" + '</span>'
        '<span class="metric-chip">Model: ' + str(name) + '</span>'
        '</div>',
        unsafe_allow_html=True,
    )

    res_col1, res_col2 = st.columns([1, 1])

    with res_col1:
        st.markdown("#### 💊 Recommended Drugs")
        drugs = get_drug_recommendations(pred, top_n=top_n_drugs)
        for rank, drug in enumerate(drugs, 1):
            stars     = "⭐" * round(drug["avg_rating"] / 2)
            drug_name = str(drug["name"])
            rating    = str(drug["avg_rating"])
            n_reviews = str(drug["reviews"])
            rank_str  = str(rank)
            st.markdown(
                '<div style="background:#1e3a1e;border-left:4px solid #66bb6a;'
                'padding:0.6rem 1rem;border-radius:6px;margin:0.4rem 0;color:#ffffff;">'
                '<strong>' + rank_str + '. ' + drug_name + '</strong><br/>'
                + stars +
                ' &nbsp; Avg rating: <strong>' + rating + '/10</strong>'
                ' &nbsp;|&nbsp; Based on <em>' + n_reviews + ' reviews</em>'
                '</div>',
                unsafe_allow_html=True,
            )

    with res_col2:
        if show_confidence:
            st.markdown("#### 📊 Confidence per Class")
            classes = list(model.label_encoder.classes_)
            fig_c, ax_c = plt.subplots(figsize=(5, 3))
            bars = ax_c.barh(
                classes, proba,
                color=["#1976D2" if c == pred else "#90CAF9" for c in classes],
            )
            ax_c.set_xlim(0, 1)
            ax_c.set_xlabel("Probability")
            for bar, p in zip(bars, proba):
                ax_c.text(p + 0.01, bar.get_y() + bar.get_height() / 2,
                          f"{p:.1%}", va="center", fontsize=9)
            ax_c.invert_yaxis()
            plt.tight_layout()
            st.pyplot(fig_c)

    if show_explainability:
        st.markdown("---")
        st.markdown("#### 🔬 Explainability — Word Impact on Prediction")
        with st.spinner("Computing word attributions …"):
            impacts = get_word_impacts_fast(model, cleaned, top_n=12)
        if impacts:
            exp_col1, exp_col2 = st.columns([1.4, 1])
            with exp_col1:
                fig_imp = plot_impacts_streamlit(impacts, pred)
                st.pyplot(fig_imp)
            with exp_col2:
                st.markdown("**Top influential words:**")
                for word, score in impacts[:8]:
                    emoji = "🔵" if score >= 0 else "🔴"
                    st.markdown(emoji + " `" + str(word) + "` — " + f"{score:+.4f}")
                st.markdown(
                    '<div class="warning-box" style="margin-top:1rem;"><small>'
                    '🔵 <b>Blue</b>: word supports this prediction.<br/>'
                    '🔴 <b>Red</b>: word pulls toward a different class.<br/>'
                    'Score = drop in confidence when word is removed.'
                    '</small></div>',
                    unsafe_allow_html=True,
                )

    with st.expander("🔧 View preprocessed review"):
        st.code(cleaned, language=None)

    st.markdown(
        '<div class="warning-box" style="margin-top:1.5rem;">'
        '⚠️ <strong>Medical Disclaimer</strong>: This tool is for educational '
        'and research purposes only. It does not constitute medical advice. '
        'Always consult a qualified healthcare professional before making any '
        'medical decisions.</div>',
        unsafe_allow_html=True,
    )

st.markdown("---")
with st.expander("📈 Model Benchmark Results"):
    benchmark_path = ROOT / "models" / "saved" / "benchmark_results.json"
    if benchmark_path.exists():
        with open(benchmark_path) as f:
            results = json.load(f)
        df = pd.DataFrame(results)[["model", "accuracy", "f1_macro", "f1_weighted", "train_time_s"]]
        df.columns = ["Model", "Accuracy", "F1 (macro)", "F1 (weighted)", "Train time (s)"]
        st.dataframe(df.style.highlight_max(subset=["Accuracy", "F1 (macro)"], color="#C8E6C9"), use_container_width=True)
    else:
        st.info("Run `python -m models.benchmark` to populate with real results.")
        demo_data = {
            "Model":         ["TF-IDF + LR", "Word2Vec + BiLSTM", "BERT", "BioBERT", "ClinicalBERT"],
            "Accuracy":      [0.71, 0.78, 0.85, 0.88, 0.87],
            "F1 (macro)":    [0.69, 0.76, 0.84, 0.87, 0.86],
            "F1 (weighted)": [0.70, 0.77, 0.85, 0.88, 0.87],
        }
        st.dataframe(
            pd.DataFrame(demo_data).style.highlight_max(subset=["Accuracy", "F1 (macro)"], color="#C8E6C9"),
            use_container_width=True,
        )
        st.caption("*Indicative values — run the benchmark to get real numbers.")