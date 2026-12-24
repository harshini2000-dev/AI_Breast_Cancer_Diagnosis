import os

import pandas as pd
import streamlit as st
from dotenv import load_dotenv

from model import load_split, final_model

load_dotenv()  # reads .env on your computer

st.set_page_config(page_title="Breast Cancer ML + RAG", layout="wide")
st.subheader("AI-Powered Breast Cancer Classification and Information Assistant")
st.badge("⚠️ For research and educational purposes only. Not a medical diagnosis.", color="orange")
MEANINGS = {
    "radius": "size of the cell nucleus (centre to edge)",
    "texture": "how uneven the shading is",
    "perimeter": "distance around the outline",
    "area": "space the nucleus covers",
    "smoothness": "how much the radius changes from point to point",
    "compactness": "how far the shape is from a neat circle",
    "concavity": "how deep the dents in the outline are",
    "concave points": "how many dents the outline has",
    "symmetry": "how alike the two halves are",
    "fractal dimension": "how jagged the outline is",
}


def meaning(feature):
    """Turn a name like 'worst area' into a plain-English explanation."""
    for name, text in MEANINGS.items():
        if feature == f"mean {name}":
            return f"Average: {text}"
        if feature == f"{name} error":
            return f"Uncertainty in the average: {text}"
        if feature == f"worst {name}":
            return f"Largest values: {text}"
    return ""


@st.cache_resource
def get_model():
    X_train, X_test, y_train, y_test = load_split()
    return final_model().fit(X_train, y_train), X_test, y_test


@st.cache_resource
def get_store():
    from rag import build_index
    return build_index()


predict_tab, ask_tab = st.tabs(["Check a patient", "Ask a question"])

with predict_tab:
    model, X_test, y_test = get_model()

    st.subheader("Try the model on an example patient")
    st.write("These patients are real records that the model did not see while learning.")

    number = st.selectbox(
        "Choose a patient",
        range(1, len(X_test) + 1),
        format_func=lambda n: f"Patient {n}",
        width=300
    )
    row = X_test.iloc[[number - 1]]

    left_col, right_col = st.columns([5, 5], gap="medium")

    # Left side: Compact metrics
    with left_col:
        st.write("**Some of this patient's cell measurements**")
        shown = {
            "Cell size (radius)": "mean radius",
            "Surface roughness (texture)": "mean texture",
            "Dents in the outline (concavity)": "mean concavity"
        }
        for column, (label, name) in zip(st.columns(3), shown.items()):
            column.metric(label, f"{row[name].iloc[0]:.2f}", border=True)

        if st.button("Check this patient", type="primary"):
            chance = model.predict_proba(row)[0, 1]
            predicted = int(chance >= 0.5)
            actual = int(y_test.iloc[number - 1])

            if predicted:
                st.error("Model says: Cancer (the medical word is malignant)")
            else:
                st.success("Model says: Not cancer (the medical word is benign)")
            st.write(f"Chance of cancer estimated by the model: **{chance:.0%}**")

            real = "Cancer" if actual else "Not cancer"
            verdict = "The model was right." if predicted == actual else "The model was wrong."
            st.info(f"Doctor's diagnosis: {real}. {verdict}")

    # Right side: 30 measurements expander
    with right_col:
        st.write("")
        with st.expander("See all 30 measurements the model uses"):
            display_df = row.T.reset_index()
            display_df.columns = ["Feature", "Value"]
            display_df["Meaning"] = display_df["Feature"].map(meaning)

            st.dataframe(
                display_df,
                height=400,  # Keeps the table from making the page overly tall when expanded
                width="stretch",
                hide_index=True,
                column_config={
                    "Feature": st.column_config.TextColumn("Feature", width="medium"),
                    "Value": st.column_config.NumberColumn("Value", width="small"),
                    "Meaning": st.column_config.TextColumn("Meaning", width="large")
                }
            )


        with st.expander("What matters most to the model"):
            # Scaled inputs, so bigger coefficient = stronger influence
            weights = pd.Series(model[-1].coef_[0], index=X_test.columns)
            top = weights.loc[weights.abs().sort_values(ascending=False).index].head(10)
            chart_df = pd.DataFrame({
                "Feature": top.index,
                "Influence": top.abs().values,
                "Higher value points to": ["Cancer" if w > 0 else "Not cancer" for w in top],
            })
            st.bar_chart(chart_df, x="Feature", y="Influence", color="Higher value points to",
                         horizontal=True, sort="-Influence")
            st.caption("This is the same for every patient. It shows what the model relies on, "
                       "not what causes cancer. Many measurements move together, "
                       "so do not read too much into the exact order.")


EXAMPLES = [
    "What are the symptoms of breast cancer?",
    "Who should get screened for breast cancer?",
    "What is a mammogram?",
    "What is a biopsy?",
]


def use_example(text):
    st.session_state.question = text


with ask_tab:
    left, right = st.columns([2, 1])

    with right:
        st.write("**Example questions**")
        for example in EXAMPLES:
            st.button(example, on_click=use_example, args=(example,), width="stretch")

    with left:
        question = st.text_input("Ask about breast cancer", key="question")
        if question:
            key = os.getenv("GEMINI_API_KEY")
            if not key:
                try:  # Streamlit Cloud secrets
                    key = st.secrets["GEMINI_API_KEY"]
                except (KeyError, FileNotFoundError):
                    pass
            store = get_store()
            if not key:
                st.error("Add GEMINI_API_KEY to your .env file or the app secrets.")
            elif store is None:
                st.error("Add at least one PDF to the docs folder.")
            else:
                from rag import answer
                with st.spinner("Looking through the guides..."):
                    text, _ = answer(store, question, key)
                st.write(text)