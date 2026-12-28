import pickle

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

st.set_page_config(page_title="Fraud Detection Console", page_icon="🛡️", layout="wide")

GREEN, AMBER, RED, CYAN, GRID = "#34D399", "#FBBF24", "#FB7185", "#22D3EE", "rgba(148,163,184,.14)"
FEATURES = ["Time"] + [f"V{i}" for i in range(1, 29)] + ["Amount"]

# Illustrative values written for the demo. They are not real transactions.
PRESETS = {
    "🟢 Everyday purchase": {"Time": 50000, "Amount": 45.0},
    "🟡 Unusual pattern": {"Time": 40000, "Amount": 180.0, "V4": 1.0, "V14": -0.5},
    "🔴 Fraud-like pattern": {"Time": 40000, "Amount": 320.0, "V3": -4.0, "V4": 4.0, "V10": -5.0,
                             "V11": 3.0, "V12": -6.0, "V14": -8.0, "V17": -5.0},
}
SLIDERS = ["V4", "V8", "V10", "V12", "V14", "V21"]

st.markdown("""
<style>
[data-testid="stAppViewContainer"] {background:
  radial-gradient(circle at 12% 0%, rgba(34,211,238,.20), transparent 36%),
  radial-gradient(circle at 90% 10%, rgba(251,113,133,.18), transparent 34%),
  linear-gradient(rgba(148,163,184,.05) 1px, transparent 1px) 0 0/38px 38px,
  linear-gradient(90deg, rgba(148,163,184,.05) 1px, transparent 1px) 0 0/38px 38px,
  #070A12;}
[data-testid="stHeader"] {background: transparent;}
.block-container {max-width: 1200px; padding-top: 3rem;}
.hero {padding: .5rem 0 1.6rem;}
.pill {display: inline-block; padding: .3rem .9rem; border-radius: 99px; font-size: .78rem; color: #A5F3FC;
       border: 1px solid rgba(34,211,238,.45); background: rgba(34,211,238,.09);}
.hero h1 {font-size: clamp(2rem, 5vw, 3.4rem); line-height: 1.12; margin: .9rem 0 .5rem; color: #fff;}
.hero h1 .grad {font-style: normal; background: linear-gradient(90deg, #22D3EE, #A78BFA, #FB7185);
               -webkit-background-clip: text; -webkit-text-fill-color: transparent;}
.hero p {color: #9DAEC7; max-width: 660px; margin: 0;}
.grid {display: grid; grid-template-columns: repeat(auto-fit, minmax(170px, 1fr)); gap: .8rem; margin: .5rem 0 1.2rem;}
.card {background: rgba(17,24,39,.82); border: 1px solid rgba(148,163,184,.18); border-radius: 16px; padding: 1rem 1.1rem;}
.card small {color: #9DAEC7; text-transform: uppercase; letter-spacing: .08em; font-size: .68rem;}
.card b {display: block; font-size: 1.8rem; color: #fff;}
.verdict {border-radius: 18px; padding: 1.3rem; border: 1px solid; text-align: center;}
.verdict b {display: block; font-size: 1.9rem;}
.footer {text-align: center; color: #7F90AB; font-size: .85rem; padding-top: 2rem;}
.footer a {color: #67E8F9;}
</style>
""", unsafe_allow_html=True)


@st.cache_resource
def load_model():
    with open("fraud_model.pkl", "rb") as handle:
        return pickle.load(handle)


model = load_model()


def score(frame):
    return model.predict_proba(frame[FEATURES])[:, 1]


def style(fig, height):
    fig.update_layout(height=height, margin=dict(l=10, r=30, t=30, b=10), paper_bgcolor="rgba(0,0,0,0)",
                      plot_bgcolor="rgba(0,0,0,0)", font=dict(color="#E5EDF7"), showlegend=False)
    fig.update_xaxes(gridcolor=GRID)
    fig.update_yaxes(gridcolor=GRID)
    st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})


def cards(items):
    html = "".join(f'<div class="card"><small>{label}</small><b>{value}</b></div>' for label, value in items)
    st.markdown(f'<div class="grid">{html}</div>', unsafe_allow_html=True)


def apply_preset():
    values = {name: 0.0 for name in FEATURES}
    values.update(PRESETS[st.session_state.preset])
    for name in FEATURES:
        st.session_state[f"f_{name}"] = float(values[name])


if "f_Amount" not in st.session_state:
    st.session_state.preset = list(PRESETS)[0]
    apply_preset()
# keep values when a widget is not drawn on this run
for name in FEATURES:
    st.session_state[f"f_{name}"] = st.session_state[f"f_{name}"]

with st.sidebar:
    st.header("🛡️ Controls")
    threshold = st.slider("Alert threshold", 0.05, 0.95, 0.50, 0.05,
                          help="Lower values flag more transactions, with more false alarms.")
    st.caption("Model: Logistic Regression trained on an undersampled set of card transactions.")

st.markdown("""
<div class="hero">
  <div class="pill">● Machine learning risk console</div>
  <h1>Credit Card <em class="grad">Fraud Detection</em></h1>
  <p>Score a transaction, see which features pushed the decision, and test whole files of transactions.</p>
</div>
""", unsafe_allow_html=True)

tab_one, tab_batch, tab_model = st.tabs(["🔎 Analyze transaction", "📂 Batch scan", "🧠 Model insights"])

with tab_one:
    st.selectbox("Load a demo scenario", list(PRESETS), key="preset", on_change=apply_preset)
    st.caption("Demo scenarios are illustrative values, not real transactions.")
    left, right = st.columns([1, 1.1], gap="large")
    with left:
        a, b = st.columns(2)
        a.number_input("Amount", min_value=0.0, step=10.0, key="f_Amount")
        b.number_input("Time (seconds since first record)", min_value=0.0, step=1000.0, key="f_Time")
        for i, name in enumerate(SLIDERS):
            (a if i % 2 == 0 else b).slider(name, -15.0, 15.0, step=0.1, key=f"f_{name}")
        with st.expander("All other features (V1 to V28)"):
            columns = st.columns(3)
            for i, name in enumerate(n for n in FEATURES[1:-1] if n not in SLIDERS):
                columns[i % 3].number_input(name, step=0.5, key=f"f_{name}")

    current = pd.DataFrame([{name: st.session_state[f"f_{name}"] for name in FEATURES}])
    probability = float(score(current)[0])
    colour, title, action = (
        (RED, "🚨 FLAGGED", "Hold the transaction and verify with the cardholder.") if probability >= threshold else
        (AMBER, "⚠️ WATCH", "Below the alert line, but worth monitoring.") if probability >= threshold / 2 else
        (GREEN, "✅ CLEARED", "No alert at the current threshold."))
    with right:
        style(go.Figure(go.Indicator(
            mode="gauge+number", value=probability * 100, number={"suffix": "%", "valueformat": ".1f"},
            title={"text": "Model fraud score"},
            gauge={"axis": {"range": [0, 100]}, "bar": {"color": colour}, "bgcolor": "#111827", "borderwidth": 0,
                   "threshold": {"line": {"color": "#fff", "width": 3}, "value": threshold * 100}})), 280)
        st.markdown(f'<div class="verdict" style="border-color:{colour};background:{colour}18">'
                    f'<b style="color:{colour}">{title}</b>{action}</div>', unsafe_allow_html=True)

    st.subheader("Why this score?")
    effect = pd.Series(model.coef_[0] * current.iloc[0].to_numpy(), index=FEATURES)
    effect = effect[effect.abs() > 0.01]
    effect = effect.reindex(effect.abs().sort_values().index).tail(8)
    if effect.empty:
        st.info("No feature is moving the score much.")
    else:
        style(go.Figure(go.Bar(x=effect.values, y=effect.index, orientation="h",
                               marker_color=[RED if v > 0 else GREEN for v in effect])), 320)
        st.caption("Red pushes towards fraud, green towards normal. Values are contributions to the model's log-odds.")

with tab_batch:
    st.write("Upload a CSV with the columns `Time`, `V1` to `V28` and `Amount`. "
             "If it also has a `Class` column (1 = fraud), the app measures performance.")
    sample = pd.DataFrame([{**{n: 0.0 for n in FEATURES}, **values} for values in PRESETS.values()])[FEATURES]
    st.download_button("Download sample CSV", sample.to_csv(index=False), "sample_transactions.csv", "text/csv")
    file = st.file_uploader("Transactions CSV", type="csv")
    if file is not None:
        try:
            data = pd.read_csv(file)
            probabilities = score(data)
        except (KeyError, ValueError) as error:
            st.error(f"Could not score this file. Check the column names and values. Details: {error}")
        else:
            flagged = probabilities >= threshold
            cards([("Transactions", f"{len(data):,}"), ("Flagged", f"{flagged.sum():,}"),
                   ("Amount flagged", f"{data.loc[flagged, 'Amount'].sum():,.2f}")])
            if "Class" in data:
                actual = data["Class"] == 1
                tp, fp = int((flagged & actual).sum()), int((flagged & ~actual).sum())
                fn = int((~flagged & actual).sum())
                cards([("Precision", f"{tp / (tp + fp):.1%}" if tp + fp else "n/a"),
                       ("Recall", f"{tp / (tp + fn):.1%}" if tp + fn else "n/a"),
                       ("False alarms", f"{fp:,}"), ("Missed frauds", f"{fn:,}")])
                st.caption("Rows that were used in training will make these numbers look better than they are.")
            result = data.assign(**{"Fraud score (%)": (probabilities * 100).round(2),
                                    "Flagged": np.where(flagged, "Yes", "No")})
            result = result.sort_values("Fraud score (%)", ascending=False)
            st.subheader("Highest-risk transactions")
            st.dataframe(result[["Fraud score (%)", "Flagged", "Time", "Amount"]].head(100),
                         width="stretch", hide_index=True)
            st.download_button("Download all results", result.to_csv(index=False), "fraud_scores.csv", "text/csv")

with tab_model:
    st.subheader("Why accuracy misleads")
    cards([("Transactions in dataset", "284,807"), ("Fraud cases", "492"), ("Fraud share", "0.17%"),
           ("Accuracy if nothing is flagged", "99.83%")])
    st.write("The first model, trained on the imbalanced data, was 99.9% accurate but caught only "
             "**51 of 98** test frauds (52% recall, 80% precision).")
    st.write("After undersampling to 492 fraud and 492 normal transactions, the project reports about "
             "**90% recall and 91% precision** on a balanced test split.")
    st.warning("Precision measured on balanced data does not carry over to real traffic, where fraud is rare. "
               "Expect many more false alarms per real fraud.")
    st.subheader("Largest model weights")
    weights = pd.Series(model.coef_[0], index=FEATURES)
    weights = weights.reindex(weights.abs().sort_values().index).tail(12)
    style(go.Figure(go.Bar(x=weights.values, y=weights.index, orientation="h",
                           marker_color=[RED if v > 0 else CYAN for v in weights])), 420)
    st.caption("V1 to V28 are anonymised components, so they have no business meaning. "
               "Features were not scaled, so weights are not a strict importance ranking.")

st.markdown('<div class="footer">Built by <b>Ojas Savkar</b> · '
            '<a href="https://github.com/Ojas4git/Credit-Card-Fraud-Detection">Source on GitHub</a><br>'
            'Educational project. Not for real payment decisions.</div>', unsafe_allow_html=True)
