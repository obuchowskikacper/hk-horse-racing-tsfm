import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:  # streamlit runs this file as a script
    sys.path.insert(0, str(ROOT))

import altair as alt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

from src.app import predict_race as engine  # noqa: E402
from src.config import FIG_DIR, METRICS_DIR  # noqa: E402
from src.data.build_database import CLASS_LEVEL  # noqa: E402
from src.features.build_dataset import GOING_ORD  # noqa: E402
from src.partynice import predict as partynice  # noqa: E402

st.set_page_config(page_title="Horse Race Predictor", page_icon="🏇", layout="wide")
BLUE, ORANGE, GREY = "#2a78d6", "#eb6834", "#8a8985"
PHOTO = ROOT / "assets" / "partynice_2026-11-11.jpg"  # optional photo from the race day


@st.cache_resource(show_spinner="Loading database and model ...")
def ctx():
    return engine.context()


@st.cache_data(show_spinner="Predicting the Partynice meeting ...")
def partynice_results():
    races, pred = partynice.predict_meeting()
    summary, total = partynice.summarise(races, pred)
    return races, pred, summary, total


def pct(v):
    return f"{v:.1%}"


def win_chart(out, label_col="horse", highlight=None):
    d = out.reset_index(drop=True).reset_index(names="rank")
    d["actual winner"] = d[label_col] == highlight
    color = alt.condition(alt.datum["actual winner"], alt.value(ORANGE), alt.value(BLUE))  # orange = actual winner
    return (alt.Chart(d).mark_bar(cornerRadiusEnd=4)
            .encode(x=alt.X("P(win):Q", axis=alt.Axis(format="%"), title="P(win)"),
                    y=alt.Y(f"{label_col}:N", sort=alt.SortField("rank"), title=None), color=color,
                    tooltip=[label_col, alt.Tooltip("P(win):Q", format=".1%"), alt.Tooltip("P(top3):Q", format=".1%")])
            .properties(height=28 * len(d) + 30))


def show_result(out, replay):
    fav = out.iloc[0]
    c1, c2, c3 = st.columns(3)
    c1.metric("Predicted winner", fav.horse, f"P(win) {fav['P(win)']:.0%}")
    c2.metric("Runners", len(out))
    winner = None
    if replay:
        pos = out.actual_pos.fillna(len(out) + 1)
        sp = np.corrcoef(np.arange(len(out)), pos.rank())[0, 1]
        c3.metric("Our #1 finished", "DNF" if pos.iloc[0] > len(out) else int(pos.iloc[0]), f"rank correlation {sp:+.2f}")
        w = out[out.actual_pos == 1]
        winner = w.horse.iloc[0] if len(w) else None
    show = out.rename(columns={"pred_PI": "forecast PI", "starts_in_db": "past starts"})
    if replay:
        show["actual_pos"] = show.actual_pos.map(lambda v: "DNF" if pd.isna(v) else int(v))
        show = show.rename(columns={"actual_pos": "actual position"})
    st.dataframe(show.style.format({"P(win)": "{:.1%}", "P(top3)": "{:.1%}", "forecast PI": "{:+.2f}"}),
                 width="stretch", height=35 * (len(show) + 1) + 3)
    st.caption("Win chance of every horse, from 20,000 simulated races (forecast + the model's typical error)"
               + ("; orange = the actual winner" if winner else ""))
    st.altair_chart(win_chart(out, highlight=winner), width="stretch")


def tab_new_race(df):
    a, b, cc = st.columns(3)
    date = a.date_input("Race date", pd.Timestamp("2026-11-22"))
    venue = a.selectbox("Venue", ["ST", "HV"], format_func={"ST": "Sha Tin", "HV": "Happy Valley"}.get)
    distance = b.selectbox("Distance [m]", sorted(df.distance.unique()), index=1)
    surface = b.selectbox("Surface", ["TURF", "AWT"], format_func={"TURF": "Turf", "AWT": "All-weather"}.get)
    going = cc.selectbox("Going", list(GOING_ORD), index=list(GOING_ORD).index("GOOD"))
    race_class = cc.selectbox("Class", list(CLASS_LEVEL), index=list(CLASS_LEVEL).index("Class 4"))
    st.write("**Runners**: horse as HKJC code (e.g. H321) or name, weight in lbs. Edit, add or delete rows.")
    example = pd.read_csv(ROOT / "data" / "examples" / "example_race.csv")
    runners = st.data_editor(example, num_rows="dynamic", width="stretch", column_config={
        "jockey": st.column_config.SelectboxColumn(options=sorted(df.jockey.dropna().unique())),
        "trainer": st.column_config.SelectboxColumn(options=sorted(df.trainer.dropna().unique())),
        "draw": st.column_config.NumberColumn(min_value=1, max_value=14, step=1),
        "weight": st.column_config.NumberColumn(min_value=100, max_value=140, step=1)})
    if st.button("Predict", type="primary"):
        r = runners.dropna(subset=["horse", "draw", "weight", "jockey", "trainer"])
        if len(r) < 2:
            st.error("Enter at least two complete runners.")
            return
        with st.spinner("Forecasting ..."):
            out = engine.predict_new(str(date), venue, distance, surface, going, race_class, r)
        unknown = out[out.starts_in_db == 0].horse.tolist()
        if unknown:
            st.info("No starts in the database (treated as debutants): " + ", ".join(map(str, unknown)))
        show_result(out, replay=False)


def tab_replay(df):
    test = df[df.split == "test"]
    dates = sorted(test.date.dt.date.unique(), reverse=True)
    d = st.selectbox("Meeting (test season 2025/26, never used for training)", dates)
    races = (test[test.date.dt.date == d].groupby("race_id")
             .agg(cls=("race_class", "first"), dist=("distance", "first"), surf=("surface", "first")).reset_index())
    rid = st.selectbox("Race", races.race_id, format_func=lambda x: f"Race {int(x[-2:])} · " + " · ".join(
        map(str, races.set_index("race_id").loc[x, ["cls", "dist", "surf"]])))
    show_result(engine.predict_replay(rid), replay=True)


def form_text(form, n=8):
    tag = {"flat": "", "hurdle": "p", "steeplechase": "s"}
    return "-".join(f"{f['pos'] or 0}{tag[f['discipline']]}" for f in form[-n:]) or "debut"


def tab_partynice():
    races, pred, summary, total = partynice_results()
    st.subheader("Live test: Wrocław-Partynice, 11 November 2026 (season closing day, 8 races)")
    st.caption("Pre-race information only: form figures from the official race programme, weights and days since the last "
               "start. The model was trained on Hong Kong races and never saw Polish data (positions-only LSTM, see 'How it works').")
    c = st.columns(4)
    c[0].metric("Winners picked by our model", f"{total['model_winners']} / {total['races']}")
    c[1].metric("Our pick finished in the top 3", f"{total['model_top3']} / {total['races']}")
    c[2].metric("Random guess (expected)", f"{total['random_winners_expected']:.1f} / {total['races']}")
    c[3].metric("Programme experts ★ (expected)", f"{total['stars_winners_expected']:.1f} / {total['races']}")
    if PHOTO.exists():
        st.image(str(PHOTO), caption="Partynice, 11.11.2026", width=520)
    s = summary.copy()
    s["our pick"] = s.model_pick + " (" + s.model_pick_p_win.map(pct) + ")"
    s["our pick finished"] = s.model_pick_pos.astype(str)
    s["winner (our rank)"] = s.winner + " (#" + s.winner_model_rank.astype(str) + ")"
    s["race"] = s.race_no.astype(str) + ". " + s.race.str.replace("Nagroda ", "") + " · " + s.distance.astype(str) + " m " + s.discipline
    st.dataframe(s[["race", "runners", "our pick", "our pick finished", "winner (our rank)", "stars_top"]]
                 .rename(columns={"stars_top": "experts' top rated (★)"}), hide_index=True, width="stretch")
    no = st.selectbox("Race details", races.race_no, format_func=lambda n: s.set_index("race_no").loc[n, "race"])
    r = pred[pred.race_no == no].sort_values("model_rank")
    show = pd.DataFrame({"our rank": r.model_rank, "horse": r.horse, "form (latest last)": r.form.map(form_text),
                         "days since last start": r.days_since_last.map(lambda v: "debut" if pd.isna(v) else str(int(v))),
                         "weight [kg]": r.weight, "experts ★": r.stars.map(lambda k: "★" * int(k)),
                         "P(win)": r.p_win, "P(top3)": r.p_top3,
                         "actual position": [("DNF" if st_ == "dnf" else str(int(p))) for st_, p in zip(r.status, r.finish_pos)]})
    st.dataframe(show.style.format({"P(win)": "{:.1%}", "P(top3)": "{:.1%}", "weight [kg]": "{:g}"}), hide_index=True, width="stretch")
    win = r[r.finish_pos == 1].horse.iloc[0]
    st.caption("Win chance from 20,000 simulated races; orange = the actual winner")
    st.altair_chart(win_chart(r.rename(columns={"p_win": "P(win)", "p_top3": "P(top3)"}), highlight=win), width="stretch")
    st.caption("Form: p = hurdle race, s = steeplechase, 0 = did not finish. In jump races the model reads the horse's jump "
               "starts (flat starts in flat races) when it has at least two of them.")


def tab_results():
    lb = pd.read_csv(METRICS_DIR / "leaderboard.csv")
    t = lb[lb.split == "test"][["model", "family", "winner_hit", "top3_hit", "spearman", "mae"]]
    t = t.sort_values("spearman", ascending=False).reset_index(drop=True)
    t["mae"] = t.mae.map(lambda v: "–" if pd.isna(v) else f"{v:.3f}")  # the market has no PI forecast
    st.subheader("All models on the test season 2025/26 (750 races)")
    st.dataframe(t.style.format({"winner_hit": "{:.1%}", "top3_hit": "{:.1%}", "spearman": "{:.3f}"}),
                 hide_index=True, width="stretch", height=420)
    for name, cap in [("model_comparison.png", "Winner hit-rate and rank correlation of every model"),
                      ("market_vs_model.png", "Our best model vs the betting market (final win odds)")]:
        if (FIG_DIR / name).exists():
            st.image(str(FIG_DIR / name), caption=cap)
    m = json.loads((METRICS_DIR / "market_comparison.json").read_text())
    st.markdown(f"- Same top pick as the market favourite in **{m['agreement']['share_same_pick']:.0%}** of races; then it wins "
                f"{m['agreement']['hit_when_agree']:.0%} of the time.\n"
                f"- Flat 1-unit bet on our pick: return **{m['model']['roi_flat_bet']:+.1%}**; on the favourite "
                f"{m['market']['roi_flat_bet']:+.1%} (bookmaker margin {m['takeout']:.1%}). No strategy beats the margin.\n"
                f"- Mixing our probabilities into the market's gives the model weight {m['blend']['b_model']:.1f}: the odds already contain what our model knows.")
    st.subheader("Fine-tuning Chronos-2 (every run)")
    sw = pd.read_csv(METRICS_DIR / "finetune_sweeps.csv")
    sw = sw[["run", "setting", "mode", "lr", "fraction", "train_horses", "best_val_loss", "train_min", "test_winner_hit", "test_spearman", "test_mae"]]
    st.dataframe(sw.style.format({"lr": "{:g}", "fraction": "{:.0%}", "best_val_loss": "{:.4f}", "train_min": "{:.0f}",
                                  "test_winner_hit": "{:.1%}", "test_spearman": "{:.3f}", "test_mae": "{:.3f}"}),
                 hide_index=True, width="stretch")
    if (FIG_DIR / "finetune_long.png").exists():
        st.image(str(FIG_DIR / "finetune_long.png"),
                 caption="Longer full fine-tuning (best at step 600, stopped at 1,200) vs the 300-step run and the LSTM")


def tab_how():
    st.graphviz_chart("""digraph {rankdir=LR; node [shape=box, style="rounded,filled", fillcolor="#eef4fc", color="#2a78d6", fontname="Helvetica", fontsize=11];
        a [label="HKJC results\\n2020-2026\\n62,914 starts"]; b [label="SQLite database\\n+ cleaning"]; c [label="Performance index\\n(speed vs par)"];
        d [label="One time series\\nper horse"]; e [label="Models: naive, XGBoost,\\nRNN/LSTM/TCN,\\nfoundation models"]; f [label="Fine-tuning\\n(Chronos-2: LoRA / full)"];
        g [label="Evaluation on\\n2025/26 season"]; h [label="App: LSTM in NumPy\\n+ race simulation"];
        a -> b -> c -> d -> e -> g -> h; e -> f -> g}""")
    st.markdown("""
**Task.** Every horse is a time series: one step = one start, value = its *performance index* (how much faster than par it ran for that
course, distance and going). A model forecasts the index of the next start; the runners of a race are ranked by it.

**Models.** Naive baselines, XGBoost, RNN, LSTM and Temporal CNN trained on 2020–2024, and four pretrained time-series foundation
models (Timestral, TimesFM-3, Chronos-2, TiRex-2) used zero-shot. Chronos-2 was then fine-tuned on our training seasons (LoRA and full
fine-tuning, learning-rate and data-size sweeps; best recipe chosen on the 2024/25 validation season).

**Probabilities.** The forecast of each horse plus its typical error (standard deviation on the validation season) is simulated 20,000
times; P(win) is how often the horse finishes first.

**Partynice.** Polish data has no comparable times, so a second LSTM was trained on Hong Kong races using only information both
countries publish: finishing positions of past starts, field size, weight relative to the field and days since the last start. On the
Hong Kong test season it picks 19.2% of winners (full model 23.5%), and it was applied unchanged to the 11.11.2026 meeting.
""")


st.title("🏇 Horse race predictor")
st.caption("LSTM with race covariates, trained on Hong Kong (HKJC) results 2020–2024 · best model of our comparison: "
           "23.5% winner hit on the 2025/26 test season (random 8.1%, betting favourite 29.6%)")
c = ctx()
t1, t2, t3, t4, t5 = st.tabs(["Predict a new race", "Replay a past race", "Partynice 11.11", "Results", "How it works"])
with t1:
    tab_new_race(c["df"])
with t2:
    tab_replay(c["df"])
with t3:
    tab_partynice()
with t4:
    tab_results()
with t5:
    tab_how()
