import hashlib, json, warnings
import numpy as np, pandas as pd, plotly.express as px, plotly.graph_objects as go, streamlit as st
from scipy import stats
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.ensemble import (HistGradientBoostingClassifier, HistGradientBoostingRegressor,
                              RandomForestClassifier, RandomForestRegressor)
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score,
                             mean_absolute_error, r2_score)
from sklearn.model_selection import GroupKFold, StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
import lib

warnings.filterwarnings("ignore")
st.set_page_config(page_title="Predict with machine learning", layout="wide")
st.title("Machine learning: what can the bacteria predict?")
st.caption("Trains models on bacterial abundances to predict a sample label (body site, PMI group, sex...). Every model "
           "is tested on individuals it has never seen, and compared with a model that ignores the bacteria.")
lib.need_data()
meta = lib.load_meta()
cnt_t, tax = lib.load_taxa()
has_taxa = cnt_t is not None
id_col = "Pack_ID" if "Pack_ID" in meta.columns else None

# ------------------------------------------------------------------ sidebar
st.sidebar.header("What to predict")
site_cols = [c for c in meta.columns if meta[c].nunique() <= 12]
site_col = st.sidebar.selectbox("Body-site column", site_cols, index=lib.default_site_index(site_cols), key="site_col")
targets = lib.factor_options(meta, 20)
default_t = next((i for i, c in enumerate(targets) if c in ("PMI_48h", "BroadPMI")), 0)
target = st.sidebar.selectbox("Target (what the model predicts)", targets, index=default_t)
tlevels = lib.natural_order(meta[target])
mapping = None
regroup = st.sidebar.checkbox("Combine levels into groups", value=False,
                              help="Merge several levels into one, or drop a level, by editing the Group column.")
if regroup:
    base = pd.DataFrame({"Level": [str(v) for v in tlevels], "Group": [str(v) for v in tlevels]})
    ed = st.sidebar.data_editor(base, hide_index=True, disabled=["Level"], key=f"regroup_{target}",
                                use_container_width=True)
    mapping = dict(zip(ed["Level"], ed["Group"].fillna("").astype(str).str.strip()))
    tlevels = lib.natural_order([g for g in mapping.values() if g])
    st.sidebar.caption("Levels with the same Group name are merged; leave Group empty to drop a level. "
                       "For ordered regression, start group names with 1:, 2:, ... to set their order.")
task = st.sidebar.radio("Task", ["Classification (which group?)", "Ordered regression (how far along?)"],
                        help="Regression treats the levels as ordered steps (0, 1, 2...) in the order shown below and "
                             "predicts the step. Use it for PMI-type labels.")
regression = task.startswith("Ordered")
st.sidebar.caption("Level order: " + " → ".join(map(str, tlevels)))
sites = sorted(meta[site_col].dropna().unique())
scope = st.sidebar.selectbox("Samples from", ["All body sites"] + [str(s) for s in sites],
                             help="Predicting PMI or sex works best within one body site, because site differences are "
                                  "much larger than other differences.")
add_site = False
if scope == "All body sites" and target != site_col:
    add_site = st.sidebar.checkbox("Give the model the body site too", value=False)

st.sidebar.header("Features")
levels = ["ASV (rarefied)"] + (lib.taxa_ranks(tax) if has_taxa else [])
level = st.sidebar.selectbox("Taxonomic level", levels,
                             index=levels.index("Genus") if "Genus" in levels else 0)
depth = st.sidebar.slider("Rarefaction depth (ASV only)", 1000, 20000, 5000, 500) if level.startswith("ASV") else 0
transform = st.sidebar.radio("Transform", ["CLR (recommended)", "Relative abundance"],
                             help="CLR = centred log-ratio: log of each taxon relative to the sample's average taxon, "
                                  "which respects that abundances are proportions.")
prev = st.sidebar.slider("Keep taxa found in at least this % of samples", 1, 50, 5)
topk = st.sidebar.slider("Max number of taxa", 50, 1000, 300, 50)

st.sidebar.header("Models and testing")
model_opts = ["Random forest", "Gradient boosting", "Linear (logistic / ridge)"]
models = st.sidebar.multiselect("Models", model_opts, default=model_opts[:1] + model_opts[2:])
folds = st.sidebar.slider("Cross-validation folds", 3, 10, 5)
seed = st.sidebar.number_input("Random seed", 0, 9999, 1)
control = st.sidebar.checkbox("Also run a shuffled-label control", value=False,
                              help="Repeats the test with the labels randomly shuffled. A sound pipeline should then "
                                   "score at chance. If it does not, something is leaking.")

# ------------------------------------------------------------------ data
def build_features():
    if level.startswith("ASV"):
        counts, _ = lib.rarefy(depth)
    else:
        counts = lib.taxa_by_rank(level, 1000)
        counts = counts.drop(columns=[c for c in ["Unclassified"] if c in counts.columns])
    counts = counts.loc[counts.index.intersection(meta.index)]
    counts = counts.loc[:, counts.sum() > 0]
    keep = (counts > 0).mean() * 100 >= prev
    counts = counts.loc[:, keep]
    counts = counts.loc[:, counts.sum().sort_values(ascending=False).index[:topk]]
    return counts

counts = build_features()
y_raw = meta.loc[counts.index, target]
if mapping is not None:
    y_raw = y_raw.map(lambda v: (mapping.get(str(v)) or None) if pd.notna(v) else None)
ok = y_raw.notna()
if scope != "All body sites":
    ok &= meta.loc[counts.index, site_col].astype(str) == scope
counts, y_raw = counts[ok], y_raw[ok]
groups = meta.loc[counts.index, id_col].astype(str).values if id_col else np.arange(len(counts)).astype(str)

if regression:
    rank_of = {v: i for i, v in enumerate(tlevels)}
    y = y_raw.map(rank_of).astype(float).values
    classes = None
else:
    vc = y_raw.value_counts()
    ng = pd.Series(groups, index=counts.index).groupby(y_raw.values).nunique()
    small = [c for c in vc.index if ng[c] < folds]
    if small:
        st.warning(f"Dropped levels with fewer than {folds} individuals (cannot be split across {folds} folds): "
                   + ", ".join(map(str, small)))
        keep_rows = ~y_raw.isin(small).values
        counts, y_raw, groups = counts[keep_rows], y_raw[keep_rows], groups[keep_rows]
    classes = [c for c in tlevels if c in set(y_raw)]
    y = y_raw.map({c: i for i, c in enumerate(classes)}).astype(int).values

n_groups = len(set(groups))
c1, c2, c3, c4 = st.columns(4)
c1.metric("Samples", f"{len(counts):,}")
c2.metric("Individuals", f"{n_groups}")
c3.metric("Taxa used", f"{counts.shape[1]:,}")
c4.metric("Levels" if not regression else "Ordered steps", f"{len(classes) if classes else len(tlevels)}")
if len(counts) < 30 or n_groups < folds or (classes is not None and len(classes) < 2):
    st.error("Not enough samples or individuals for this choice. Pick another target, scope or level."); st.stop()
if classes is not None:
    dist = pd.Series(y_raw.values).value_counts().reindex(classes)
    st.write("Samples per level: " + " · ".join(f"**{k}** {v}" for k, v in dist.items()) +
             f"  ·  chance level for a random guess ≈ {100 / len(classes):.0f}%, "
             f"always guessing the biggest group ≈ {100 * dist.max() / dist.sum():.0f}% (accuracy)")

# feature matrix
if transform.startswith("CLR"):
    L = np.log(counts.values + 0.5)
    X = L - L.mean(axis=1, keepdims=True)
else:
    X = counts.div(counts.sum(axis=1), axis=0).values
feat_names = list(counts.columns)
if add_site:
    dummies = pd.get_dummies(meta.loc[counts.index, site_col].astype(str), prefix="site").astype(float)
    X = np.hstack([X, dummies.values]); feat_names += list(dummies.columns)

# ------------------------------------------------------------------ models
def make(name, reg):
    if name == "Baseline (ignores bacteria)":
        return DummyRegressor() if reg else DummyClassifier(strategy="most_frequent")
    if name == "Random forest":
        return (RandomForestRegressor if reg else RandomForestClassifier)(
            n_estimators=300, min_samples_leaf=2, n_jobs=-1, random_state=int(seed),
            **({} if reg else {"class_weight": "balanced"}))
    if name == "Gradient boosting":
        return (HistGradientBoostingRegressor if reg else HistGradientBoostingClassifier)(
            max_iter=150, learning_rate=0.08, max_depth=3, random_state=int(seed),
            **({} if reg else {"class_weight": "balanced"}))
    if reg:
        return make_pipeline(StandardScaler(), Ridge(alpha=100.0))
    return make_pipeline(StandardScaler(), LogisticRegression(C=0.05, max_iter=2000, class_weight="balanced"))

def cv_splits(yv):
    if regression:
        return list(GroupKFold(n_splits=folds).split(X, yv, groups))
    return list(StratifiedGroupKFold(n_splits=folds, shuffle=True, random_state=int(seed)).split(X, yv, groups))

def run_cv(name, yv, splits):
    oof = np.zeros(len(yv)); per_fold = []
    for tr, te in splits:
        m = make(name, regression).fit(X[tr], yv[tr])
        p = m.predict(X[te]); oof[te] = p
        if regression:
            per_fold.append({"MAE (steps)": mean_absolute_error(yv[te], p),
                             "R²": r2_score(yv[te], p) if len(set(yv[te])) > 1 else np.nan,
                             "Spearman": stats.spearmanr(yv[te], p)[0] if len(set(p)) > 1 else 0.0})
        else:
            per_fold.append({"Balanced accuracy": balanced_accuracy_score(yv[te], p),
                             "Macro F1": f1_score(yv[te], p, average="macro"),
                             "Accuracy": accuracy_score(yv[te], p)})
    return oof, pd.DataFrame(per_fold)

cfg = dict(target=target, task=task, scope=scope, add_site=add_site, level=level, depth=depth, transform=transform,
           prev=prev, topk=topk, models=sorted(models), folds=folds, seed=int(seed), control=control, n=len(counts), mapping=mapping,
           cols=hashlib.md5("|".join(feat_names).encode()).hexdigest()[:8])
cfg_key = json.dumps(cfg, sort_keys=True, default=str)

if not models:
    st.info("Pick at least one model in the sidebar."); st.stop()
if st.button("Run models", type="primary"):
    res = {}
    splits = cv_splits(y)
    prog = st.progress(0.0)
    names = ["Baseline (ignores bacteria)"] + models
    for i, nm in enumerate(names):
        with st.spinner(f"Testing {nm}..."):
            oof, pf = run_cv(nm, y, splits)
        res[nm] = {"oof": oof, "folds": pf}; prog.progress((i + 1) / (len(names) + 2))
    ctrl = None
    if control:
        rng = np.random.default_rng(int(seed))
        ug = pd.Series(y, index=groups).groupby(level=0).first()          # shuffle at the individual level
        ycs = pd.Series(rng.permutation(ug.values), index=ug.index)
        y_shuf = ycs.reindex(groups).values.astype(y.dtype)
        nm0 = models[0]
        _, pfc = run_cv(nm0, y_shuf, splits); ctrl = (nm0, pfc)
    imp = None
    with st.spinner("Working out which taxa matter..."):
        rf = make("Random forest", regression).fit(X, y)
        imp = pd.Series(rf.feature_importances_, index=feat_names).sort_values(ascending=False)
    prog.empty()
    st.session_state["ml"] = dict(key=cfg_key, res=res, ctrl=ctrl, imp=imp, y=y, classes=classes, regression=regression)

ml = st.session_state.get("ml")
if not ml or ml["key"] != cfg_key:
    st.info("Choose settings in the sidebar, then click **Run models**." if not ml else
            "Settings changed since the last run. Click **Run models** to update.")
    st.stop()
res, ctrl, imp = ml["res"], ml["ctrl"], ml["imp"]

# ------------------------------------------------------------------ results
st.subheader("1. How well do the models do?")
main_metric = "MAE (steps)" if regression else "Balanced accuracy"
rows = []
for nm, r in res.items():
    d = r["folds"]; row = {"Model": nm}
    for c in d.columns:
        row[c] = f"{d[c].mean():.3f} ± {d[c].std(ddof=0):.3f}"
    row["_m"] = d[main_metric].mean(); rows.append(row)
tab = pd.DataFrame(rows)
best = tab[tab.Model != "Baseline (ignores bacteria)"].sort_values("_m", ascending=regression).iloc[0]["Model"]
st.dataframe(tab.drop(columns="_m"), hide_index=True, use_container_width=True)
base_v = res["Baseline (ignores bacteria)"]["folds"][main_metric].mean()
best_v = res[best]["folds"][main_metric].mean()
if regression:
    st.caption("Mean ± SD across folds. MAE = average error in ordered steps (lower is better); R² and Spearman closer "
               "to 1 are better. The baseline always predicts the average step.")
    verdict = best_v < base_v * 0.9
else:
    st.caption("Mean ± SD across folds. Balanced accuracy averages the recall of each level, so a model cannot look good "
               "by favouring the biggest group; random guessing scores about " f"{100 / len(classes):.0f}%.")
    verdict = best_v > base_v + 0.05
(st.success if verdict else st.warning)(
    f"Best model: **{best}** ({main_metric} {best_v:.3f} vs baseline {base_v:.3f}). " +
    ("It beats the baseline, so the bacteria carry some information about this label."
     if verdict else "It barely beats the baseline, so there is little usable signal here."))
fig = go.Figure()
for nm, r in res.items():
    fig.add_trace(go.Box(y=r["folds"][main_metric], name=nm, boxpoints="all"))
fig.update_layout(yaxis_title=main_metric, showlegend=False, height=380)
st.plotly_chart(fig, use_container_width=True)
if ctrl:
    cv_ = ctrl[1][main_metric].mean()
    st.info(f"Shuffled-label control ({ctrl[0]}): {main_metric} {cv_:.3f}. "
            + ("This is close to chance, as it should be." if (abs(cv_ - base_v) < 0.1 if not regression else cv_ >= base_v * 0.9)
               else "This is well away from chance, so check for leakage before trusting the results."))

st.subheader("2. Where does the best model go wrong?")
pick = st.selectbox("Model", [m for m in res if not m.startswith("Baseline")], index=[m for m in res if not m.startswith("Baseline")].index(best))
oof = res[pick]["oof"]
if regression:
    d = pd.DataFrame({"True step": y, "Predicted step": oof})
    fig = px.scatter(d, x="True step", y="Predicted step", opacity=0.5)
    fig.add_trace(go.Scatter(x=[0, len(tlevels) - 1], y=[0, len(tlevels) - 1], mode="lines", name="perfect",
                             line=dict(dash="dash", color="grey")))
    fig.update_xaxes(tickvals=list(range(len(tlevels))), ticktext=[str(t) for t in tlevels])
    st.plotly_chart(fig, use_container_width=True)
    st.caption("Each dot is one sample, predicted while its individual was held out. Points on the dashed line are exact.")
else:
    cm = confusion_matrix(y, oof.astype(int), labels=list(range(len(classes))))
    cmn = cm / cm.sum(axis=1, keepdims=True).clip(min=1)
    fig = px.imshow(cmn, x=[str(c) for c in classes], y=[str(c) for c in classes], text_auto=".0%", zmin=0, zmax=1,
                    color_continuous_scale="Blues", labels=dict(x="Predicted", y="Actual", color="Share of actual"))
    st.plotly_chart(fig, use_container_width=True)
    rec = pd.DataFrame({"Level": classes, "Samples": cm.sum(axis=1), "Correct": np.diag(cm),
                        "Recall %": (100 * np.diag(cm) / cm.sum(axis=1).clip(min=1)).round(1)})
    st.dataframe(rec, hide_index=True, use_container_width=True)
    st.caption("Each row is the true level, each column what the model said. Numbers on the diagonal are correct. "
               "Predictions were made for samples whose individual was held out of training.")

st.subheader("3. Which taxa drive the predictions?")
topn = st.slider("Show top", 5, 40, 15)
t = imp.head(topn).iloc[::-1]
st.plotly_chart(px.bar(t, orientation="h", labels={"value": "Random-forest importance", "index": ""}).update_layout(
    showlegend=False, height=max(300, 22 * topn)), use_container_width=True)
st.download_button("Download all importances (CSV)", imp.rename("importance").to_csv().encode(), "feature_importance.csv")
st.caption("Importance comes from a random forest trained on all the samples. It says which taxa the model leans on, not "
           "that they cause the difference, and correlated taxa share credit.")

with st.expander("How to read this page"):
    st.markdown(f"""
- **Cross-validation:** the samples are split into {folds} groups of *individuals*. The model trains on {folds - 1} groups
  and predicts the remaining one, and this repeats until every sample has been predicted once. Because one person
  contributes several samples (and several body sites), keeping each person on one side stops the model from simply
  recognising a person.
- **Baseline:** a model that ignores the bacteria and always answers with the most common level (or the average step).
  A useful model must beat it clearly.
- **Body site is easy, PMI is hard:** predicting body site usually scores very high because the communities differ a lot.
  Labels like PMI or sex are usually predicted better inside a single body site.
- **Small groups:** levels with few individuals give noisy scores. Look at the per-level recall table.
""")
