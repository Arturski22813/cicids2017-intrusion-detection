"""Loading, auditing, cleaning and leakage-free splitting of CIC-IDS2017.

Input: the eight "TrafficLabelling" CSVs (GeneratedLabelledFlows.zip). This
release is used because it keeps Flow ID, IPs and timestamps, which are needed
to build and *prove* a session-disjoint split. None of them reach the models.
"""
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

META = ["Flow ID", "Source IP", "Source Port", "Destination IP", "Destination Port", "Timestamp"]
DERIVED = ["Label", "capture", "time", "minute", "day", "session", "y", "episode", "split"]
SHIFT_DAY = "Friday"                # held out completely for the stress test
SESSION_GAP_S = 120                 # CICFlowMeter flow time-out

DROP_REASONS = {
    **{c: "identifier / testbed address, never a model input" for c in META},
    **{c: "constant (one value in 2.83M rows)" for c in [
        "Bwd PSH Flags", "Bwd URG Flags", "Fwd Avg Bytes/Bulk", "Fwd Avg Packets/Bulk",
        "Fwd Avg Bulk Rate", "Bwd Avg Bytes/Bulk", "Bwd Avg Packets/Bulk", "Bwd Avg Bulk Rate"]},
    **{c: "near-constant (one value in >99.97% of rows)" for c in [
        "Fwd URG Flags", "RST Flag Count", "ECE Flag Count"]},
    "Fwd Header Length.1": "exact copy of Fwd Header Length",
    "Subflow Fwd Packets": "exact copy of Total Fwd Packets",
    "Subflow Bwd Packets": "exact copy of Total Backward Packets",
    "SYN Flag Count": "exact copy of Fwd PSH Flags",
    "CWE Flag Count": "exact copy of Fwd URG Flags (near-constant)",
    **{c: "leakage risk: fingerprints the sender's TCP/IP stack, i.e. the attacker host" for c in [
        "Init_Win_bytes_forward", "Init_Win_bytes_backward", "min_seg_size_forward"]},
}
STACK_FEATURES = ["Init_Win_bytes_forward", "Init_Win_bytes_backward", "min_seg_size_forward"]


def load_raw(folder):
    """Read the eight CSVs; returns (frame, per-file report)."""
    frames, report = [], []
    for f in sorted(Path(folder).rglob("*.pcap_ISCX.csv")):
        d = pd.read_csv(f, encoding="cp1252", low_memory=False, skipinitialspace=True)
        d.columns = d.columns.str.strip()
        n = len(d)
        d = d.dropna(subset=["Label"])          # Thursday-morning file has 288,602 empty lines
        d["capture"] = f.name.split(".pcap")[0]
        d["Label"] = d["Label"].str.replace("–", "-", regex=False)
        report.append({"capture": d["capture"].iloc[0], "rows_in_file": n,
                       "empty_rows": n - len(d), "flows": len(d), "attacks": int((d.Label != "BENIGN").sum())})
        frames.append(d)
    if len(frames) != 8:
        raise FileNotFoundError(f"expected 8 CSVs under {folder}, found {len(frames)}")
    df = pd.concat(frames, ignore_index=True)
    # Two timestamp formats; 12-hour clock without AM/PM (captures ran about 09:00-17:00)
    ts = df["Timestamp"].where(df["Timestamp"].str.len() > 14, df["Timestamp"] + ":00")
    t = pd.to_datetime(ts, format="%d/%m/%Y %H:%M:%S")
    df["time"] = t + pd.to_timedelta(np.where(t.dt.hour < 8, 12, 0), unit="h")
    df["minute"] = df["time"].dt.floor("min")
    df["day"] = df["time"].dt.day_name()
    df["y"] = (df["Label"] != "BENIGN").astype("int8")
    return df, pd.DataFrame(report)


def numeric_columns(df):
    return [c for c in df.columns if c not in META + DERIVED]


def feature_columns(df, keep_stack=False):
    drop = set(DROP_REASONS) - (set(STACK_FEATURES) if keep_stack else set())
    return [c for c in numeric_columns(df) if c not in drop]


def quality_audit(df):
    """Exact counts of NaN, +/-Inf, impossible negatives, constants and duplicates."""
    num = numeric_columns(df)
    X = df[num]
    top = X.apply(lambda s: s.value_counts(normalize=True, dropna=False).iloc[0])
    per_col = pd.DataFrame({
        "nan": X.isna().sum(), "pos_inf": (X == np.inf).sum(), "neg_inf": (X == -np.inf).sum(),
        "negative": (X < 0).sum(), "n_unique": X.nunique(), "top_value_share": top})
    raw_cols = META + num + ["Label"]
    summary = {
        "rows": len(df), "raw_columns": len(raw_cols),
        "nan_cells": int(per_col.nan.sum()), "pos_inf_cells": int(per_col.pos_inf.sum()),
        "neg_inf_cells": int(per_col.neg_inf.sum()),
        "rows_with_nan_or_inf": int((~np.isfinite(X)).any(axis=1).sum()),
        "negative_duration_rows": int((df["Flow Duration"] < 0).sum()),
        "constant_columns": int((per_col.n_unique <= 1).sum()),
        "near_constant_columns": int(((per_col.n_unique > 1) & (top > .99)).sum()),
        "duplicate_full_records": int(df.duplicated(raw_cols).sum()),
        "duplicate_feature_label_rows": int(df.duplicated(num + ["Label"]).sum())}
    return summary, per_col


def add_sessions(df):
    """Session key = day + direction-free 5-tuple + running index.

    A new session starts when the same 5-tuple is silent for more than 120 s
    after the end of its previous flow. Time stamps mostly have one-minute
    resolution, so 60 s of slack is added: this can only merge, never split.
    """
    a = df["Source IP"] + ":" + df["Source Port"].astype("int64").astype(str)
    b = df["Destination IP"] + ":" + df["Destination Port"].astype("int64").astype(str)
    swap = (a > b).to_numpy()
    lo, hi = a.where(~swap, b), b.where(~swap, a)
    key = df["day"] + "|" + lo + "|" + hi + "|" + df["Protocol"].astype("int64").astype(str)
    code = pd.factorize(key)[0]
    start = df["time"].astype("datetime64[s]").astype("int64").to_numpy()
    end = start + np.clip(df["Flow Duration"].to_numpy(), 0, None) / 1e6
    order = np.lexsort((start, code))
    c, s, e = code[order], start[order], end[order]
    # running maximum of the end time inside each 5-tuple
    run_end = pd.Series(e).groupby(c).cummax().to_numpy()
    new = np.r_[True, (c[1:] != c[:-1]) | (s[1:] - run_end[:-1] > SESSION_GAP_S + 60)]
    sess = np.empty(len(df), dtype="int64")
    sess[order] = np.cumsum(new)
    df["session"] = sess
    return df


def compact(df):
    """Shrink memory (7 GB machine): float32 flow features, categorical text, Flow ID dropped."""
    for c in numeric_columns(df):
        df[c] = df[c].astype("float32")
    for c in ("Source IP", "Destination IP", "Timestamp", "capture", "day"):
        df[c] = df[c].astype("category")
    return df.drop(columns=["Flow ID"])


def fix_impossible(df, feats):
    """Inf and physically impossible negatives become NaN (imputed later on Train only)."""
    bad_time, n_neg = int((df["Flow Duration"] < 0).sum()), 0
    for c in feats:
        v = df[c].to_numpy(copy=True)
        neg = v < 0
        n_neg += int(neg.sum())
        v[neg | np.isinf(v)] = np.nan
        df[c] = v
    return bad_time, n_neg


def deduplicate(df, feats, drop_conflicts):
    """One row per distinct feature vector, so no vector can sit in two splits."""
    h = pd.util.hash_pandas_object(df[feats], index=False)
    if not drop_conflicts:              # stress set: keep both versions of ambiguous vectors
        keep = ~pd.DataFrame({"h": h, "y": df["y"]}).duplicated().to_numpy()
        return df[keep].copy(), {"rows_before": len(df), "rows_after": int(keep.sum())}
    g = df["y"].groupby(h)
    conflict = (g.transform("min") != g.transform("max")).to_numpy()
    dup = h.duplicated().to_numpy()
    out = df[~conflict & ~dup].copy()
    return out, {"rows_before": len(df), "conflicting_rows": int(conflict.sum()),
                 "repeated_rows": int((dup & ~conflict).sum()), "rows_after": len(out)}


def assign_splits(df, fractions=(.70, .15), seed=42):
    """Blocked chronological split by capture minute.

    Each capture is cut into episodes (an attack campaign, or the quiet time
    between two campaigns). Inside every episode whole minutes go, in time
    order, 70/15/15 to train/val/test: the models learn the beginning of a
    campaign and are tested on its end. No row is shuffled.
    """
    rows = []
    for cap, a in df.groupby("capture", observed=True):
        mins = np.sort(a["minute"].unique())
        ep = pd.Series("quiet", index=mins)
        win = a[a.y == 1].groupby("Label")["minute"].agg(lambda s: (s.quantile(.02), s.quantile(.98)))
        for lab, (lo, hi) in sorted(win.items(), key=lambda z: z[1][0]):
            ep[(ep.index >= lo) & (ep.index <= hi)] = lab
        run = (ep != ep.shift()).cumsum()
        n = a.groupby("minute").size()
        for _, m in ep.groupby(run):
            w = n[m.index]
            mid = (w.cumsum() - w / 2) / w.sum()
            sp = np.select([mid <= fractions[0], mid <= sum(fractions)], ["train", "val"], "test")
            rows += list(zip(m.index, [cap] * len(m), m.values, sp))
    blocks = pd.DataFrame(rows, columns=["minute", "capture", "episode", "split"])
    df = df.assign(capture=df["capture"].astype(str))
    out = df.merge(blocks, on=["minute", "capture"], how="left", validate="m:1")
    # A session that crosses a block border may live in one split only. It is drawn by a fixed
    # seed among the splits it touches (weights 50/25/25); its rows in the others are discarded.
    cnt = out.groupby(["session", "split"]).size().unstack(fill_value=0)[["train", "val", "test"]]
    multi = cnt[(cnt > 0).sum(axis=1) > 1]
    w = (multi > 0).to_numpy() * np.array([.50, .25, .25])
    cum = np.cumsum(w / w.sum(axis=1, keepdims=True), axis=1)
    u = np.random.default_rng(seed).random((len(multi), 1))
    home = pd.Series(np.array(["train", "val", "test"])[np.minimum((u > cum).sum(axis=1), 2)], index=multi.index)
    target = out["session"].map(home)
    purge = target.notna() & (target != out["split"])
    info = {"straddling_sessions": len(multi), "purged_rows": int(purge.sum()),
            "purged_by_label": out.loc[purge, "Label"].value_counts().to_dict()}
    return out[~purge].reset_index(drop=True), blocks, info


def overlap_proof(df, feats):
    """Number of shared keys for each pair of splits; every entry must be 0."""
    keys = {"session": df["session"],
            "capture-minute block": df["capture"] + "|" + df["minute"].astype(str),
            "feature vector": pd.util.hash_pandas_object(df[feats], index=False)}
    res = {}
    for name, k in keys.items():
        s = {p: set(k[df.split == p]) for p in ("train", "val", "test")}
        res[name] = {"train & val": len(s["train"] & s["val"]), "train & test": len(s["train"] & s["test"]),
                     "val & test": len(s["val"] & s["test"])}
    return pd.DataFrame(res).T


def signed_log(x):
    return np.sign(x) * np.log1p(np.abs(x))


def clip10(x):
    return np.clip(x, -10, 10)


def make_preprocessor():
    """Median imputer and scaler; .fit() is called on Train only. Log and clip are stateless."""
    return Pipeline([("impute", SimpleImputer(strategy="median")),
                     ("log", FunctionTransformer(signed_log)),
                     ("scale", StandardScaler()),
                     ("clip", FunctionTransformer(clip10))])
