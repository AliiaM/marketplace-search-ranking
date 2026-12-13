import re
import subprocess
from pathlib import Path
import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.feature_extraction.text import TfidfVectorizer

OUT_V4_CSV = Path("submission_v4.csv")
OUT_BLEND_CSV = Path("submission_blend_v1_v2_v3_v4.csv")
OUT_BLEND_TXT = Path("submission-top10-blend-v1-v2-v3-v4.txt")
TOKEN_RE = re.compile(r"[a-zа-яё0-9]+")


def compute_ndcg10(df: pd.DataFrame) -> float:
    active = df.groupby("search_id")["target"].max()
    valid_ids = active[active > 0].index
    sub = df[df["search_id"].isin(valid_ids)].copy()

    sub = sub.sort_values(
        by=["search_id", "score", "item_id"],
        ascending=[True, False, True],
    )
    sub["rank"] = sub.groupby("search_id", sort=False).cumcount() + 1

    top10 = sub[sub["rank"] <= 10].copy()
    top10["dcg"] = top10["target"] / np.log2(top10["rank"] + 1)
    dcg = top10.groupby("search_id")["dcg"].sum()

    ideal = sub.sort_values(by=["search_id", "target"], ascending=[True, False])
    ideal["rank"] = ideal.groupby("search_id", sort=False).cumcount() + 1
    ideal_top10 = ideal[ideal["rank"] <= 10].copy()
    ideal_top10["idcg"] = ideal_top10["target"] / np.log2(ideal_top10["rank"] + 1)
    idcg = ideal_top10.groupby("search_id")["idcg"].sum()

    return (dcg / idcg).mean()


def clean_text_series(s: pd.Series) -> pd.Series:
    return (
        s.fillna("")
        .astype(str)
        .str.lower()
        .str.replace("[скрыто]", " ", regex=False)
        .str.replace(r"\s+", " ", regex=True)
        .str.strip()
    )


def rowwise_tfidf_cos(
    vec: TfidfVectorizer, q: pd.Series, t: pd.Series, chunk: int = 250_000
) -> np.ndarray:
    out = np.empty(len(q), dtype=np.float32)
    for start in range(0, len(q), chunk):
        end = min(start + chunk, len(q))
        qm = vec.transform(q.iloc[start:end])
        tm = vec.transform(t.iloc[start:end])
        out[start:end] = np.asarray(qm.multiply(tm).sum(axis=1)).ravel()
    return out


def add_text_features(train: pd.DataFrame, test: pd.DataFrame) -> None:
    if "query" not in train.columns or "title" not in train.columns:
        return

    q_tr = clean_text_series(train["query"])
    t_tr = clean_text_series(train["title"])
    q_te = clean_text_series(test["query"])
    t_te = clean_text_series(test["title"])

    fit_corpus = pd.concat(
        [q_tr.iloc[::4], t_tr.iloc[::4], q_te.iloc[::4], t_te.iloc[::4]],
        ignore_index=True,
    )

    word_vec = TfidfVectorizer(
        ngram_range=(1, 2),
        min_df=5,
        max_features=100_000,
        sublinear_tf=True,
        dtype=np.float32,
    )
    word_vec.fit(fit_corpus)

    char_vec = TfidfVectorizer(
        analyzer="char_wb",
        ngram_range=(3, 5),
        min_df=10,
        max_features=80_000,
        sublinear_tf=True,
        dtype=np.float32,
    )
    char_vec.fit(fit_corpus)

    for df, q, t in ((train, q_tr, t_tr), (test, q_te, t_te)):
        raw_t = df["title"].fillna("").astype(str)
        df["has_hidden"] = raw_t.str.contains("[скрыто]", regex=False).astype(np.int8)
        df["query_len"] = q.str.len().astype(np.int16)
        df["title_len"] = t.str.len().astype(np.int16)
        df["exact_match"] = ((q != "") & (q == t)).astype(np.int8)

        overlap = np.zeros(len(q), dtype=np.float32)
        jaccard = np.zeros(len(q), dtype=np.float32)
        in_title = np.zeros(len(q), dtype=np.int8)
        first_match_pos = np.full(len(q), -1.0, dtype=np.float32)

        for i, (qv, tv) in enumerate(zip(q, t)):
            if qv and qv in tv:
                in_title[i] = 1
            qs = set(TOKEN_RE.findall(qv))
            t_list = TOKEN_RE.findall(tv)
            ts = set(t_list)
            if qs or ts:
                inter = len(qs & ts)
                overlap[i] = inter / max(1, len(qs))
                jaccard[i] = inter / len(qs | ts)
            if qs and t_list:
                for pos, tok in enumerate(t_list):
                    if tok in qs:
                        first_match_pos[i] = pos / len(t_list)
                        break

        df["query_title_overlap"] = overlap
        df["query_title_jaccard"] = jaccard
        df["query_in_title"] = in_title
        df["first_match_rel_pos"] = first_match_pos
        df["tfidf_word_cos"] = rowwise_tfidf_cos(word_vec, q, t)
        df["tfidf_char_cos"] = rowwise_tfidf_cos(char_vec, q, t)


def make_shared_categories(train: pd.DataFrame, test: pd.DataFrame, cols: list[str]) -> None:
    for col in cols:
        if col not in train.columns:
            continue
        categories = pd.concat([train[col], test[col]], ignore_index=True).dropna().unique()
        cat_dtype = pd.CategoricalDtype(categories=categories)
        train[col] = train[col].astype(cat_dtype)
        test[col] = test[col].astype(cat_dtype)


def make_features(df: pd.DataFrame, item_stats: pd.DataFrame) -> pd.DataFrame:
    df = df.merge(item_stats, on="item_id", how="left")

    p = df["pctr"].clip(1e-6, 1.0 - 1e-6)
    df["pctr_logit"] = np.log(p / (1.0 - p))

    grp = df.groupby("search_id")
    df["search_size"] = grp["item_id"].transform("count")

    df["pctr_rank"] = grp["pctr"].rank(ascending=False, method="min")
    df["pctr_pct_rank"] = grp["pctr"].rank(ascending=False, pct=True)
    df["pctr_diff_mean"] = df["pctr"] - grp["pctr"].transform("mean")
    df["pctr_ratio_max"] = df["pctr"] / (grp["pctr"].transform("max") + 1e-6)
    df["pctr_z_in_search"] = df["pctr_diff_mean"] / (grp["pctr"].transform("std").fillna(0.0) + 1e-6)

    df["price_rank"] = grp["price"].rank(ascending=True, method="min")
    df["price_ratio_mean"] = df["price"] / (grp["price"].transform("mean") + 1.0)
    df["price_ratio_min"] = df["price"] / (grp["price"].transform("min") + 1.0)

    df["price_vs_item_mean"] = df["price"] / (df["item_mean_price"] + 1.0)
    df["pctr_vs_item_mean"] = df["pctr"] - df["item_mean_pctr"]

    if "tfidf_char_cos" in df.columns:
        df["pctr_x_char_cos"] = df["pctr"] * df["tfidf_char_cos"]
        df["pctr_x_overlap"] = df["pctr"] * df["query_title_overlap"]
        df["char_cos_rank"] = grp["tfidf_char_cos"].rank(ascending=False, pct=True)

    num_cols = df.select_dtypes(include=[np.number]).columns
    df[num_cols] = df[num_cols].replace([np.inf, -np.inf], np.nan)
    return df


def z_norm_by_search(df: pd.DataFrame) -> np.ndarray:
    g = df.groupby("search_id")["score"]
    std = g.transform("std").fillna(0.0).replace(0.0, 1.0)
    return ((df["score"] - g.transform("mean")) / std).to_numpy()


train = pd.read_csv("train.csv.gz")
test = pd.read_csv("test.csv.gz")
sample_sub = pd.read_csv("sample_submission.csv", dtype={"search_id": str, "item_id": str})

items_for_stats = pd.concat(
    [train[["item_id", "pctr", "price"]], test[["item_id", "pctr", "price"]]],
    ignore_index=True,
)
item_stats = items_for_stats.groupby("item_id", as_index=False).agg(
    item_shows_total=("pctr", "count"),
    item_mean_pctr=("pctr", "mean"),
    item_mean_price=("price", "mean"),
)

add_text_features(train, test)
train = make_features(train, item_stats)
test = make_features(test, item_stats)
make_shared_categories(train, test, ["category", "location_id"])

ignore_cols = {"search_id", "item_id", "target", "day", "query", "title"}
features = [c for c in train.columns if c not in ignore_cols]
print(f"Features: {len(features)}")

val_days = sorted(train["day"].unique())[-2:]
val_mask = train["day"].isin(val_days)
tr = train[~val_mask].sort_values("search_id").reset_index(drop=True)
va = train[val_mask].sort_values("search_id").reset_index(drop=True)

tr_groups = tr.groupby("search_id", sort=False).size().to_numpy()
va_groups = va.groupby("search_id", sort=False).size().to_numpy()

lgb_params = dict(
    objective="rank_xendcg",
    metric="ndcg",
    label_gain=[0, 1, 2, 3],
    learning_rate=0.03,
    num_leaves=95,
    min_child_samples=60,
    cat_smooth=15.0,
    subsample=0.8,
    subsample_freq=1,
    colsample_bytree=0.7,
    reg_alpha=1.0,
    reg_lambda=5.0,
    force_row_wise=True,
    random_state=2026,
    n_jobs=-1,
    verbose=-1,
)

model = lgb.LGBMRanker(n_estimators=1800, **lgb_params)
model.fit(
    tr[features],
    tr["target"],
    group=tr_groups,
    eval_X=va[features],
    eval_y=va["target"],
    eval_group=[va_groups],
    eval_at=[10],
    callbacks=[lgb.early_stopping(70, verbose=50)],
)

va["score"] = model.predict(va[features])
val_ndcg = compute_ndcg10(va)
print(f"best_iteration_: {model.best_iteration_}")
print(f"NDCG@10 (LightGBM v4 xendcg): {val_ndcg:.6f}")

full_train = train.sort_values("search_id").reset_index(drop=True)
full_groups = full_train.groupby("search_id", sort=False).size().to_numpy()

best_iters = model.best_iteration_ if model.best_iteration_ and model.best_iteration_ > 0 else 200
final_model = lgb.LGBMRanker(n_estimators=best_iters, **lgb_params)
final_model.fit(full_train[features], full_train["target"], group=full_groups)

test_pred = final_model.predict(test[features])
assert np.isfinite(test_pred).all(), "В предсказаниях v4 есть NaN/inf"

test["score"] = test_pred
test["search_id"] = test["search_id"].astype(str)
test["item_id"] = test["item_id"].astype(str)

sub_v4 = sample_sub[["search_id", "item_id"]].merge(
    test[["search_id", "item_id", "score"]],
    on=["search_id", "item_id"],
    how="left",
)
assert sub_v4["score"].notna().all() and np.isfinite(sub_v4["score"]).all()
assert len(sub_v4) == len(test)
sub_v4.to_csv(OUT_V4_CSV, index=False)
print(f"Сохранено: {OUT_V4_CSV} {sub_v4.shape}")

s1 = pd.read_csv("submission.csv", dtype={"search_id": str, "item_id": str})
s2 = pd.read_csv("submission_v2.csv", dtype={"search_id": str, "item_id": str})
s3 = pd.read_csv("submission_v3.csv", dtype={"search_id": str, "item_id": str})
assert (s1["search_id"].values == sub_v4["search_id"].values).all()
assert (s2["search_id"].values == sub_v4["search_id"].values).all()
assert (s3["search_id"].values == sub_v4["search_id"].values).all()

blend = sub_v4[["search_id", "item_id"]].copy()
blend["score"] = (
    0.25 * z_norm_by_search(s1)
    + 0.20 * z_norm_by_search(s2)
    + 0.25 * z_norm_by_search(s3)
    + 0.30 * z_norm_by_search(sub_v4)
)
blend.to_csv(OUT_BLEND_CSV, index=False)
if OUT_BLEND_TXT.exists():
    OUT_BLEND_TXT.unlink()
subprocess.run(
    [
        "python",
        "pack_submission.py",
        str(OUT_BLEND_CSV),
        "--candidates",
        "test.csv.gz",
        "--output",
        str(OUT_BLEND_TXT),
    ],
    check=True,
)
print(f"Готов бленд для отправки: {OUT_BLEND_TXT}")