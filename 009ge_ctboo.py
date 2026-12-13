import re
import subprocess
from pathlib import Path
import numpy as np
import pandas as pd
from catboost import CatBoostRanker, Pool
from sklearn.feature_extraction.text import TfidfVectorizer

OUT_CB_CSV = Path("submission_cb_5_14.csv")
OUT_BLEND_CSV = Path("submission_blend_with_cb_5_14.csv")
OUT_BLEND_TXT = Path("submission-top10-with-cb_5_14.txt")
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

    for col in ["category", "location_id", "user_known", "user_history_present"]:
        if col in df.columns:
            df[col] = df[col].fillna("__MISSING__").astype(str)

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

ignore_cols = {"search_id", "item_id", "target", "day", "query", "title"}
features = [c for c in train.columns if c not in ignore_cols]
cat_features = [c for c in ["category", "location_id", "user_known", "user_history_present"] if c in features]
print(f"Features: {len(features)}, cat_features: {cat_features}")

val_days = sorted(train["day"].unique())[-2:]
val_mask = train["day"].isin(val_days)

# QuerySoftMax требует, чтобы строки внутри каждого search_id шли подряд
tr = train[~val_mask].sort_values("search_id", kind="stable").reset_index(drop=True)
va = train[val_mask].sort_values("search_id", kind="stable").reset_index(drop=True)

tr_pool = Pool(
    data=tr[features],
    label=tr["target"].to_numpy(dtype=np.float32),
    group_id=tr["search_id"].astype(str).to_numpy(),
    cat_features=cat_features,
)
va_pool = Pool(
    data=va[features],
    label=va["target"].to_numpy(dtype=np.float32),
    group_id=va["search_id"].astype(str).to_numpy(),
    cat_features=cat_features,
)

cb_params = dict(
    loss_function="QuerySoftMax",
    eval_metric="NDCG:top=10",
    iterations=1500,
    depth=6,
    learning_rate=0.05,
    l2_leaf_reg=6.0,
    random_seed=42,
    thread_count=-1,
    verbose=100,
    allow_writing_files=False,
)

model = CatBoostRanker(**cb_params)
model.fit(tr_pool, eval_set=va_pool, early_stopping_rounds=100, use_best_model=True)

va["score"] = model.predict(va_pool)
print(f"best_iteration: {model.get_best_iteration()}")
print(f"NDCG@10 (CatBoost QuerySoftMax): {compute_ndcg10(va):.6f}")

# Финальная модель на всём train
full_train = train.sort_values("search_id", kind="stable").reset_index(drop=True)
full_pool = Pool(
    data=full_train[features],
    label=full_train["target"].to_numpy(dtype=np.float32),
    group_id=full_train["search_id"].astype(str).to_numpy(),
    cat_features=cat_features,
)

best_iters = max(200, (model.get_best_iteration() or 500) + 1)
final_params = dict(cb_params)
final_params["iterations"] = best_iters
final_model = CatBoostRanker(**final_params)
final_model.fit(full_pool)

test_sorted = test.sort_values("search_id", kind="stable").reset_index(drop=True)
test_pool = Pool(
    data=test_sorted[features],
    group_id=test_sorted["search_id"].astype(str).to_numpy(),
    cat_features=cat_features,
)
test_sorted["score"] = final_model.predict(test_pool)
assert np.isfinite(test_sorted["score"]).all(), "В предсказаниях CatBoost есть NaN/inf"

test_sorted["search_id"] = test_sorted["search_id"].astype(str)
test_sorted["item_id"] = test_sorted["item_id"].astype(str)

sub_cb = sample_sub[["search_id", "item_id"]].merge(
    test_sorted[["search_id", "item_id", "score"]],
    on=["search_id", "item_id"],
    how="left",
)
assert sub_cb["score"].notna().all() and np.isfinite(sub_cb["score"]).all()
sub_cb.to_csv(OUT_CB_CSV, index=False)
print(f"Сохранено: {OUT_CB_CSV} {sub_cb.shape}")

# Собираем общий бленд со всеми доступными моделями LightGBM + CatBoost
candidates = [
    ("submission.csv", 0.15),
    ("submission_v2.csv", 0.12),
    ("submission_v3.csv", 0.20),
    ("submission_v4.csv", 0.23),

("submission_cb_5_14.csv", 0.30),
]
loaded = []
for fname, w in candidates:
    p = Path(fname)
    if p.exists():
        df_m = pd.read_csv(p, dtype={"search_id": str, "item_id": str})
        assert (df_m["search_id"].values == sub_cb["search_id"].values).all()
        assert (df_m["item_id"].values == sub_cb["item_id"].values).all()
        loaded.append((fname, w, z_norm_by_search(df_m)))
total_w = sum(w for _, w, _ in loaded)
blend_score = sum((w / total_w) * z for _, w, z in loaded)
print("В бленд вошли:", [(f, round(w / total_w, 3)) for f, w, _ in loaded])
blend = sub_cb[["search_id", "item_id"]].copy()
blend["score"] = blend_score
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
print(f"Готов бленд с CatBoost: {OUT_BLEND_TXT}")