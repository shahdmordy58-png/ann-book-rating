"""
AI312 - Computational Intelligence
Assignment (5) Mini project Task (3): ANN in AI applications

Book Rating Prediction with an Artificial Neural Network (MLPRegressor)

The idea: Task (1) recommended a book using three signals, one of which was the
book's average rating. But a new book has no rating yet. Here a neural network
learns to predict a book's average reader rating (0-5) from information that is
known before readers rate it: the author's track record, the book's popularity,
its publication year, how many editions exist, and the length of its title.

Dataset: goodbooks-10k (public, https://github.com/zygmuntz/goodbooks-10k)
         books.csv - 10,000 books with their average Goodreads rating.

Run:  python ann_book_rating.py      (books.csv must be in the same folder)
"""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPRegressor
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.metrics import (r2_score, mean_absolute_error, mean_squared_error,
                             accuracy_score, confusion_matrix)

RANDOM_STATE = 42
CSV = "books.csv"


# ----------------------------------------------------------------------
# 1) Load the public dataset
# ----------------------------------------------------------------------
def load_books(path=CSV):
    """Read the goodbooks-10k catalogue and build the feature table."""
    df = pd.read_csv(path)

    # --- cleaning -----------------------------------------------------
    df["original_publication_year"] = df["original_publication_year"].fillna(
        df["original_publication_year"].median()
    )
    df["authors"] = df["authors"].fillna("unknown")
    df["title_len"] = df["title"].astype(str).str.len()

    # --- author track record -----------------------------------------
    # For every book we use the mean rating of the SAME author's OTHER
    # books only (leave-one-out), so a book never helps predict itself.
    grp = df.groupby("authors")["average_rating"]
    df["author_mean"] = df["authors"].map(grp.mean())
    df["author_n"] = df["authors"].map(grp.count())
    df["author_loo"] = (
        (df["author_mean"] * df["author_n"] - df["average_rating"])
        / (df["author_n"] - 1).replace(0, np.nan)
    )
    df["author_loo"] = df["author_loo"].fillna(df["author_mean"])

    # --- popularity signals ------------------------------------------
    df["log_ratings"] = np.log1p(df["ratings_count"])
    df["log_reviews"] = np.log1p(df["work_text_reviews_count"])

    return df.dropna(subset=["average_rating"]).reset_index(drop=True)


FEATURES_FULL = [
    "author_loo",          # author's mean rating on their other books
    "author_n",            # how many books the author has in the catalogue
    "log_ratings",         # log of how many readers rated the book
    "log_reviews",         # log of how many wrote a text review
    "books_count",         # number of editions of the book
    "original_publication_year",
    "title_len",
]
FEATURES_NO_AUTHOR = [
    "log_ratings", "log_reviews", "books_count",
    "original_publication_year", "title_len",
]
TARGET = "average_rating"


# ----------------------------------------------------------------------
# 2) The network
# ----------------------------------------------------------------------
def build_model():
    """StandardScaler -> 2 hidden layers (64, 32) -> one linear output."""
    return make_pipeline(
        StandardScaler(),
        MLPRegressor(
            hidden_layer_sizes=(64, 32),
            activation="relu",
            solver="adam",
            alpha=1e-4,               # L2 regularisation
            learning_rate_init=1e-3,
            batch_size=64,
            max_iter=3000,
            early_stopping=True,      # hold out 10% of train to stop on time
            validation_fraction=0.1,
            n_iter_no_change=30,
            random_state=RANDOM_STATE,
        ),
    )


def evaluate(y_true, y_pred):
    return {
        "R2": r2_score(y_true, y_pred),
        "MAE": mean_absolute_error(y_true, y_pred),
        "RMSE": mean_squared_error(y_true, y_pred) ** 0.5,
    }


def main():
    df = load_books()
    print(f"Books loaded: {len(df)}")
    print(f"Target range: {df[TARGET].min():.2f} - {df[TARGET].max():.2f} "
          f"(mean {df[TARGET].mean():.2f}, std {df[TARGET].std():.2f})")

    X = df[FEATURES_FULL].to_numpy(dtype=float)
    y = df[TARGET].to_numpy(dtype=float)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE
    )
    print(f"Train: {len(X_train)} books   Test: {len(X_test)} books")

    # ---- baseline: always predict the mean rating --------------------
    base_pred = np.full_like(y_test, y_train.mean())
    base = evaluate(y_test, base_pred)
    print(f"Baseline (mean)        R2 {base['R2']:+.3f}  MAE {base['MAE']:.3f}  RMSE {base['RMSE']:.3f}")

    # ---- linear regression, for comparison ---------------------------
    lin = make_pipeline(StandardScaler(), LinearRegression()).fit(X_train, y_train)
    lin_m = evaluate(y_test, lin.predict(X_test))
    print(f"Linear regression      R2 {lin_m['R2']:+.3f}  MAE {lin_m['MAE']:.3f}  RMSE {lin_m['RMSE']:.3f}")

    # ---- the neural network ------------------------------------------
    net = build_model()
    net.fit(X_train, y_train)
    pred = net.predict(X_test)
    net_m = evaluate(y_test, pred)
    mlp = net.named_steps["mlpregressor"]
    print(f"MLPRegressor (64,32)   R2 {net_m['R2']:+.3f}  MAE {net_m['MAE']:.3f}  RMSE {net_m['RMSE']:.3f}")
    print(f"Epochs run: {mlp.n_iter_}")

    # ---- ablation: same network without the author features ----------
    Xa = df[FEATURES_NO_AUTHOR].to_numpy(dtype=float)
    Xa_train, Xa_test, _, _ = train_test_split(
        Xa, y, test_size=0.2, random_state=RANDOM_STATE
    )
    net_a = build_model().fit(Xa_train, y_train)
    abl_m = evaluate(y_test, net_a.predict(Xa_test))
    print(f"MLP without author     R2 {abl_m['R2']:+.3f}  MAE {abl_m['MAE']:.3f}  RMSE {abl_m['RMSE']:.3f}")


    # ---- second experiment: rating tier classification ---------------
    # Same features, but the output is a class instead of a number:
    # Low / Medium / High, split at the 33rd and 66th percentile.
    cuts = df[TARGET].quantile([1 / 3, 2 / 3]).to_numpy()
    y_cls = np.digitize(df[TARGET].to_numpy(), cuts)
    Xc_train, Xc_test, yc_train, yc_test = train_test_split(
        X, y_cls, test_size=0.2, random_state=RANDOM_STATE, stratify=y_cls
    )
    clf = make_pipeline(
        StandardScaler(),
        MLPClassifier(
            hidden_layer_sizes=(64, 32), activation="relu", solver="adam",
            alpha=1e-4, learning_rate_init=1e-3, max_iter=3000,
            early_stopping=True, n_iter_no_change=30, random_state=RANDOM_STATE,
        ),
    )
    clf.fit(Xc_train, yc_train)
    yc_pred = clf.predict(Xc_test)
    clf_acc = accuracy_score(yc_test, yc_pred)
    logit = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))
    logit.fit(Xc_train, yc_train)
    logit_acc = accuracy_score(yc_test, logit.predict(Xc_test))
    cm = confusion_matrix(yc_test, yc_pred)
    print(f"Tier cuts: {cuts[0]:.2f} / {cuts[1]:.2f}")
    print(f"Tier accuracy: MLP {clf_acc:.3f}   logistic regression {logit_acc:.3f}")

    # ---- figure 1: learning curves -----------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.6))
    axes[0].plot(mlp.loss_curve_, color="#1f77b4", linewidth=2)
    axes[0].set_yscale("log")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Training loss (MSE, log scale)")
    axes[0].set_title("(a) Training loss")
    axes[0].grid(alpha=0.3)
    if hasattr(mlp, "validation_scores_"):
        axes[1].plot(mlp.validation_scores_, color="#d62728", linewidth=2)
        axes[1].set_xlabel("Epoch")
        axes[1].set_ylabel("Validation R-squared")
        axes[1].set_title("(b) Validation R-squared")
        axes[1].grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig("fig1_learning_curve.png", dpi=200)
    plt.close()

    # ---- figure 2: predicted vs actual -------------------------------
    plt.figure(figsize=(5.6, 5.2))
    plt.scatter(y_test, pred, s=9, alpha=0.35, color="#2a9d8f", edgecolors="none")
    lo, hi = min(y_test.min(), pred.min()), max(y_test.max(), pred.max())
    plt.plot([lo, hi], [lo, hi], "k--", linewidth=1.2, label="Perfect prediction")
    plt.xlabel("Actual average rating")
    plt.ylabel("Predicted average rating")
    plt.title(f"Prediction on {len(y_test)} unseen books (R2 = {net_m['R2']:.3f})")
    plt.grid(alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig("fig2_prediction_scatter.png", dpi=200)
    plt.close()

    # ---- figure 3: ablation bar chart --------------------------------
    labels = ["Baseline\n(mean)", "MLP\nwithout author", "Linear\nregression", "MLP\n(full)"]
    values = [max(base["R2"], 0), abl_m["R2"], lin_m["R2"], net_m["R2"]]
    colors = ["#adb5bd", "#f4a261", "#8ecae6", "#2a9d8f"]
    plt.figure(figsize=(6.4, 3.8))
    bars = plt.bar(labels, values, color=colors)
    for b, v in zip(bars, values):
        plt.text(b.get_x() + b.get_width() / 2, v + 0.01, f"{v:.3f}",
                 ha="center", fontsize=9)
    plt.ylabel("R-squared on the test set")
    plt.title("Contribution of the author track-record features")
    plt.ylim(0, 0.8)
    plt.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig("fig3_ablation.png", dpi=200)
    plt.close()


    # ---- figure 4: confusion matrix of the tier classifier -----------
    fig, ax = plt.subplots(figsize=(4.6, 4.0))
    im = ax.imshow(cm, cmap="Blues")
    names = ["Low", "Medium", "High"]
    ax.set_xticks(range(3)); ax.set_xticklabels(names)
    ax.set_yticks(range(3)); ax.set_yticklabels(names)
    ax.set_xlabel("Predicted tier"); ax.set_ylabel("Actual tier")
    ax.set_title(f"Rating tier confusion matrix (accuracy {clf_acc:.1%})")
    for i in range(3):
        for j in range(3):
            ax.text(j, i, cm[i, j], ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black", fontsize=10)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    plt.tight_layout()
    plt.savefig("fig4_confusion.png", dpi=200)
    plt.close()

    # ---- a few concrete predictions for the report -------------------
    test_rows = df.iloc[len(X_train):].copy()
    test_rows["pred"] = pred
    pool = test_rows.sample(40, random_state=7)
    bad = ("shit", "fuck", "bitch", "cunt", "dick", "porn", "sex")
    pool = pool[~pool["title"].str.lower().str.contains("|".join(bad), na=False)]
    sample = pool.head(6)[["title", "authors", TARGET, "pred"]]
    print("\nExample predictions:")
    for _, r in sample.iterrows():
        print(f"  {r['title'][:42]:44s} {r['authors'][:18]:20s} "
              f"actual {r[TARGET]:.2f}  predicted {r['pred']:.2f}")

    # ---- save the numbers so the report builder can use them ---------
    import json
    json.dump(
        {
            "n_books": int(len(df)),
            "n_train": int(len(X_train)),
            "n_test": int(len(X_test)),
            "target_min": float(df[TARGET].min()),
            "target_max": float(df[TARGET].max()),
            "target_mean": float(df[TARGET].mean()),
            "target_std": float(df[TARGET].std()),
            "epochs": int(mlp.n_iter_),
            "clf_acc": float(clf_acc), "logit_acc": float(logit_acc),
            "clf_cuts": [float(cuts[0]), float(cuts[1])],
            "clf_cm": cm.tolist(),
            "baseline": base, "linear": lin_m, "mlp": net_m, "mlp_no_author": abl_m,
            "examples": [
                {"title": r["title"], "authors": r["authors"],
                 "actual": float(r[TARGET]), "pred": float(r["pred"])}
                for _, r in sample.iterrows()
            ],
        },
        open("metrics.json", "w"), indent=2,
    )
    print("\nSaved figures and metrics.json")


if __name__ == "__main__":
    main()
