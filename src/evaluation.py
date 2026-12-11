"""Shared evaluation for the recommenders (same split, same metrics, same protocol for every method)."""
import numpy as np

K = 10


def time_split(df, share=0.2, min_songs=5):
    """True for each user's most recent songs (the held-out part), False for the rest.

    Users with fewer than min_songs songs keep everything on the training side.
    """
    time_rank = df.groupby("user")["last_play"].rank(method="first", pct=True)
    songs_per_user = df.groupby("user")["id"].transform("size")
    return (time_rank > 1 - share) & (songs_per_user >= min_songs)


def precision_recall_at_k(recommended, relevant, k=K):
    hits = len(set(recommended[:k]) & relevant)
    return hits / k, hits / len(relevant)


def ndcg_at_k(recommended, relevant, k=K):
    dcg = sum(1 / np.log2(position + 1)
              for position, song in enumerate(recommended[:k], start=1) if song in relevant)
    idcg = sum(1 / np.log2(position + 1) for position in range(1, min(k, len(relevant)) + 1))
    return dcg / idcg


def evaluate(recommendations, test_sets, k=K):
    """Mean precision@k, recall@k and NDCG@k over the users of test_sets."""
    scores = [(*precision_recall_at_k(recommendations[user], relevant, k), ndcg_at_k(recommendations[user], relevant, k))
              for user, relevant in test_sets.items()]
    return dict(zip([f"precision@{k}", f"recall@{k}", f"ndcg@{k}"], np.mean(scores, axis=0)))


def per_user_scores(recommendations, test_sets, k=K):
    """The 3 metrics for each user (one row per user), to compare methods user by user (bootstrap)."""
    import pandas as pd
    rows = {user: (*precision_recall_at_k(recommendations[user], relevant, k), ndcg_at_k(recommendations[user], relevant, k))
            for user, relevant in test_sets.items()}
    return pd.DataFrame.from_dict(rows, orient="index", columns=[f"precision@{k}", f"recall@{k}", f"ndcg@{k}"])


def paired_bootstrap(a, b, n_resamples=2000, seed=0):
    """95% interval of mean(a - b), drawing the users again with replacement.

    a and b are the scores of two methods for the same users, in the same order. If the interval
    does not contain 0, the gap is not just the luck of which users happen to be in the test.
    """
    gaps = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    draws = np.random.default_rng(seed).integers(0, len(gaps), size=(n_resamples, len(gaps)))
    means = gaps[draws].mean(axis=1)
    return gaps.mean(), np.percentile(means, 2.5), np.percentile(means, 97.5)


def drop_seen(ranked_songs, seen, k=K):
    return [song for song in ranked_songs if song not in seen][:k]


def popularity_recommendations(train, train_sets, users, k=K):
    # stable sort so songs with the same number of listeners always come in the same order
    popular = train.groupby("id")["user"].nunique().sort_values(ascending=False, kind="stable").index
    return {user: drop_seen(popular[:k + len(train_sets[user])], train_sets[user], k) for user in users}


def profile_recommendations(vectors, song_ids, train_sets, users, k=K):
    """Content methods: mean vector of the user's train songs, then the top k songs by cosine.

    vectors[i] is the vector of song_ids[i]. The rows are scaled to length 1 here,
    so any song embedding (raw features or learned) goes through exactly the same code.
    """
    lengths = np.linalg.norm(vectors, axis=1, keepdims=True)
    unit = vectors / np.where(lengths == 0, 1, lengths)
    position = {song: i for i, song in enumerate(song_ids)}
    recos = {}
    for user in users:
        seen = train_sets[user]
        profile = unit[[position[song] for song in seen]].mean(axis=0)
        scores = unit @ (profile / np.linalg.norm(profile))
        top = np.argsort(-scores)[:k + len(seen)]
        recos[user] = drop_seen(song_ids[top], seen, k)
    return recos
