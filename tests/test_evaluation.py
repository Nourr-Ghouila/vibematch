import pandas as pd
import pytest

from src.evaluation import drop_seen, ndcg_at_k, popularity_recommendations, precision_recall_at_k, time_split

# 10 songs recommended, 4 really played next: c, f and j are found (positions 3, 6 and 10), z is missed
RECOMMENDED = list("abcdefghij")
PLAYED_NEXT = {"c", "f", "j", "z"}


def test_precision_and_recall_at_10():
    precision, recall = precision_recall_at_k(RECOMMENDED, PLAYED_NEXT, k=10)

    assert precision == 3 / 10
    assert recall == 3 / 4


def test_ndcg_at_10_computed_by_hand():
    # DCG = 1/log2(4) + 1/log2(7) + 1/log2(11) = 1.145, ideal DCG with 4 songs = 2.562
    assert ndcg_at_k(RECOMMENDED, PLAYED_NEXT, k=10) == pytest.approx(0.447, abs=0.001)


def test_ndcg_is_higher_when_the_hits_are_at_the_top():
    # the same 3 hits in positions 1, 2 and 3: DCG = 2.131
    hits_first = list("cfjabdeghi")
    assert ndcg_at_k(hits_first, PLAYED_NEXT, k=10) == pytest.approx(0.832, abs=0.001)


def test_ndcg_is_1_for_a_perfect_list_and_0_without_hits():
    assert ndcg_at_k(list("cfjz") + list("abdeghi")[:6], PLAYED_NEXT, k=10) == pytest.approx(1)
    assert ndcg_at_k(list("abdeghiklm"), PLAYED_NEXT, k=10) == 0


def test_time_split_keeps_the_most_recent_20_percent_of_each_user():
    listens = pd.DataFrame({
        "user": ["ann"] * 10 + ["bob"] * 3,
        "id": [f"s{i}" for i in range(10)] + ["s0", "s1", "s2"],
        "last_play": list(range(10)) + [5, 6, 7],
    })
    held_out = time_split(listens)

    # ann: her 2 most recent songs out of 10; bob has fewer than 5 songs, so nothing is held out
    assert listens[held_out]["id"].tolist() == ["s8", "s9"]
    assert not held_out[listens["user"] == "bob"].any()


def test_popularity_never_recommends_a_song_already_heard():
    train = pd.DataFrame({"user": ["u1", "u2", "u3", "u1", "u2", "u3"],
                          "id": ["hit", "hit", "hit", "second", "second", "third"]})
    train_sets = train.groupby("user")["id"].apply(set)

    recos = popularity_recommendations(train, train_sets, ["u1"], k=2)

    # u1 heard the 2 biggest hits, so only the third one is left
    assert recos["u1"] == ["third"]
    assert drop_seen(["a", "b", "c"], {"b"}, k=2) == ["a", "c"]


def test_per_user_scores_and_their_mean_match_evaluate():
    from src.evaluation import evaluate, per_user_scores
    recos = {"ann": RECOMMENDED, "bob": list("zyxwvutsrq")}
    truth = {"ann": PLAYED_NEXT, "bob": {"z"}}
    table = per_user_scores(recos, truth)
    assert table.loc["ann", "precision@10"] == 0.3 and table.loc["bob", "ndcg@10"] == 1
    assert table.mean().to_dict() == pytest.approx(evaluate(recos, truth))


def test_paired_bootstrap():
    from src.evaluation import paired_bootstrap
    # b is always 0.1 lower than a: the gap is exactly 0.1, so is its interval
    mean, low, high = paired_bootstrap([0.5, 0.3, 0.2, 0.4], [0.4, 0.2, 0.1, 0.3])
    assert (mean, low, high) == pytest.approx((0.1, 0.1, 0.1))
    # gaps of +1 and -1 for half of the users each: the interval contains 0
    mean, low, high = paired_bootstrap([1, 0] * 50, [0, 1] * 50)
    assert low < 0 < high
