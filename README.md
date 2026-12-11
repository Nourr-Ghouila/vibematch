# 🎧 VibeMatch

[![tests](https://github.com/Nourr-Ghouila/vibematch/actions/workflows/tests.yml/badge.svg)](https://github.com/Nourr-Ghouila/vibematch/actions/workflows/tests.yml)

My final project for the GOMYCODE Data Scientist program: a music recommender built on 164,656 Spotify songs from 1921 to 2020. It's live at https://vibematch-9inh.onrender.com (free hosting, so the first load can take a minute).

You can pick a song and get others that sound like it, or choose three songs you like on your first visit and get recommendations right away. Both use cosine similarity on 9 standardized audio features. "For you" adds ALS, trained on the Last.fm-1K listening histories I matched to the catalog.

## Key features

- More like this: pick any song and get eight that sound close to it, with a 30-second preview.
- Instant start: choose three songs you like and get recommendations right away, no account needed.
- For you: picks based on what people with a similar taste listen to.

## How it works

More like this ranks songs by cosine similarity on standardized audio features (energy, acousticness, tempo, valence...). For you uses ALS, a matrix factorization model for implicit feedback. A visitor only gives three songs, so I compute their taste vector on the fly from the ALS song vectors and blend it with a same-artist rule, with a weight learned on a validation split.

I also tried a small PyTorch network that learns song vectors from songs played together. I set the bar it had to clear before training it, it didn't, so it stayed in the notebooks.

## Results

I evaluate on a time split of the Last.fm listens: for each user, the oldest 80% to learn and the newest 20% to test, so the model never sees what it has to predict.

| Method | Precision@10 | NDCG@10 |
|---|---|---|
| Random | 0.004 | 0.004 |
| Popularity | 0.119 | 0.126 |
| Audio cosine | 0.012 | 0.011 |
| ALS | 0.280 | 0.294 |

ALS finds about 2.3 times more of the songs people played next than just recommending the hits. That's with each user's full history, though. In the app a visitor only gives three songs, which is much harder: there the blend reaches 0.141 NDCG@10 against 0.124 for the hits, and For you gets better the more songs it knows about you.

## Tech stack

Python, pandas, NumPy, scikit-learn, implicit, PyTorch, Flask, Deezer API, Render.

## Commands to run it

The data the app needs is already in `app/`, so this is enough to run it locally:

```bash
git clone https://github.com/Nourr-Ghouila/vibematch.git
cd vibematch
python -m venv .venv
.venv\Scripts\activate            # macOS / Linux: source .venv/bin/activate
pip install -r app/requirements.txt
flask --app app.server run        # then open http://127.0.0.1:5000
```

The tests don't need the data or the network: `pip install -r tests/requirements.txt`, then `pytest`. They also run on every pull request.

To rebuild everything from the raw data, put the [Spotify dataset](https://www.kaggle.com/datasets/vatsalmavani/spotify-dataset) in `data/raw/Spotify/` and [Last.fm-1K](http://ocelma.net/MusicRecommendationDataset/lastfm-1K.html) in `data/raw/lastfm-1k/`, install `requirements.txt` and run `python src/rebuild.py`. It runs the notebooks in order, rebuilds the app files and the tests (`--app-only` skips the notebooks). `app/model_info.json` records the data period, the settings and the test results of the model the app uses.

## Data and limitations

The catalog stops in 2020 and the Last.fm listens go from 2005 to 2009, for about 1,000 users. Both lean towards popular songs. Because of those dates, For you also leans towards the 2000s: 45% of its picks come from the decade of your songs, while Last.fm users played 33% of their next songs in that decade. The cleaning and the evaluation are detailed in the [notebooks](notebooks/).

## Project status

Done: data cleaning and analysis, More like this, Instant start, For you, the evaluation against baselines, and the clustering of the songs into 25 sound groups ([notebook 10](notebooks/10_clustering.ipynb)). Planned: mood playlists in the app, built on those clusters. Future work: listening sessions and tags as extra signals, mood search, a variety slider.

Nour Ghouila
