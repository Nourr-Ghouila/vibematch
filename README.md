# 🎧 VibeMatch

[![tests](https://github.com/Nourr-Ghouila/vibematch/actions/workflows/tests.yml/badge.svg)](https://github.com/Nourr-Ghouila/vibematch/actions/workflows/tests.yml)

My final project for the GOMYCODE Data Scientist program: a music recommender built on 164,656 Spotify songs from 1921 to 2020. It's live at https://vibematch-9inh.onrender.com (free hosting, so the first load can take a minute).

You can pick a song and get others that sound like it, or choose three songs you like on your first visit and get recommendations right away. Both use cosine similarity on 9 standardized audio features. "For you" adds ALS, trained on the Last.fm-1K listening histories I matched to the catalog.

![Home page](docs/screenshots/home.jpg)

<img src="docs/screenshots/more-like-this.jpg" alt="More like this" width="49%"> <img src="docs/screenshots/for-you.jpg" alt="For you" width="49%">

## Key features

- More like this: pick any song and get eight that sound close to it, with a 30-second preview.
- Instant start: choose three songs you like and get recommendations right away, no account needed.
- For you: picks based on what people with a similar taste listen to.
- Mood: describe a mood in English ("sad songs to cry to") and get songs from the closest of 25 sound groups.

## How it works

More like this ranks songs by cosine similarity on standardized audio features (energy, acousticness, tempo, valence...). For you uses ALS, a matrix factorization model for implicit feedback. A visitor only gives three songs, so I compute their taste vector on the fly from the ALS song vectors and blend it with a same-artist rule, with a weight learned on a validation split.

Mood uses [minishlab/potion-base-8M](https://huggingface.co/minishlab/potion-base-8M), a small pretrained text model from Hugging Face (model2vec, MIT license). It's saved in `app/mood_model/` with its model card, so the server never downloads it. It turns the query and the names of the 25 sound groups into vectors, and the closest name gives the group. The model is a table of word vectors, so it runs with NumPy only, adds about 75 MB of memory and answers in under 1 ms. A multilingual model understood French much better but needed about 460 MB, more than the free server has.

I also tried a small PyTorch network that learns song vectors from songs played together. I set the bar it had to clear before training it, it didn't, so it stayed in the notebooks.

## Results

I evaluate on a time split of the Last.fm listens: for each user, the oldest 80% to learn and the newest 20% to test, so the model never sees what it has to predict.

| Method | Precision@10 | NDCG@10 |
|---|---|---|
| Random | 0.004 | 0.004 |
| Popularity | 0.119 | 0.126 |
| Audio cosine | 0.012 | 0.011 |
| ALS | 0.280 | 0.294 |

ALS finds about 2.3 times more of the songs people played next than just recommending the hits. That's with each user's full history, though. In the app a visitor only gives three songs, which is much harder: there the blend reaches 0.141 NDCG@10 against 0.124 for the hits (a bit below the table because, like the app, it keeps 2 songs per artist).

I checked these gaps with a paired bootstrap on the users ([notebook 09](notebooks/09_robustness.ipynb)). The full-history gap is solid (+0.169, 95% interval 0.152 to 0.186). With three songs the blend beats ALS alone by a small but real 0.009, and the hits by 0.017 (0.004 to 0.029). ALS alone isn't clearly better than the hits with three songs, its interval contains 0.

The more songs you give, the better it gets: 0.099 with 1 song (worse than the hits), 0.141 with 3, 0.162 with 5 and 0.199 with 10.

For Mood there's no listening data to test on, so I wrote 20 requests in English and French with a rule on the audio features or the tags for each one, before running anything ([notebook 12](notebooks/12_mood_search.ipynb)). In English it gets 0.505 NDCG@10 against 0.083 for the most popular songs, a clear gap, but it isn't clearly better than a keyword match on the group names (0.348, the interval of the gap touches 0). In French it doesn't work yet: 8 queries out of 20 are understood. By hand, 17 of the 35 songs I checked fit the request. The search goes by sound, not genre, so two Christmas carols come up for calm requests like piano jazz or music to fall asleep.

## Measuring it with real users

The offline numbers only tell me the model finds songs people played later. With real visitors, I would follow three things: how often they click a recommended song, how long they listen to its 30-second preview, and how many songs they skip after a few seconds. The app doesn't record any of this yet.

To check that For you is worth it, I would run an A/B test: each new visitor is randomly given either For you or the most popular songs, and I compare the listening time per visitor between the two groups. I would fix the number of visitors before starting, so I don't stop the test as soon as one side looks better.

A visitor's taste is computed from their three songs when they arrive, so new visitors don't need a new model. I would retrain ALS for new songs, which have no vector until people listen to them, and when tastes change. Once a week would be enough to start, and I would only put the new model online if it does at least as well as the old one on the latest listens.

## Tech stack

Python, pandas, NumPy, scikit-learn, implicit, PyTorch, Hugging Face (model2vec), Flask, Deezer API, Render.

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

To rebuild everything from the raw data, put the [Spotify dataset](https://www.kaggle.com/datasets/vatsalmavani/spotify-dataset) in `data/raw/Spotify/` and [Last.fm-1K](https://zenodo.org/records/6090214) in `data/raw/lastfm-1k/`, install `requirements.txt` and run `python src/rebuild.py`. It runs the notebooks in order, rebuilds the app files and the tests (`--app-only` skips the notebooks). `app/model_info.json` records the data period, the settings and the test results of the model the app uses.

## Data and limitations

The catalog stops in 2020 and the Last.fm listens go from 2005 to 2009, for about 1,000 users. Both lean towards popular songs. Because of those dates, For you also leans towards the 2000s: 45% of its picks come from the decade of your songs, while Last.fm users played 33% of their next songs in that decade. Mood only understands English, and its group names come from the same audio features as the rules I test it with, so its score is partly circular. The cleaning and the evaluation are detailed in the [notebooks](notebooks/).

## Project status

Done: data cleaning and analysis, More like this, Instant start, For you, the evaluation against baselines and its robustness checks, the clustering of the songs into 25 sound groups ([notebook 10](notebooks/10_clustering.ipynb)), the GOMYCODE recommendation lab redone on the project's own data and rules ([notebook 11](notebooks/11_recommendation_lab.ipynb)), and Mood. Future work: let visitors add up to 10 songs, listening sessions and tags as extra signals, Mood in French, a variety slider.

Nour Ghouila
