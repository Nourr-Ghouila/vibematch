# 🎧 VibeMatch

VibeMatch is a hybrid music recommendation system I'm building as my final project for the GOMYCODE Data Scientist program.

It started from a simple frustration: with millions of songs available, I keep going back to the same artists, and generic playlists like "Top 50" are the same for everyone. They don't know what I like, and they don't know my mood. With VibeMatch, I want to find songs that match my vibe: ones that sound like a track I love, that people with similar taste enjoy, or that fit how I feel right now, even on my very first visit.

## Project status

The project is in progress. Here is where each part stands:

| Part | Status |
|---|---|
| Data loading and cleaning | Done |
| Exploratory data analysis | Done |
| More like this (audio similarity) and instant start | Done |
| For you (collaborative filtering) | In progress: ALS trained and evaluated in notebook 06, not in the app yet |
| Hybrid ranking, variety slider, explanations and feedback | Planned |
| Evaluation against baselines | In progress: ALS against random, popularity and audio cosine (precision, recall, NDCG@10) |
| Web app (Flask) | In progress: More like this and Instant start work |
| Insights | Planned |
| Mood playlists | Planned (optional) |
| Mood search | Planned (optional) |
| Genre detection | Planned (optional) |

## Features

- **More like this**: pick a song and get tracks with a similar sound, even from different artists
- **For you**: personalized recommendations learned from the listening habits of people with similar taste
- **Instant start**: new users choose three songs or genres they like and get recommendations right away, with no listening history needed
- **Mood search**: describe what you want in plain French or English ("something calm to study late at night") and get matching songs
- **Mood playlists**: automatic playlists such as "Acoustic chill", "Energy" or "Party"
- **Genre detection**: upload an MP3, VibeMatch listens to it, predicts its genre with a confidence score and suggests similar songs from the catalog
- **Variety slider**: choose the balance between familiar picks and new discoveries
- **Explanations and feedback**: every recommendation says why it was suggested, and likes and dislikes refine the next ones
- **Insights**: charts on genres, moods and a century of musical trends

## My approach

I chose a hybrid approach because each recommendation method makes up for the weaknesses of the others:

- **Audio similarity**: each song is described by its audio features (energy, positivity, danceability, acousticness, tempo…). I compare them with cosine similarity, which works even for a brand-new user with no history.
- **Collaborative filtering**: I use real listening histories and an ALS matrix factorization model to learn hidden tastes shared by listeners. This is what brings surprise and discovery beyond songs that simply sound alike.
- **Natural language mood search**: I turn song descriptions and user requests into vectors with Sentence-BERT, so the search understands the meaning of a sentence rather than matching keywords ("revise" can find "study").
- **Genre detection with deep learning**: I convert audio into mel-spectrograms and train a CNN on them, then compare it with a fine-tuned pre-trained model.

The results are combined into one final list, then re-ranked to keep it varied and avoid recommending only the most popular songs. I evaluate each model against simple baselines (most popular songs and random picks) to check that it actually adds value.

## Data

The song catalog comes from the [Spotify Dataset on Kaggle](https://www.kaggle.com/datasets/vatsalmavani/spotify-dataset): about 170,000 tracks released between 1921 and 2020, each described by its audio features. After cleaning (duplicates and tracks Spotify could not analyze removed), 164,656 songs remain.

The `data/` folder is not on GitHub: download the CSV files from Kaggle and put them in `data/raw/Spotify/`, then run `notebooks/03_data_cleaning.ipynb` to recreate `data/processed/data_clean.csv`.

Main limitations I keep in mind:

- the catalog stops in 2020, so recent songs are missing;
- many years have exactly 2,000 tracks, which suggests a cap per year, so a 1950s song is as present as a 2010s one, which is not how people listen today;
- popularity was measured at one moment, so old tracks almost all have a very low score;
- there is no genre per track, and old decades contain many audiobooks, which I flag so they can be excluded from recommendations.

Every cleaning decision and the full analysis of these limits are in [notebooks/03_data_cleaning.ipynb](notebooks/03_data_cleaning.ipynb).

## Getting started

```bash
git clone https://github.com/Nourr-Ghouila/vibematch.git
cd vibematch

python -m venv .venv
.venv\Scripts\activate          # Windows
# source .venv/bin/activate     # macOS / Linux

pip install -r requirements.txt
```

The main catalog comes from the [Spotify Dataset on Kaggle](https://www.kaggle.com/datasets/vatsalmavani/spotify-dataset). The CSV files go in `data/raw/Spotify/`.

To launch the web app on your computer:

```bash
python src/build_app_data.py          # builds the light catalog used by the app (after notebook 03)
flask --app app.server run            # then open http://127.0.0.1:5000
```

The training script for the other recommenders is not built yet.

## Tech stack

- **Data**: pandas, NumPy, SQLite
- **Machine learning**: scikit-learn (cosine similarity, K-Means), implicit (ALS)
- **Deep learning**: PyTorch, librosa (mel-spectrograms, CNN, transfer learning)
- **NLP**: sentence-transformers, FAISS
- **Visualization**: Matplotlib, Seaborn, Plotly, Tableau Public
- **Web app**: Flask, Jinja HTML templates, CSS and a little JavaScript (light and dark mode), Deezer API for covers and 30-second previews

The project specification planned a Streamlit app. On my instructor's advice, I built it with Flask instead: it is a real web framework used in companies, and it lets me design my own interface, with a light and dark mode and shareable links, which Streamlit did not allow.

## Project structure

```
vibematch/
├── app/            Flask web app (server, HTML templates, CSS, JavaScript)
├── src/            data loading, preparation, recommendation engine
├── notebooks/      my exploration and modeling choices
├── models/         trained models
├── data/           raw and processed data
└── requirements.txt
```

---

Nour Ghouila · Data Scientist in training, GOMYCODE
