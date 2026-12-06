# VibeMatch

My final project for the GOMYCODE Data Scientist program: a music recommender built on 164,656 Spotify songs from 1921 to 2020. It's live at https://vibematch-9inh.onrender.com (free hosting, so the first load can take a minute).

You can pick a song and get others that sound like it, or choose three songs you like on your first visit and get recommendations right away. Both use cosine similarity on 9 standardized audio features. I'm now adding "For you", which uses ALS trained on the Last.fm-1K listening histories I matched to the catalog.

I evaluate everything against simple baselines on a time split of the Last.fm listens. ALS gets a precision@10 of 0.28, against 0.12 for just recommending the most popular songs and 0.01 for the audio cosine (details in [notebook 06](notebooks/06_als_recommendations.ipynb)). I also tried a small PyTorch model that learns song vectors from the song features. A simple same-artist rule beat it, so it stays in [notebook 07](notebooks/07_learned_song_vectors.ipynb).

The `data/` folder isn't on GitHub. Put the [Spotify dataset from Kaggle](https://www.kaggle.com/datasets/vatsalmavani/spotify-dataset) in `data/raw/Spotify/` and run [notebook 03](notebooks/03_data_cleaning.ipynb), which also explains the limits of the data (nothing after 2020, about 2,000 songs per year, no genre per song).

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python src/build_app_data.py
flask --app app.server run
```

The spec asked for Streamlit. I went with Flask on my instructor's advice, to build my own interface.

Nour Ghouila
