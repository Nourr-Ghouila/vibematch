# Criteria: how VibeMatch describes a song

## Spotify's audio features

Nobody listened to the songs to rate them by hand: a Spotify algorithm analyzes the audio file and gives numbers. Most of them go from **0 to 1**, like a percentage.

| Feature | What it measures | Close to 0 | Close to 1 |
|---|---|---|---|
| **acousticness** | Are the instruments "unplugged"? | Electric or electronic (synth, electric guitar) | Acoustic (acoustic guitar, piano, violin, bare voice) |
| **energy** | How intense it feels: fast, loud, busy | Calm (lullaby) | Intense (metal, EDM) |
| **valence** | The mood, from sad to happy | Sad, dark, tense | Happy, positive |
| **danceability** | Is it easy to dance to? (regular rhythm, stable beat) | Not danceable | Very danceable |
| **instrumentalness** | Is there a voice? | Sung | No voice (classical, instrumental electronic) |
| **speechiness** | Is there speech? | Music | Only speech (audiobook, speech) |
| **liveness** | Was it recorded live? | Studio | Live, with an audience |
| **tempo** | The speed in beats per minute (BPM) | ~60 = slow | ~180 = very fast |
| **loudness** | The average volume in decibels (dB) | Always negative. E.g. −30 dB = very quiet | Close to 0 dB = very loud |

**Example**: *Billie Jean* is very danceable and loud, not very acoustic, sung and rather happy. A Chopin sonata is the opposite: very acoustic, calm, instrumental and not danceable.

## Which features matter for recommending?

VibeMatch doesn't look for the "best" music. It looks for songs that **sound like** what the person likes. So there are no good or bad features, only features that are useful to describe a vibe.

- **For the mood**, the two most important ones are **valence** (sad ↔ happy) and **energy** (calm ↔ intense). This is the mood map of the EDA (notebook 02, section 8), with its 4 areas:
  - happy + intense = party;
  - sad + intense = anger, tension;
  - sad + calm = melancholy;
  - happy + calm = peaceful.
- **For the atmosphere**, then come **acousticness** ("acoustic chill"), **danceability** ("night out"), **tempo** and **instrumentalness** ("music to study").
- **The 9 features of the table** make up the vector of each song, and we compare these vectors with the cosine similarity (notebook 04).
  - **speechiness** counts in this comparison. It is also used to spot audiobooks (above 0.66), which we remove from the recommendations.
  - **loudness** counts too, but it says a lot about the era of production (the "loudness war"). Notebook 04, section 7, compares the results with and without it.
- **What we leave out** when comparing the sound: **popularity** and **year**, because they describe success and era, not sound.
