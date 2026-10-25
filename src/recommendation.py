
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


def build_recommendation_model(csv_path):
    df = pd.read_csv(csv_path)

    required_columns = [
        "Movie", "Genre", "Overview", "Rating", "No.of.Ratings"
    ]

    missing = [col for col in required_columns if col not in df.columns]

    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    movies = df[required_columns].copy()
    movies = movies.dropna(subset=["Movie"])
    movies["Genre"] = movies["Genre"].fillna("")
    movies["Overview"] = movies["Overview"].fillna("")
    movies = movies.drop_duplicates(subset=["Movie"])
    movies = movies.reset_index(drop=True)

    movies["features"] = (
        movies["Genre"] + " " + movies["Overview"]
    ).str.lower()

    vectorizer = TfidfVectorizer(stop_words="english")
    tfidf_matrix = vectorizer.fit_transform(movies["features"])
    similarity_matrix = cosine_similarity(tfidf_matrix)

    return movies, similarity_matrix


def recommend_movies(movies, similarity_matrix, movie_title, top_n=5):
    matches = movies[
        movies["Movie"].str.casefold() == movie_title.casefold()
    ]

    if matches.empty:
        raise ValueError(f"Movie not found: {movie_title}")

    movie_index = matches.index[0]
    scores = list(enumerate(similarity_matrix[movie_index]))
    scores.sort(key=lambda item: item[1], reverse=True)
    scores = [item for item in scores if item[0] != movie_index]

    top_scores = scores[:top_n]

    results = movies.iloc[
        [item[0] for item in top_scores]
    ][["Movie", "Genre", "Rating"]].copy()

    results["Similarity"] = [
        round(item[1], 3) for item in top_scores
    ]

    return results.reset_index(drop=True)
