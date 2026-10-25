# Netflix Viewer Preference Prediction

### Telugu Movie Exploratory Data Analysis and Content-Based Recommendation System

## 1. Project Overview

This project explores movie data and develops a content-based recommendation prototype as part of the Netflix Viewer Preference Prediction case study.

The project uses Telugu movie metadata, including genres, descriptions, and ratings, to analyze movie characteristics and recommend movies similar to a selected title.

**Note:** The dataset is Telugu movie metadata, not actual Netflix user viewing history or internal Netflix data.

## 2. Project Objectives

- Understand and preprocess movie data.
- Explore movie genres, ratings, and release years.
- Visualize important patterns using graphs.
- Build a content-based recommendation system.
- Use TF-IDF to represent movie descriptions numerically.
- Use cosine similarity to find similar movies.
- Test recommendations and document the results.

## 3. Dataset

**Dataset:** TeluguMovies dataset

**Source:** Hugging Face

The dataset contains information such as:

- Movie title
- Release year
- Certificate
- Genre
- Overview
- Runtime
- Rating
- Number of ratings

Dataset source: https://huggingface.co/datasets/rohitvaddepalli/TeluguMovies

## 4. Technologies Used

- Python
- Pandas
- Scikit-learn
- Matplotlib
- Google Colab
- GitHub

## 5. Project Workflow

1. Load the dataset.
2. Inspect and clean the data.
3. Perform exploratory data analysis (EDA).
4. Create visualizations.
5. Prepare movie genres and descriptions.
6. Apply TF-IDF vectorization.
7. Calculate cosine similarity.
8. Recommend similar movies.
9. Test the recommendation function.
10. Export recommendation results.

## 6. Machine Learning Algorithms

### TF-IDF

TF-IDF converts movie genres and descriptions into numerical feature vectors.

### Cosine Similarity

Cosine similarity measures the similarity between movie feature vectors. The system ranks movies by their similarity to the selected title.

### Recommendation Approach

The project uses content-based filtering. It recommends movies based on their metadata rather than individual users' viewing histories.

## 7. Exploratory Data Analysis

The EDA examines:

- Distribution of movie genres
- Distribution of movie ratings
- Number of records by release year
- Summary statistics and highly rated movies

The visualizations help describe patterns in the available dataset.

## 8. Project Structure

```text
netflix-ml-case-study/
├── data/
│   ├── raw/
│   │   └── TeluguMovies_dataset.csv
│   └── processed/
│       └── TeluguMovies_cleaned.csv
├── notebooks/
│   └── Netflix_Telugu_Movie_EDA.ipynb
├── reports/
│   └── figures/
├── src/
│   └── recommendation.py
└── README.md
```

## 9. Results

The project builds a content-based recommendation prototype that returns movies with similar genres and descriptions.

The recommendation output includes movie titles, genres, ratings, and similarity scores.

Similarity scores represent textual similarity; they do not directly measure viewer satisfaction or recommendation accuracy.

## 10. Limitations

- The dataset does not contain actual Netflix viewer histories.
- The model does not learn individual user preferences.
- The dataset does not contain subscription cancellation labels.
- Churn prediction and actual engagement improvement have not been measured.
- Recommendations are based on movie genres and descriptions.

## 11. Future Enhancements

- Incorporate legitimate user–movie interaction data.
- Explore collaborative filtering and hybrid recommendation methods.
- Evaluate recommendation quality using suitable test data.
- Develop a simple user interface.
- Explore churn prediction using a separate, properly labelled dataset.

## 12. Conclusion

This project demonstrates exploratory data analysis and a content-based movie recommendation method using Python and machine learning techniques. It provides a foundation for further development using real user-interaction data and formal recommendation evaluation.

## Author

Developed as a team case study on Netflix Viewer Preference Prediction.
