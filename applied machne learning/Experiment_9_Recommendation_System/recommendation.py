import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity

ratings = {
    "User": ["A", "A", "A", "B", "B", "C", "C", "C", "D", "D", "E", "E"],
    "Movie": ["Avatar", "Titanic", "Avengers", "Avatar", "Titanic",
              "Avengers", "Joker", "Titanic", "Avatar", "Joker",
              "Avengers", "Joker"],
    "Rating": [5, 4, 5, 4, 5, 4, 5, 3, 5, 4, 4, 5]
}

df = pd.DataFrame(ratings)

user_movie_matrix = df.pivot_table(
    index="User",
    columns="Movie",
    values="Rating"
).fillna(0)

similarity = cosine_similarity(user_movie_matrix.T)

similarity_df = pd.DataFrame(
    similarity,
    index=user_movie_matrix.columns,
    columns=user_movie_matrix.columns
)

def recommend_movies(movie_name, number_of_recommendations=3):
    if movie_name not in similarity_df.columns:
        print("Movie not found in dataset.")
        return

    recommendations = similarity_df[movie_name].sort_values(ascending=False)
    recommendations = recommendations.drop(movie_name)

    print("Movie Recommendation System")
    print("---------------------------")
    print("Movie selected:", movie_name)
    print("\nRecommended Movies:")

    for movie, score in recommendations.head(number_of_recommendations).items():
        print(movie, " | Similarity Score:", round(score, 2))

print("User-Movie Rating Matrix:")
print(user_movie_matrix)

print("\nMovie Similarity Matrix:")
print(similarity_df)

print()
recommend_movies("Avatar")