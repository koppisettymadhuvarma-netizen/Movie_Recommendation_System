import streamlit as st
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Load dataset
df = pd.read_csv("movies.csv.csv")

movies = df[['title', 'overview']]
movies = movies.fillna('')

cv = CountVectorizer(max_features=5000, stop_words='english')
vectors = cv.fit_transform(movies['overview']).toarray()

similarity = cosine_similarity(vectors)

def recommend(movie):

    try:
        movie_index = movies[movies['title'] == movie].index[0]

        distances = similarity[movie_index]

        movie_list = sorted(
            list(enumerate(distances)),
            reverse=True,
            key=lambda x: x[1]
        )[1:6]

        recommendations = []

        for i in movie_list:
            recommendations.append(movies.iloc[i[0]].title)

        return recommendations

    except:
        return ["Movie Not Found"]

# Streamlit UI
st.title("🎬 Movie Recommendation System")

movie_name = st.text_input("Enter Movie Name")

if st.button("Recommend"):

    results = recommend(movie_name)

    st.subheader("Recommended Movies:")

    for movie in results:
        st.write(movie)