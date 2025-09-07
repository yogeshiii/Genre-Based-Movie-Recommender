import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from flask import Flask, render_template, request

movies = pd.read_csv("movies.csv")
# print(movies.head())


tfidf = TfidfVectorizer(stop_words='english')
tfidf_matrix = tfidf.fit_transform(movies['genres']) 
cosine_sim = cosine_similarity(tfidf_matrix, tfidf_matrix)

def recommend(title, top_n = 5):
    if title not in movies['title'].values:
        return["Movie not found!"]
    idx = movies[movies['title'] == title].index[0]
    cosine_sim_row = cosine_similarity(tfidf_matrix[idx], tfidf_matrix).flatten()
    sim_scores = list(enumerate(cosine_sim_row))
    sim_scores = sorted(sim_scores,key=lambda x: x[1],reverse=True)
    sim_scores = sim_scores[1:top_n+1]
    movies_indices = [i[0] for i in sim_scores]
    return movies['title'].iloc[movies_indices].tolist()

# print(recommend("The Boy Next Door (2015)"))

