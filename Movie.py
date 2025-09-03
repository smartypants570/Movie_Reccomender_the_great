import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

def read_data():
    df=pd.read_csv("tmdb_5000_movies.csv")
    return df

def calculate_WR(df):
    C=df['vote_average'].mean()
    m=df['vote_count'].quantile(0.9)
    q_movies=df.copy().loc[df['vote_count']>=m]
    q_movies['score']=q_movies.apply(weighted_rating,axis=1,m=m,C=C)
    q_movies=q_movies.sort_values('score',ascending=False)
    print(q_movies.head(10))
    return q_movies

def weighted_rating(x,m,C):
    v=x['vote_count']
    R=x['vote_average']
    return (v/(v+m)*R)+(m/(v+m)*C)
def get_top10_movies_by_WR(q_movies):
    wr=q_movies[['title','score']].head(10)
    print(wr)
    st.dataframe(wr)

def get_top10_movies_by_popularity(df):
    df=df.sort_values('popularity', ascending=False)
    pop=df[['title','popularity']].head(10)
    st.dataframe(pop)
    
def create_tfidf_cosine_indx_matrix(df):
    df['overview']=df['overview'].fillna('')
    vectorizer=TfidfVectorizer(stop_words='english')
    tfidf_matrix=vectorizer.fit_transform(df['overview'])
    sim=cosine_similarity(tfidf_matrix,tfidf_matrix)
    indices=pd.Series(df.index,index=df['title']).drop_duplicates()
    return tfidf_matrix, sim, indices

def get_personalized_recommendation(title,sim,indices,df):
    idx=indices[title]
    sim_scores=list(enumerate(sim[idx]))
    sort_sim_scores=sorted(sim_scores,key=lambda x:x[1], reverse=True)
    sort_sim_scores=sort_sim_scores[1:11]

    
    
    movie_indices=[]
    for i in sort_sim_scores:
        movie_indices.append(i[0]) 
    print(movie_indices)
    st.dataframe(df['title'].iloc[movie_indices])


st.title("Movie Recommender System 🎬")
df=read_data()
q_movies=calculate_WR(df.copy())

tfidf_matrix, sim, indices=create_tfidf_cosine_indx_matrix(df.copy())
menu=st.sidebar.radio("Choose a Recommender Type:", 
                      ["Top 10 Movies by Weighted Rating",
                       "Top 10 Movies by Popularity",
                       "Get Personalized Reccomendations"])

if menu=="Top 10 Movies by Weighted Rating":
    get_top10_movies_by_WR(q_movies)

elif menu=="Top 10 Movies by Popularity":
    get_top10_movies_by_popularity(df.copy())

elif menu=="Get Personalized Reccomendations":
    st.write("Personalized Reccomender")
    selected_movies=["Harry Potter and the Chamber of Secrets",

      "Harry Potter and the Philosopher's Stone",

      "The Hobbit: The Desolation of Smaug", "Avatar", "Spider-Man 3",

      "Avengers: Age of Ultron", "Iron Man", "Iron Man 2",

      "X-Men: The Last Stand", "Star Trek Beyond", "The Fast and the Furious",

      "How to Train Your Dragon", "Mission: Impossible - Rogue Nation",

      "Minions"]
    title=st.selectbox("Select a movie", selected_movies)
    tfidf_matrix,sim,indices=create_tfidf_cosine_indx_matrix(df.copy())
    get_personalized_recommendation(title,sim,indices,df)

    