import pandas as pd
import numpy as np
import pickle
import os
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

os.makedirs('models', exist_ok=True)

print("=" * 50)
print("MOVIE RECOMMENDATION SYSTEM - TRAINING")
print("=" * 50)

# Load dataset from CSV file
print("\n📥 Loading movie dataset from movies.csv...")

try:
    df = pd.read_csv('movies.csv')
    print(f"✅ Dataset loaded: {df.shape[0]} movies")
except FileNotFoundError:
    print("❌ movies.csv not found! Please make sure the file is in the same folder.")
    exit()

print("\n📊 First 5 movies:")
print(df[['title', 'genre', 'rating']].head())

# Create combined features for recommendation
df['combined'] = df['genre'] + " " + df['description']

# Create TF-IDF vectorizer and compute similarity
print("\n🔄 Computing movie similarities...")
vectorizer = TfidfVectorizer(stop_words='english', max_features=5000)
tfidf_matrix = vectorizer.fit_transform(df['combined'])
similarity_matrix = cosine_similarity(tfidf_matrix)

print(f"✅ Similarity matrix shape: {similarity_matrix.shape}")

# Save data
print("\n💾 Saving model...")
movie_data = {
    'movies': df[['title', 'genre', 'rating']].to_dict('records'),
    'similarity': similarity_matrix,
    'titles': df['title'].tolist()
}

with open('models/movie_data.pkl', 'wb') as f:
    pickle.dump(movie_data, f)

print("✅ Movie data saved to 'models/movie_data.pkl'")
print(f"\n📊 Total movies: {len(df)}")
print("=" * 50)