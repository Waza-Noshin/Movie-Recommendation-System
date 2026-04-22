from flask import Flask, request, render_template, jsonify
import pickle
import numpy as np

app = Flask(__name__)

# Load movie data
print("Loading movie data...")
with open('models/movie_data.pkl', 'rb') as f:
    movie_data = pickle.load(f)

movies = movie_data['movies']
similarity = movie_data['similarity']
titles = movie_data['titles']

print(f"✅ Loaded {len(movies)} movies")

def recommend_movies(movie_title, top_n=5):
    # Find movie index
    if movie_title not in titles:
        return []
    
    idx = titles.index(movie_title)
    
    # Get similarity scores
    scores = list(enumerate(similarity[idx]))
    scores = sorted(scores, key=lambda x: x[1], reverse=True)
    
    # Get top N similar movies (excluding itself)
    scores = scores[1:top_n+1]
    
    recommendations = []
    for i, score in scores:
        recommendations.append({
            'title': movies[i]['title'],
            'genre': movies[i]['genre'],
            'rating': movies[i]['rating'],
            'similarity': round(score * 100, 2)
        })
    
    return recommendations

@app.route('/')
def home():
    return render_template('index.html', movies=titles)

@app.route('/recommend', methods=['POST'])
def recommend():
    try:
        data = request.get_json()
        movie_title = data.get('movie', '')
        
        if not movie_title:
            return jsonify({'success': False, 'error': 'No movie selected'})
        
        recommendations = recommend_movies(movie_title)
        
        if not recommendations:
            return jsonify({'success': False, 'error': 'Movie not found'})
        
        return jsonify({
            'success': True,
            'recommendations': recommendations
        })
    
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)})

if __name__ == '__main__':
    import webbrowser
    webbrowser.open('http://127.0.0.1:5000')
    app.run(debug=True, port=5000)