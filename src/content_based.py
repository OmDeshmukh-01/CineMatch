"""
Content-Based Movie Recommendation System
Implements content-based filtering using TF-IDF and cosine similarity
"""

import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import pickle
import os
from typing import List, Tuple, Dict, Any
import warnings
warnings.filterwarnings('ignore')


class ContentBasedRecommender:
    """
    A class to implement content-based movie recommendations
    """
    
    def __init__(self, data_path: str = "../dataset"):
        """
        Initialize the Content-Based Recommender
        
        Args:
            data_path (str): Path to the dataset directory
        """
        self.data_path = data_path
        self.movies_df = None
        self.tfidf_matrix = None
        self.cosine_sim = None
        self.tfidf_vectorizer = None
        self.movie_indices = {}
        self.feature_weights = {
            'title': 0.3,
            'genres': 0.5,
            'overview': 0.2
        }
        
    def load_data(self) -> pd.DataFrame:
        """
        Load movie data
        
        Returns:
            pd.DataFrame: Movies DataFrame
        """
        try:
            movies_path = os.path.join(self.data_path, "movies.csv")
            self.movies_df = pd.read_csv(movies_path)
            
            # Create movie title to index mapping
            self.movies_df['clean_title'] = self.movies_df['title'].str.replace(r'\(\d{4}\)', '').str.strip()
            self.movie_indices = {title: idx for idx, title in enumerate(self.movies_df['clean_title'])}
            
            print(f"✅ Loaded {len(self.movies_df)} movies")
            return self.movies_df
            
        except FileNotFoundError:
            print(f"❌ Movies file not found at {movies_path}")
            raise
            
    def preprocess_text_features(self) -> pd.DataFrame:
        """
        Preprocess text features for content-based filtering
        
        Returns:
            pd.DataFrame: Preprocessed movies DataFrame
        """
        if self.movies_df is None:
            self.load_data()
            
        # Create combined features
        def create_combined_features(row):
            title = row['clean_title'].lower()
            genres = row['genres'].replace('|', ' ').lower()
            
            # Weight the features
            features = []
            features.extend([title] * int(self.feature_weights['title'] * 10))
            features.extend([genres] * int(self.feature_weights['genres'] * 10))
            
            return ' '.join(features)
        
        self.movies_df['combined_features'] = self.movies_df.apply(create_combined_features, axis=1)
        
        # Clean text
        self.movies_df['combined_features'] = self.movies_df['combined_features'].str.replace(r'[^\w\s]', ' ')
        self.movies_df['combined_features'] = self.movies_df['combined_features'].str.replace(r'\s+', ' ').str.strip()
        
        print("✅ Text features preprocessed")
        return self.movies_df
        
    def create_tfidf_matrix(self, max_features: int = 5000) -> np.ndarray:
        """
        Create TF-IDF matrix from movie features
        
        Args:
            max_features (int): Maximum number of features
            
        Returns:
            np.ndarray: TF-IDF matrix
        """
        if 'combined_features' not in self.movies_df.columns:
            self.preprocess_text_features()
            
        # Initialize TF-IDF Vectorizer
        self.tfidf_vectorizer = TfidfVectorizer(
            max_features=max_features,
            stop_words='english',
            ngram_range=(1, 2),
            min_df=2,
            max_df=0.8,
            sublinear_tf=True
        )
        
        # Create TF-IDF matrix
        self.tfidf_matrix = self.tfidf_vectorizer.fit_transform(self.movies_df['combined_features'])
        
        print(f"✅ TF-IDF matrix created: {self.tfidf_matrix.shape}")
        return self.tfidf_matrix
        
    def calculate_cosine_similarity(self) -> np.ndarray:
        """
        Calculate cosine similarity matrix
        
        Returns:
            np.ndarray: Cosine similarity matrix
        """
        if self.tfidf_matrix is None:
            self.create_tfidf_matrix()
            
        # Calculate cosine similarity
        self.cosine_sim = cosine_similarity(self.tfidf_matrix, self.tfidf_matrix)
        
        print(f"✅ Cosine similarity matrix calculated: {self.cosine_sim.shape}")
        return self.cosine_sim
        
    def get_recommendations(self, movie_title: str, num_recommendations: int = 10) -> List[Dict[str, Any]]:
        """
        Get movie recommendations based on content similarity
        
        Args:
            movie_title (str): Title of the reference movie
            num_recommendations (int): Number of recommendations to return
            
        Returns:
            List[Dict[str, Any]]: List of recommended movies with details
        """
        if self.cosine_sim is None:
            self.calculate_cosine_similarity()
            
        # Find the movie index
        movie_title_clean = movie_title.replace(r'\(\d{4}\)', '').strip()
        
        if movie_title_clean not in self.movie_indices:
            # Try to find similar titles
            similar_titles = self._find_similar_titles(movie_title_clean)
            if similar_titles:
                print(f"Movie '{movie_title}' not found. Did you mean: {similar_titles[0]}?")
                movie_title_clean = similar_titles[0]
            else:
                raise ValueError(f"Movie '{movie_title}' not found in dataset")
                
        movie_idx = self.movie_indices[movie_title_clean]
        
        # Get similarity scores
        sim_scores = list(enumerate(self.cosine_sim[movie_idx]))
        sim_scores = sorted(sim_scores, key=lambda x: x[1], reverse=True)
        
        # Get top similar movies (excluding the movie itself)
        sim_scores = sim_scores[1:num_recommendations+1]
        
        # Get movie indices and scores
        movie_indices = [i[0] for i in sim_scores]
        similarity_scores = [i[1] for i in sim_scores]
        
        # Create recommendations list
        recommendations = []
        for idx, score in zip(movie_indices, similarity_scores):
            movie_data = self.movies_df.iloc[idx]
            recommendations.append({
                'movieId': movie_data['movieId'],
                'title': movie_data['title'],
                'genres': movie_data['genres'],
                'similarity_score': round(score, 4),
                'confidence': self._get_confidence_level(score)
            })
            
        return recommendations
        
    def _find_similar_titles(self, title: str, max_results: int = 5) -> List[str]:
        """
        Find similar movie titles using string matching
        
        Args:
            title (str): Title to search for
            max_results (int): Maximum number of similar titles
            
        Returns:
            List[str]: List of similar titles
        """
        title_lower = title.lower()
        similar_titles = []
        
        for movie_title in self.movie_indices.keys():
            if title_lower in movie_title.lower() or movie_title.lower() in title_lower:
                similar_titles.append(movie_title)
                
        return similar_titles[:max_results]
        
    def _get_confidence_level(self, similarity_score: float) -> str:
        """
        Get confidence level based on similarity score
        
        Args:
            similarity_score (float): Similarity score
            
        Returns:
            str: Confidence level
        """
        if similarity_score >= 0.8:
            return "Very High"
        elif similarity_score >= 0.6:
            return "High"
        elif similarity_score >= 0.4:
            return "Medium"
        elif similarity_score >= 0.2:
            return "Low"
        else:
            return "Very Low"
            
    def get_movie_similarity(self, movie1: str, movie2: str) -> float:
        """
        Get similarity score between two movies
        
        Args:
            movie1 (str): First movie title
            movie2 (str): Second movie title
            
        Returns:
            float: Similarity score
        """
        if self.cosine_sim is None:
            self.calculate_cosine_similarity()
            
        # Clean titles
        movie1_clean = movie1.replace(r'\(\d{4}\)', '').strip()
        movie2_clean = movie2.replace(r'\(\d{4}\)', '').strip()
        
        if movie1_clean not in self.movie_indices or movie2_clean not in self.movie_indices:
            return 0.0
            
        idx1 = self.movie_indices[movie1_clean]
        idx2 = self.movie_indices[movie2_clean]
        
        return self.cosine_sim[idx1][idx2]
        
    def get_genre_recommendations(self, genre: str, num_recommendations: int = 10) -> List[Dict[str, Any]]:
        """
        Get recommendations based on genre preference
        
        Args:
            genre (str): Genre to filter by
            num_recommendations (int): Number of recommendations
            
        Returns:
            List[Dict[str, Any]]: List of genre-based recommendations
        """
        if self.movies_df is None:
            self.load_data()
            
        # Filter movies by genre
        genre_movies = self.movies_df[self.movies_df['genres'].str.contains(genre, case=False, na=False)]
        
        if len(genre_movies) == 0:
            return []
            
        # Get popular movies in this genre (by rating count if available)
        # For now, return random sample from genre
        recommendations = []
        for _, movie in genre_movies.head(num_recommendations).iterrows():
            recommendations.append({
                'movieId': movie['movieId'],
                'title': movie['title'],
                'genres': movie['genres'],
                'similarity_score': 1.0,  # Perfect match for genre
                'confidence': "High"
            })
            
        return recommendations
        
    def update_feature_weights(self, weights: Dict[str, float]) -> None:
        """
        Update feature weights for similarity calculation
        
        Args:
            weights (Dict[str, float]): New feature weights
        """
        total_weight = sum(weights.values())
        if total_weight != 1.0:
            # Normalize weights
            weights = {k: v/total_weight for k, v in weights.items()}
            
        self.feature_weights = weights
        print(f"✅ Feature weights updated: {weights}")
        
        # Recalculate features and similarity
        self.preprocess_text_features()
        self.create_tfidf_matrix()
        self.calculate_cosine_similarity()
        
    def save_model(self, model_path: str = "../models/content_based_model.pkl") -> None:
        """
        Save the trained model
        
        Args:
            model_path (str): Path to save the model
        """
        model_data = {
            'cosine_sim': self.cosine_sim,
            'tfidf_vectorizer': self.tfidf_vectorizer,
            'movie_indices': self.movie_indices,
            'movies_df': self.movies_df,
            'feature_weights': self.feature_weights
        }
        
        os.makedirs(os.path.dirname(model_path), exist_ok=True)
        
        with open(model_path, 'wb') as f:
            pickle.dump(model_data, f)
            
        print(f"✅ Model saved to {model_path}")
        
    def load_model(self, model_path: str = "../models/content_based_model.pkl") -> None:
        """
        Load a pre-trained model
        
        Args:
            model_path (str): Path to the saved model
        """
        try:
            with open(model_path, 'rb') as f:
                model_data = pickle.load(f)
                
            self.cosine_sim = model_data['cosine_sim']
            self.tfidf_vectorizer = model_data['tfidf_vectorizer']
            self.movie_indices = model_data['movie_indices']
            self.movies_df = model_data['movies_df']
            self.feature_weights = model_data['feature_weights']
            
            print(f"✅ Model loaded from {model_path}")
            
        except FileNotFoundError:
            print(f"❌ Model file not found at {model_path}")
            raise
            
    def get_model_info(self) -> Dict[str, Any]:
        """
        Get information about the current model
        
        Returns:
            Dict[str, Any]: Model information
        """
        info = {
            'total_movies': len(self.movies_df) if self.movies_df is not None else 0,
            'feature_matrix_shape': self.tfidf_matrix.shape if self.tfidf_matrix is not None else None,
            'similarity_matrix_shape': self.cosine_sim.shape if self.cosine_sim is not None else None,
            'feature_weights': self.feature_weights,
            'tfidf_features': len(self.tfidf_vectorizer.get_feature_names_out()) if self.tfidf_vectorizer is not None else 0
        }
        
        return info


def main():
    """
    Main function to test the Content-Based Recommender
    """
    # Initialize recommender
    recommender = ContentBasedRecommender()
    
    # Load and preprocess data
    recommender.load_data()
    recommender.preprocess_text_features()
    
    # Create similarity matrix
    recommender.calculate_cosine_similarity()
    
    # Test recommendations
    print("\n🧪 Testing Content-Based Recommender...")
    
    try:
        # Get recommendations for a sample movie
        recommendations = recommender.get_recommendations("Toy Story (1995)", 5)
        print(f"\n🎬 Recommendations for 'Toy Story (1995)':")
        for i, rec in enumerate(recommendations, 1):
            print(f"{i}. {rec['title']} (Score: {rec['similarity_score']}, Confidence: {rec['confidence']})")
            
        # Test genre recommendations
        genre_recs = recommender.get_genre_recommendations("Comedy", 3)
        print(f"\n🎭 Genre recommendations for 'Comedy':")
        for i, rec in enumerate(genre_recs, 1):
            print(f"{i}. {rec['title']}")
            
        # Save model
        recommender.save_model()
        
        print("\n✅ All tests completed successfully!")
        
    except Exception as e:
        print(f"❌ Error during testing: {e}")


if __name__ == "__main__":
    main()
