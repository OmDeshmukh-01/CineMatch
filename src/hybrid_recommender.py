"""
Hybrid Movie Recommendation System
Combines content-based and collaborative filtering approaches
"""

import pandas as pd
import numpy as np
from typing import List, Dict, Any, Tuple, Optional
import pickle
import os
from collections import defaultdict
import warnings
warnings.filterwarnings('ignore')

from content_based import ContentBasedRecommender
from collaborative_filtering_simple import CollaborativeFilteringRecommender


class HybridRecommender:
    """
    A class to implement hybrid movie recommendations
    combining content-based and collaborative filtering
    """
    
    def __init__(self, data_path: str = "../dataset"):
        """
        Initialize the Hybrid Recommender
        
        Args:
            data_path (str): Path to the dataset directory
        """
        self.data_path = data_path
        
        # Initialize component recommenders
        self.content_recommender = ContentBasedRecommender(data_path)
        self.collaborative_recommender = CollaborativeFilteringRecommender(data_path)
        
        # Hybrid weights (can be adjusted)
        self.hybrid_weights = {
            'content_based': 0.4,
            'collaborative': 0.6
        }
        
        # Data
        self.movies_df = None
        self.ratings_df = None
        
        # User profiles for personalization
        self.user_profiles = {}
        
    def load_all_models(self) -> None:
        """
        Load all component models
        """
        try:
            # Load content-based model
            self.content_recommender.load_model()
            
            # Load collaborative filtering models
            self.collaborative_recommender.load_model()
            
            # Load data
            self.movies_df = self.content_recommender.movies_df
            self.ratings_df = self.collaborative_recommender.ratings_df
            
            print("✅ All models loaded successfully")
            
        except FileNotFoundError as e:
            print(f"❌ Error loading models: {e}")
            print("Training models from scratch...")
            self.train_models()
            
    def train_models(self) -> None:
        """
        Train all component models
        """
        print("🔄 Training content-based model...")
        self.content_recommender.load_data()
        self.content_recommender.preprocess_text_features()
        self.content_recommender.calculate_cosine_similarity()
        
        print("🔄 Training collaborative filtering models...")
        self.collaborative_recommender.load_data()
        self.collaborative_recommender.create_user_item_matrix()
        n_components = min(50, len(self.collaborative_recommender.user_item_matrix.columns) - 1)
        self.collaborative_recommender.train_svd_model(n_components=n_components)
        self.collaborative_recommender.calculate_user_similarity()
        self.collaborative_recommender.calculate_item_similarity()
        
        # Set data references
        self.movies_df = self.content_recommender.movies_df
        self.ratings_df = self.collaborative_recommender.ratings_df
        
        print("✅ All models trained successfully")
        
    def build_user_profiles(self) -> None:
        """
        Build user profiles based on their rating history
        """
        if self.ratings_df is None or self.movies_df is None:
            self.load_all_models()
            
        for user_id in self.ratings_df['userId'].unique():
            user_ratings = self.ratings_df[self.ratings_df['userId'] == user_id]
            
            # Get user's preferred genres
            genre_ratings = defaultdict(list)
            for _, rating in user_ratings.iterrows():
                movie_id = rating['movieId']
                user_rating = rating['rating']
                
                # Get movie genres
                movie_info = self.movies_df[self.movies_df['movieId'] == movie_id]
                if not movie_info.empty:
                    genres = movie_info.iloc[0]['genres'].split('|')
                    for genre in genres:
                        genre_ratings[genre].append(user_rating)
            
            # Calculate average rating per genre
            genre_preferences = {}
            for genre, ratings in genre_ratings.items():
                genre_preferences[genre] = np.mean(ratings)
            
            # Store user profile
            self.user_profiles[user_id] = {
                'avg_rating': user_ratings['rating'].mean(),
                'rating_count': len(user_ratings),
                'genre_preferences': genre_preferences,
                'favorite_genres': sorted(genre_preferences.items(), 
                                        key=lambda x: x[1], reverse=True)[:5]
            }
            
        print(f"✅ Built profiles for {len(self.user_profiles)} users")
        
    def get_hybrid_recommendations(self, user_id: int, movie_title: str = None, 
                                 num_recommendations: int = 10) -> List[Dict[str, Any]]:
        """
        Get hybrid recommendations combining both approaches
        
        Args:
            user_id (int): User ID for personalization
            movie_title (str): Optional reference movie for content similarity
            num_recommendations (int): Number of recommendations
            
        Returns:
            List[Dict[str, Any]]: List of hybrid recommendations
        """
        if self.movies_df is None:
            self.load_all_models()
            
        if user_id not in self.user_profiles:
            self.build_user_profiles()
            
        recommendations = []
        
        # Get collaborative filtering recommendations
        try:
            cf_recs = self.collaborative_recommender.get_user_recommendations(
                user_id, num_recommendations * 2, 'SVD'
            )
        except:
            cf_recs = []
            
        # Get content-based recommendations (if movie title provided)
        cb_recs = []
        if movie_title:
            try:
                cb_recs = self.content_recommender.get_recommendations(
                    movie_title, num_recommendations * 2
                )
            except:
                pass
        
        # Combine recommendations
        movie_scores = defaultdict(lambda: {'cf_score': 0, 'cb_score': 0, 'cf_rank': 0, 'cb_rank': 0})
        
        # Process collaborative filtering recommendations
        for i, rec in enumerate(cf_recs):
            movie_id = rec['movieId']
            movie_scores[movie_id]['cf_score'] = rec['predicted_rating'] / 5.0  # Normalize to 0-1
            movie_scores[movie_id]['cf_rank'] = i + 1
            
        # Process content-based recommendations
        for i, rec in enumerate(cb_recs):
            movie_id = rec['movieId']
            movie_scores[movie_id]['cb_score'] = rec['similarity_score']
            movie_scores[movie_id]['cb_rank'] = i + 1
        
        # Calculate hybrid scores
        hybrid_scores = []
        for movie_id, scores in movie_scores.items():
            # Weighted combination
            if scores['cf_score'] > 0 and scores['cb_score'] > 0:
                # Both approaches have scores
                hybrid_score = (
                    self.hybrid_weights['collaborative'] * scores['cf_score'] +
                    self.hybrid_weights['content_based'] * scores['cb_score']
                )
            elif scores['cf_score'] > 0:
                # Only collaborative filtering
                hybrid_score = scores['cf_score']
            else:
                # Only content-based
                hybrid_score = scores['cb_score']
                
            # Apply user profile boost
            user_profile = self.user_profiles.get(user_id, {})
            hybrid_score = self._apply_user_profile_boost(
                movie_id, hybrid_score, user_profile
            )
            
            hybrid_scores.append((movie_id, hybrid_score, scores))
        
        # Sort by hybrid score
        hybrid_scores.sort(key=lambda x: x[1], reverse=True)
        
        # Create final recommendations
        for movie_id, hybrid_score, scores in hybrid_scores[:num_recommendations]:
            movie_info = self.movies_df[self.movies_df['movieId'] == movie_id].iloc[0]
            
            recommendations.append({
                'movieId': movie_id,
                'title': movie_info['title'],
                'genres': movie_info['genres'],
                'hybrid_score': round(hybrid_score, 4),
                'cf_score': round(scores['cf_score'], 4),
                'cb_score': round(scores['cb_score'], 4),
                'recommendation_type': self._get_recommendation_type(scores),
                'confidence': self._get_confidence_level(hybrid_score)
            })
            
        return recommendations
        
    def _apply_user_profile_boost(self, movie_id: int, base_score: float, 
                                user_profile: Dict[str, Any]) -> float:
        """
        Apply user profile-based boost to recommendation score
        
        Args:
            movie_id (int): Movie ID
            base_score (float): Base recommendation score
            user_profile (Dict[str, Any]): User profile information
            
        Returns:
            float: Boosted score
        """
        if not user_profile:
            return base_score
            
        # Get movie genres
        movie_info = self.movies_df[self.movies_df['movieId'] == movie_id]
        if movie_info.empty:
            return base_score
            
        movie_genres = movie_info.iloc[0]['genres'].split('|')
        genre_preferences = user_profile.get('genre_preferences', {})
        
        # Calculate genre boost
        genre_boost = 0
        genre_count = 0
        for genre in movie_genres:
            if genre in genre_preferences:
                genre_boost += genre_preferences[genre] / 5.0  # Normalize to 0-1
                genre_count += 1
                
        if genre_count > 0:
            avg_genre_boost = genre_boost / genre_count
            # Apply weighted boost (20% of final score)
            boosted_score = base_score * 0.8 + avg_genre_boost * 0.2
            return min(boosted_score, 1.0)  # Cap at 1.0
            
        return base_score
        
    def _get_recommendation_type(self, scores: Dict[str, float]) -> str:
        """
        Determine the type of recommendation based on scores
        
        Args:
            scores (Dict[str, float]): Individual approach scores
            
        Returns:
            str: Recommendation type
        """
        if scores['cf_score'] > 0 and scores['cb_score'] > 0:
            return "Hybrid"
        elif scores['cf_score'] > 0:
            return "Collaborative"
        else:
            return "Content-Based"
            
    def _get_confidence_level(self, score: float) -> str:
        """
        Get confidence level based on hybrid score
        
        Args:
            score (float): Hybrid score
            
        Returns:
            str: Confidence level
        """
        if score >= 0.8:
            return "Very High"
        elif score >= 0.6:
            return "High"
        elif score >= 0.4:
            return "Medium"
        elif score >= 0.2:
            return "Low"
        else:
            return "Very Low"
            
    def get_cold_start_recommendations(self, num_recommendations: int = 10) -> List[Dict[str, Any]]:
        """
        Get recommendations for new users (cold start problem)
        
        Args:
            num_recommendations (int): Number of recommendations
            
        Returns:
            List[Dict[str, Any]]: List of recommendations
        """
        if self.movies_df is None:
            self.load_all_models()
            
        # Use popularity-based approach for cold start
        popular_movies = self.collaborative_recommender.ratings_df.groupby('movieId').agg({
            'rating': ['count', 'mean']
        }).round(2)
        
        popular_movies.columns = ['rating_count', 'avg_rating']
        popular_movies = popular_movies[popular_movies['rating_count'] >= 50]
        popular_movies = popular_movies.sort_values(['avg_rating', 'rating_count'], 
                                                  ascending=[False, False])
        
        recommendations = []
        for movie_id in popular_movies.head(num_recommendations).index:
            movie_info = self.movies_df[self.movies_df['movieId'] == movie_id].iloc[0]
            movie_stats = popular_movies.loc[movie_id]
            
            recommendations.append({
                'movieId': movie_id,
                'title': movie_info['title'],
                'genres': movie_info['genres'],
                'hybrid_score': movie_stats['avg_rating'] / 5.0,
                'cf_score': movie_stats['avg_rating'] / 5.0,
                'cb_score': 0.0,
                'recommendation_type': "Popular",
                'confidence': "High",
                'rating_count': movie_stats['rating_count'],
                'avg_rating': movie_stats['avg_rating']
            })
            
        return recommendations
        
    def get_diversified_recommendations(self, user_id: int, num_recommendations: int = 10) -> List[Dict[str, Any]]:
        """
        Get diversified recommendations to avoid filter bubble
        
        Args:
            user_id (int): User ID
            num_recommendations (int): Number of recommendations
            
        Returns:
            List[Dict[str, Any]]: Diversified recommendations
        """
        # Get initial recommendations
        initial_recs = self.get_hybrid_recommendations(user_id, num_recommendations * 3)
        
        # Diversify by genre
        diversified = []
        genre_count = defaultdict(int)
        max_per_genre = max(2, num_recommendations // 3)  # Max 2-3 movies per genre
        
        for rec in initial_recs:
            movie_genres = rec['genres'].split('|')
            
            # Check if any genre is underrepresented
            can_add = False
            for genre in movie_genres:
                if genre_count[genre] < max_per_genre:
                    can_add = True
                    genre_count[genre] += 1
                    break
                    
            if can_add or len(diversified) < num_recommendations // 2:
                diversified.append(rec)
                
            if len(diversified) >= num_recommendations:
                break
                
        return diversified[:num_recommendations]
        
    def update_hybrid_weights(self, content_weight: float, collaborative_weight: float) -> None:
        """
        Update hybrid recommendation weights
        
        Args:
            content_weight (float): Weight for content-based approach
            collaborative_weight (float): Weight for collaborative approach
        """
        total = content_weight + collaborative_weight
        if total > 0:
            self.hybrid_weights['content_based'] = content_weight / total
            self.hybrid_weights['collaborative'] = collaborative_weight / total
            
        print(f"✅ Hybrid weights updated: {self.hybrid_weights}")
        
    def explain_recommendation(self, user_id: int, movie_id: int) -> Dict[str, Any]:
        """
        Provide explanation for a specific recommendation
        
        Args:
            user_id (int): User ID
            movie_id (int): Movie ID
            
        Returns:
            Dict[str, Any]: Recommendation explanation
        """
        if user_id not in self.user_profiles:
            self.build_user_profiles()
            
        user_profile = self.user_profiles.get(user_id, {})
        movie_info = self.movies_df[self.movies_df['movieId'] == movie_id].iloc[0]
        
        # Get collaborative filtering prediction
        cf_prediction = self.collaborative_recommender.predict_rating(user_id, movie_id, 'SVD')
        
        # Get content-based similarity (if user has rated similar movies)
        user_movies = self.ratings_df[self.ratings_df['userId'] == user_id]['movieId'].values
        content_explanation = "Content similarity based on movie attributes"
        
        # Get genre-based explanation
        movie_genres = movie_info['genres'].split('|')
        genre_preferences = user_profile.get('genre_preferences', {})
        
        preferred_genres = []
        for genre in movie_genres:
            if genre in genre_preferences and genre_preferences[genre] >= 4.0:
                preferred_genres.append(genre)
                
        explanation = {
            'movie_title': movie_info['title'],
            'predicted_rating': cf_prediction,
            'collaborative_score': cf_prediction / 5.0,
            'content_explanation': content_explanation,
            'genre_match': preferred_genres,
            'user_avg_rating': user_profile.get('avg_rating', 0),
            'explanation_text': self._generate_explanation_text(
                movie_info, user_profile, cf_prediction, preferred_genres
            )
        }
        
        return explanation
        
    def _generate_explanation_text(self, movie_info: pd.Series, user_profile: Dict[str, Any],
                                 predicted_rating: float, preferred_genres: List[str]) -> str:
        """
        Generate human-readable explanation text
        
        Args:
            movie_info (pd.Series): Movie information
            user_profile (Dict[str, Any]): User profile
            predicted_rating (float): Predicted rating
            preferred_genres (List[str]): Preferred genres
            
        Returns:
            str: Explanation text
        """
        explanations = []
        
        # Rating prediction explanation
        if predicted_rating >= 4.0:
            explanations.append(f"We predict you'll rate this movie {predicted_rating:.1f}/5 stars")
        elif predicted_rating >= 3.0:
            explanations.append(f"We predict you'll rate this movie {predicted_rating:.1f}/5 stars")
        else:
            explanations.append(f"This might not be your best match (predicted {predicted_rating:.1f}/5)")
            
        # Genre explanation
        if preferred_genres:
            explanations.append(f"You seem to enjoy {', '.join(preferred_genres)} movies")
            
        # User history explanation
        rating_count = user_profile.get('rating_count', 0)
        if rating_count > 0:
            explanations.append(f"Based on your {rating_count} previous ratings")
            
        return ". ".join(explanations) + "."
        
    def save_model(self, model_path: str = "../models/hybrid_recommender.pkl") -> None:
        """
        Save the hybrid recommender model
        
        Args:
            model_path (str): Path to save the model
        """
        model_data = {
            'hybrid_weights': self.hybrid_weights,
            'user_profiles': self.user_profiles,
            'movies_df': self.movies_df,
            'ratings_df': self.ratings_df
        }
        
        os.makedirs(os.path.dirname(model_path), exist_ok=True)
        
        with open(model_path, 'wb') as f:
            pickle.dump(model_data, f)
            
        print(f"✅ Hybrid recommender saved to {model_path}")
        
    def load_model(self, model_path: str = "../models/hybrid_recommender.pkl") -> None:
        """
        Load the hybrid recommender model
        
        Args:
            model_path (str): Path to the saved model
        """
        try:
            with open(model_path, 'rb') as f:
                model_data = pickle.load(f)
                
            self.hybrid_weights = model_data['hybrid_weights']
            self.user_profiles = model_data['user_profiles']
            self.movies_df = model_data['movies_df']
            self.ratings_df = model_data['ratings_df']
            
            print(f"✅ Hybrid recommender loaded from {model_path}")
            
        except FileNotFoundError:
            print(f"❌ Hybrid model file not found at {model_path}")
            raise
            
    def get_model_info(self) -> Dict[str, Any]:
        """
        Get information about the hybrid recommender
        
        Returns:
            Dict[str, Any]: Model information
        """
        info = {
            'hybrid_weights': self.hybrid_weights,
            'total_users_with_profiles': len(self.user_profiles),
            'total_movies': len(self.movies_df) if self.movies_df is not None else 0,
            'total_ratings': len(self.ratings_df) if self.ratings_df is not None else 0,
            'content_model_loaded': self.content_recommender.cosine_sim is not None,
            'collaborative_models_loaded': self.collaborative_recommender.svd_model is not None
        }
        
        return info


def main():
    """
    Main function to test the Hybrid Recommender
    """
    # Initialize hybrid recommender
    hybrid = HybridRecommender()
    
    print("🧪 Testing Hybrid Recommender...")
    
    try:
        # Train models (will load if available)
        hybrid.train_models()
        
        # Build user profiles
        hybrid.build_user_profiles()
        
        # Test hybrid recommendations
        recommendations = hybrid.get_hybrid_recommendations(1, "Toy Story (1995)", 5)
        print(f"\n🎬 Hybrid Recommendations for User 1:")
        for i, rec in enumerate(recommendations, 1):
            print(f"{i}. {rec['title']} (Score: {rec['hybrid_score']}, Type: {rec['recommendation_type']})")
            
        # Test cold start recommendations
        cold_start = hybrid.get_cold_start_recommendations(3)
        print(f"\n❄️ Cold Start Recommendations:")
        for i, rec in enumerate(cold_start, 1):
            print(f"{i}. {rec['title']} (Score: {rec['hybrid_score']})")
            
        # Test recommendation explanation
        explanation = hybrid.explain_recommendation(1, 1)
        print(f"\n💡 Recommendation Explanation:")
        print(explanation['explanation_text'])
        
        # Save model
        hybrid.save_model()
        
        print("\n✅ All tests completed successfully!")
        
    except Exception as e:
        print(f"❌ Error during testing: {e}")


if __name__ == "__main__":
    main()
