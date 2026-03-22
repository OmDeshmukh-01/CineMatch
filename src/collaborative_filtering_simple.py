"""
Simple Collaborative Filtering Implementation
Implements basic collaborative filtering without Surprise dependency
"""

import pandas as pd
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.decomposition import TruncatedSVD
import pickle
import os
from typing import List, Tuple, Dict, Any, Optional
import warnings
warnings.filterwarnings('ignore')


class CollaborativeFilteringRecommender:
    """
    A class to implement collaborative filtering recommendations
    """
    
    def __init__(self, data_path: str = "../dataset"):
        """
        Initialize the Collaborative Filtering Recommender
        
        Args:
            data_path (str): Path to the dataset directory
        """
        self.data_path = data_path
        self.ratings_df = None
        self.movies_df = None
        self.merged_df = None
        
        # Models
        self.user_similarity_matrix = None
        self.item_similarity_matrix = None
        self.svd_model = None
        self.user_item_matrix = None
        
        # Model performance metrics
        self.model_metrics = {}
        
        # User and item mappings
        self.user_mapping = {}
        self.item_mapping = {}
        self.reverse_user_mapping = {}
        self.reverse_item_mapping = {}
        
    def load_data(self) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """
        Load ratings and movies data
        
        Returns:
            Tuple[pd.DataFrame, pd.DataFrame]: Ratings and Movies DataFrames
        """
        try:
            # Load ratings
            ratings_path = os.path.join(self.data_path, "ratings.csv")
            self.ratings_df = pd.read_csv(ratings_path)
            
            # Load movies
            movies_path = os.path.join(self.data_path, "movies.csv")
            self.movies_df = pd.read_csv(movies_path)
            
            # Merge datasets
            self.merged_df = pd.merge(self.ratings_df, self.movies_df, on='movieId')
            
            print(f"✅ Loaded {len(self.ratings_df)} ratings and {len(self.movies_df)} movies")
            return self.ratings_df, self.movies_df
            
        except FileNotFoundError as e:
            print(f"❌ Error loading data: {e}")
            raise
            
    def create_user_item_matrix(self) -> pd.DataFrame:
        """
        Create user-item matrix for collaborative filtering
        
        Returns:
            pd.DataFrame: User-item matrix
        """
        if self.ratings_df is None:
            self.load_data()
            
        # Create user-item matrix
        self.user_item_matrix = self.ratings_df.pivot(
            index='userId', 
            columns='movieId', 
            values='rating'
        ).fillna(0)
        
        # Create mappings
        self.user_mapping = {user: idx for idx, user in enumerate(self.user_item_matrix.index)}
        self.reverse_user_mapping = {idx: user for idx, user in enumerate(self.user_item_matrix.index)}
        
        self.item_mapping = {item: idx for idx, item in enumerate(self.user_item_matrix.columns)}
        self.reverse_item_mapping = {idx: item for idx, item in enumerate(self.user_item_matrix.columns)}
        
        print(f"✅ Created user-item matrix: {self.user_item_matrix.shape}")
        return self.user_item_matrix
        
    def train_svd_model(self, n_components: int = 50) -> None:
        """
        Train SVD model for matrix factorization
        
        Args:
            n_components (int): Number of components for SVD
        """
        if self.user_item_matrix is None:
            self.create_user_item_matrix()
            
        # Train SVD model
        self.svd_model = TruncatedSVD(n_components=n_components, random_state=42)
        self.svd_model.fit(self.user_item_matrix)
        
        print(f"✅ SVD model trained with {n_components} components")
        
    def calculate_user_similarity(self) -> np.ndarray:
        """
        Calculate user-user similarity matrix
        
        Returns:
            np.ndarray: User similarity matrix
        """
        if self.user_item_matrix is None:
            self.create_user_item_matrix()
            
        # Calculate cosine similarity between users
        self.user_similarity_matrix = cosine_similarity(self.user_item_matrix)
        
        print(f"✅ User similarity matrix calculated: {self.user_similarity_matrix.shape}")
        return self.user_similarity_matrix
        
    def calculate_item_similarity(self) -> np.ndarray:
        """
        Calculate item-item similarity matrix
        
        Returns:
            np.ndarray: Item similarity matrix
        """
        if self.user_item_matrix is None:
            self.create_user_item_matrix()
            
        # Calculate cosine similarity between items (transpose the matrix)
        self.item_similarity_matrix = cosine_similarity(self.user_item_matrix.T)
        
        print(f"✅ Item similarity matrix calculated: {self.item_similarity_matrix.shape}")
        return self.item_similarity_matrix
        
    def predict_rating(self, user_id: int, movie_id: int, method: str = 'svd') -> float:
        """
        Predict rating for a user-movie pair
        
        Args:
            user_id (int): User ID
            movie_id (int): Movie ID
            method (str): Prediction method ('svd', 'user_based', 'item_based')
            
        Returns:
            float: Predicted rating
        """
        if self.user_item_matrix is None:
            self.create_user_item_matrix()
            
        # Check if user and movie exist
        if user_id not in self.user_mapping or movie_id not in self.item_mapping:
            return self.ratings_df['rating'].mean()  # Return global average
            
        user_idx = self.user_mapping[user_id]
        item_idx = self.item_mapping[movie_id]
        
        if method == 'svd':
            if self.svd_model is None:
                self.train_svd_model()
            
            # Reconstruct rating using SVD
            user_vec = self.svd_model.transform(self.user_item_matrix.iloc[[user_idx]])
            item_vec = self.svd_model.components_[:, item_idx].reshape(1, -1)
            prediction = np.dot(user_vec, item_vec)[0, 0]
            
            # Clip to valid rating range
            prediction = np.clip(prediction, 0.5, 5.0)
            return prediction
            
        elif method == 'user_based':
            if self.user_similarity_matrix is None:
                self.calculate_user_similarity()
            
            # Find similar users
            user_similarities = self.user_similarity_matrix[user_idx]
            
            # Get ratings for the target movie
            movie_ratings = self.user_item_matrix.iloc[:, item_idx]
            
            # Find users who rated this movie
            rated_users = movie_ratings > 0
            
            if not rated_users.any():
                return self.ratings_df['rating'].mean()
            
            # Calculate weighted average
            sim_weights = user_similarities[rated_users]
            ratings = movie_ratings[rated_users]
            
            if sim_weights.sum() > 0:
                prediction = np.dot(sim_weights, ratings) / sim_weights.sum()
                return np.clip(prediction, 0.5, 5.0)
            else:
                return self.ratings_df['rating'].mean()
                
        elif method == 'item_based':
            if self.item_similarity_matrix is None:
                self.calculate_item_similarity()
            
            # Find similar items
            item_similarities = self.item_similarity_matrix[item_idx]
            
            # Get user's ratings
            user_ratings = self.user_item_matrix.iloc[user_idx]
            
            # Find movies rated by the user
            rated_movies = user_ratings > 0
            
            if not rated_movies.any():
                return self.ratings_df['rating'].mean()
            
            # Calculate weighted average
            sim_weights = item_similarities[rated_movies]
            ratings = user_ratings[rated_movies]
            
            if sim_weights.sum() > 0:
                prediction = np.dot(sim_weights, ratings) / sim_weights.sum()
                return np.clip(prediction, 0.5, 5.0)
            else:
                return self.ratings_df['rating'].mean()
        
        return self.ratings_df['rating'].mean()
        
    def get_user_recommendations(self, user_id: int, num_recommendations: int = 10, 
                               method: str = 'svd') -> List[Dict[str, Any]]:
        """
        Get recommendations for a user
        
        Args:
            user_id (int): User ID
            num_recommendations (int): Number of recommendations
            method (str): Recommendation method
            
        Returns:
            List[Dict[str, Any]]: List of recommendations
        """
        if self.ratings_df is None:
            self.load_data()
            
        # Get movies the user hasn't rated
        user_rated_movies = set(self.ratings_df[self.ratings_df['userId'] == user_id]['movieId'])
        all_movies = set(self.ratings_df['movieId'])
        unrated_movies = all_movies - user_rated_movies
        
        # Predict ratings for unrated movies
        predictions = []
        for movie_id in unrated_movies:
            predicted_rating = self.predict_rating(user_id, movie_id, method)
            predictions.append((movie_id, predicted_rating))
        
        # Sort by predicted rating
        predictions.sort(key=lambda x: x[1], reverse=True)
        
        # Create recommendations list
        recommendations = []
        for movie_id, predicted_rating in predictions[:num_recommendations]:
            movie_info = self.movies_df[self.movies_df['movieId'] == movie_id].iloc[0]
            recommendations.append({
                'movieId': movie_id,
                'title': movie_info['title'],
                'genres': movie_info['genres'],
                'predicted_rating': round(predicted_rating, 2),
                'method': method
            })
            
        return recommendations
        
    def evaluate_models(self) -> Dict[str, Dict[str, float]]:
        """
        Evaluate different collaborative filtering methods
        
        Returns:
            Dict[str, Dict[str, float]]: Evaluation metrics
        """
        if self.ratings_df is None:
            self.load_data()
            
        # Simple train-test split
        from sklearn.model_selection import train_test_split
        train_df, test_df = train_test_split(self.ratings_df, test_size=0.2, random_state=42)
        
        methods = ['svd', 'user_based', 'item_based']
        results = {}
        
        for method in methods:
            # Train on training data
            temp_ratings = self.ratings_df
            self.ratings_df = train_df
            self.user_item_matrix = None  # Reset to recalculate
            
            # Make predictions on test set
            predictions = []
            actuals = []
            
            for _, row in test_df.iterrows():
                try:
                    pred = self.predict_rating(row['userId'], row['movieId'], method)
                    predictions.append(pred)
                    actuals.append(row['rating'])
                except:
                    continue
            
            # Calculate metrics
            if predictions:
                predictions = np.array(predictions)
                actuals = np.array(actuals)
                
                rmse = np.sqrt(np.mean((predictions - actuals) ** 2))
                mae = np.mean(np.abs(predictions - actuals))
                
                results[method] = {
                    'RMSE': rmse,
                    'MAE': mae,
                    'RMSE_mean': rmse,
                    'MAE_mean': mae
                }
            
            # Restore original data
            self.ratings_df = temp_ratings
            self.user_item_matrix = None
        
        self.model_metrics = results
        print(f"✅ Model evaluation completed")
        return results
        
    def save_model(self, model_path: str = "../models/collaborative_filtering_model.pkl") -> None:
        """
        Save the trained model
        
        Args:
            model_path (str): Path to save the model
        """
        model_data = {
            'user_similarity_matrix': self.user_similarity_matrix,
            'item_similarity_matrix': self.item_similarity_matrix,
            'svvd_model': self.svd_model,
            'user_item_matrix': self.user_item_matrix,
            'user_mapping': self.user_mapping,
            'item_mapping': self.item_mapping,
            'reverse_user_mapping': self.reverse_user_mapping,
            'reverse_item_mapping': self.reverse_item_mapping,
            'model_metrics': self.model_metrics,
            'movies_df': self.movies_df,
            'ratings_df': self.ratings_df
        }
        
        os.makedirs(os.path.dirname(model_path), exist_ok=True)
        
        with open(model_path, 'wb') as f:
            pickle.dump(model_data, f)
            
        print(f"✅ Model saved to {model_path}")
        
    def load_model(self, model_path: str = "../models/collaborative_filtering_model.pkl") -> None:
        """
        Load a pre-trained model
        
        Args:
            model_path (str): Path to the saved model
        """
        try:
            with open(model_path, 'rb') as f:
                model_data = pickle.load(f)
                
            self.user_similarity_matrix = model_data['user_similarity_matrix']
            self.item_similarity_matrix = model_data['item_similarity_matrix']
            self.svd_model = model_data['svvd_model'] if 'svvd_model' in model_data else model_data.get('svd_model')
            self.user_item_matrix = model_data['user_item_matrix']
            self.user_mapping = model_data['user_mapping']
            self.item_mapping = model_data['item_mapping']
            self.reverse_user_mapping = model_data['reverse_user_mapping']
            self.reverse_item_mapping = model_data['reverse_item_mapping']
            self.model_metrics = model_data['model_metrics']
            self.movies_df = model_data['movies_df']
            self.ratings_df = model_data['ratings_df']
            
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
            'total_users': len(self.user_mapping) if self.user_mapping else 0,
            'total_items': len(self.item_mapping) if self.item_mapping else 0,
            'user_item_matrix_shape': self.user_item_matrix.shape if self.user_item_matrix is not None else None,
            'user_similarity_shape': self.user_similarity_matrix.shape if self.user_similarity_matrix is not None else None,
            'item_similarity_shape': self.item_similarity_matrix.shape if self.item_similarity_matrix is not None else None,
            'svd_components': self.svd_model.n_components if self.svd_model is not None else None,
            'model_metrics': self.model_metrics
        }
        
        return info


def main():
    """
    Main function to test the Collaborative Filtering Recommender
    """
    # Initialize recommender
    recommender = CollaborativeFilteringRecommender()
    
    print("🧪 Testing Collaborative Filtering Recommender...")
    
    try:
        # Load data
        recommender.load_data()
        
        # Create user-item matrix
        recommender.create_user_item_matrix()
        
        # Train models
        recommender.train_svd_model()
        recommender.calculate_user_similarity()
        recommender.calculate_item_similarity()
        
        # Test recommendations
        recommendations = recommender.get_user_recommendations(1, 5, 'svd')
        print(f"\n👥 Recommendations for User 1:")
        for i, rec in enumerate(recommendations, 1):
            print(f"{i}. {rec['title']} (Predicted: {rec['predicted_rating']})")
        
        # Test prediction
        prediction = recommender.predict_rating(1, 1, 'svd')
        print(f"\n🎯 Predicted rating for User 1, Movie 1: {prediction:.2f}")
        
        # Save model
        recommender.save_model()
        
        print("\n✅ All tests completed successfully!")
        
    except Exception as e:
        print(f"❌ Error during testing: {e}")


if __name__ == "__main__":
    main()
