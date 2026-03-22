"""
Collaborative Filtering Movie Recommendation System
Implements user-based and item-based collaborative filtering using Surprise library
"""

import pandas as pd
import numpy as np
from surprise import Dataset, Reader, SVD, KNNBasic, KNNWithMeans, NMF
from surprise.model_selection import train_test_split, cross_validate
from surprise.accuracy import rmse, mae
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
        self.surprise_dataset = None
        self.trainset = None
        self.testset = None
        
        # Models
        self.svd_model = None
        self.knn_user_model = None
        self.knn_item_model = None
        self.nmf_model = None
        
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
            
    def prepare_surprise_dataset(self) -> Dataset:
        """
        Prepare data for Surprise library
        
        Returns:
            Dataset: Surprise dataset object
        """
        if self.ratings_df is None:
            self.load_data()
            
        # Define the reader
        reader = Reader(rating_scale=(0.5, 5.0))
        
        # Load data from DataFrame
        self.surprise_dataset = Dataset.load_from_df(
            self.ratings_df[['userId', 'movieId', 'rating']], 
            reader
        )
        
        print("✅ Surprise dataset prepared")
        return self.surprise_dataset
        
    def create_mappings(self) -> None:
        """
        Create mappings between original IDs and Surprise IDs
        """
        if self.trainset is None:
            raise ValueError("Training set not created. Call train_models() first.")
            
        # Create user mappings
        self.user_mapping = {uid: i for i, uid in enumerate(self.trainset.all_users())}
        self.reverse_user_mapping = {i: uid for i, uid in enumerate(self.trainset.all_users())}
        
        # Create item mappings
        self.item_mapping = {iid: i for i, iid in enumerate(self.trainset.all_items())}
        self.reverse_item_mapping = {i: iid for i, iid in enumerate(self.trainset.all_items())}
        
        print("✅ User and item mappings created")
        
    def train_svd_model(self, n_factors: int = 100, n_epochs: int = 20, 
                       lr_all: float = 0.005, reg_all: float = 0.02) -> SVD:
        """
        Train SVD (Singular Value Decomposition) model
        
        Args:
            n_factors (int): Number of latent factors
            n_epochs (int): Number of training epochs
            lr_all (float): Learning rate
            reg_all (float): Regularization parameter
            
        Returns:
            SVD: Trained SVD model
        """
        if self.surprise_dataset is None:
            self.prepare_surprise_dataset()
            
        # Split data
        self.trainset, self.testset = train_test_split(
            self.surprise_dataset, test_size=0.2, random_state=42
        )
        
        # Initialize and train SVD model
        self.svd_model = SVD(
            n_factors=n_factors,
            n_epochs=n_epochs,
            lr_all=lr_all,
            reg_all=reg_all,
            random_state=42
        )
        
        self.svd_model.fit(self.trainset)
        
        # Evaluate model
        predictions = self.svd_model.test(self.testset)
        svd_rmse = rmse(predictions)
        svd_mae = mae(predictions)
        
        self.model_metrics['SVD'] = {
            'RMSE': svd_rmse,
            'MAE': svd_mae,
            'n_factors': n_factors,
            'n_epochs': n_epochs
        }
        
        print(f"✅ SVD model trained - RMSE: {svd_rmse:.4f}, MAE: {svd_mae:.4f}")
        return self.svd_model
        
    def train_knn_models(self, user_based: bool = True, sim_options: Dict = None) -> None:
        """
        Train KNN models for collaborative filtering
        
        Args:
            user_based (bool): Whether to use user-based or item-based filtering
            sim_options (Dict): Similarity options
        """
        if self.trainset is None:
            self.train_svd_model()  # This creates the trainset
            
        if sim_options is None:
            sim_options = {
                'name': 'cosine',
                'user_based': user_based,
                'min_support': 5
            }
            
        # User-based KNN
        user_sim_options = sim_options.copy()
        user_sim_options['user_based'] = True
        self.knn_user_model = KNNWithMeans(sim_options=user_sim_options)
        self.knn_user_model.fit(self.trainset)
        
        # Item-based KNN
        item_sim_options = sim_options.copy()
        item_sim_options['user_based'] = False
        self.knn_item_model = KNNWithMeans(sim_options=item_sim_options)
        self.knn_item_model.fit(self.trainset)
        
        # Evaluate models
        user_predictions = self.knn_user_model.test(self.testset)
        item_predictions = self.knn_item_model.test(self.testset)
        
        self.model_metrics['KNN_User'] = {
            'RMSE': rmse(user_predictions),
            'MAE': mae(user_predictions)
        }
        
        self.model_metrics['KNN_Item'] = {
            'RMSE': rmse(item_predictions),
            'MAE': mae(item_predictions)
        }
        
        print("✅ KNN models trained")
        
    def train_nmf_model(self, n_factors: int = 15, n_epochs: int = 50) -> NMF:
        """
        Train NMF (Non-negative Matrix Factorization) model
        
        Args:
            n_factors (int): Number of latent factors
            n_epochs (int): Number of training epochs
            
        Returns:
            NMF: Trained NMF model
        """
        if self.trainset is None:
            self.train_svd_model()  # This creates the trainset
            
        # Initialize and train NMF model
        self.nmf_model = NMF(n_factors=n_factors, n_epochs=n_epochs, random_state=42)
        self.nmf_model.fit(self.trainset)
        
        # Evaluate model
        predictions = self.nmf_model.test(self.testset)
        nmf_rmse = rmse(predictions)
        nmf_mae = mae(predictions)
        
        self.model_metrics['NMF'] = {
            'RMSE': nmf_rmse,
            'MAE': nmf_mae,
            'n_factors': n_factors,
            'n_epochs': n_epochs
        }
        
        print(f"✅ NMF model trained - RMSE: {nmf_rmse:.4f}, MAE: {nmf_mae:.4f}")
        return self.nmf_model
        
    def get_user_recommendations(self, user_id: int, n_recommendations: int = 10,
                               model_type: str = 'SVD') -> List[Dict[str, Any]]:
        """
        Get movie recommendations for a specific user
        
        Args:
            user_id (int): User ID
            n_recommendations (int): Number of recommendations
            model_type (str): Model type ('SVD', 'KNN_User', 'KNN_Item', 'NMF')
            
        Returns:
            List[Dict[str, Any]]: List of recommended movies
        """
        if self.movies_df is None:
            self.load_data()
            
        # Get the appropriate model
        model = self._get_model(model_type)
        if model is None:
            raise ValueError(f"Model {model_type} not trained. Call train_models() first.")
            
        # Get movies the user hasn't rated
        user_rated_movies = self.ratings_df[self.ratings_df['userId'] == user_id]['movieId'].unique()
        all_movies = self.movies_df['movieId'].unique()
        unrated_movies = np.setdiff1d(all_movies, user_rated_movies)
        
        # Predict ratings for unrated movies
        predictions = []
        for movie_id in unrated_movies:
            try:
                pred = model.predict(user_id, movie_id)
                predictions.append((movie_id, pred.est))
            except:
                continue
                
        # Sort by predicted rating
        predictions.sort(key=lambda x: x[1], reverse=True)
        
        # Get top recommendations
        top_predictions = predictions[:n_recommendations]
        
        # Create recommendations list
        recommendations = []
        for movie_id, predicted_rating in top_predictions:
            movie_info = self.movies_df[self.movies_df['movieId'] == movie_id].iloc[0]
            recommendations.append({
                'movieId': movie_id,
                'title': movie_info['title'],
                'genres': movie_info['genres'],
                'predicted_rating': round(predicted_rating, 2),
                'model_type': model_type
            })
            
        return recommendations
        
    def get_movie_recommendations(self, movie_id: int, n_recommendations: int = 10) -> List[Dict[str, Any]]:
        """
        Get movies similar to a given movie using item-based collaborative filtering
        
        Args:
            movie_id (int): Movie ID
            n_recommendations (int): Number of recommendations
            
        Returns:
            List[Dict[str, Any]]: List of similar movies
        """
        if self.knn_item_model is None:
            raise ValueError("KNN item-based model not trained. Call train_knn_models() first.")
            
        if self.movies_df is None:
            self.load_data()
            
        try:
            # Get inner ID for the movie
            movie_inner_id = self.trainset.to_inner_iid(movie_id)
            
            # Get nearest neighbors
            neighbors = self.knn_item_model.get_neighbors(movie_inner_id, k=n_recommendations)
            
            # Convert back to raw IDs
            recommendations = []
            for neighbor_inner_id in neighbors:
                neighbor_movie_id = self.trainset.to_raw_iid(neighbor_inner_id)
                movie_info = self.movies_df[self.movies_df['movieId'] == neighbor_movie_id].iloc[0]
                
                recommendations.append({
                    'movieId': neighbor_movie_id,
                    'title': movie_info['title'],
                    'genres': movie_info['genres'],
                    'similarity_rank': len(recommendations) + 1
                })
                
            return recommendations
            
        except ValueError:
            print(f"Movie ID {movie_id} not found in training set")
            return []
            
    def predict_rating(self, user_id: int, movie_id: int, model_type: str = 'SVD') -> float:
        """
        Predict rating for a specific user-movie pair
        
        Args:
            user_id (int): User ID
            movie_id (int): Movie ID
            model_type (str): Model type to use
            
        Returns:
            float: Predicted rating
        """
        model = self._get_model(model_type)
        if model is None:
            raise ValueError(f"Model {model_type} not trained")
            
        try:
            prediction = model.predict(user_id, movie_id)
            return round(prediction.est, 2)
        except:
            return 0.0
            
    def _get_model(self, model_type: str):
        """
        Get the specified model
        
        Args:
            model_type (str): Model type
            
        Returns:
            The requested model object
        """
        models = {
            'SVD': self.svd_model,
            'KNN_User': self.knn_user_model,
            'KNN_Item': self.knn_item_model,
            'NMF': self.nmf_model
        }
        return models.get(model_type)
        
    def get_similar_users(self, user_id: int, n_users: int = 10) -> List[Dict[str, Any]]:
        """
        Find similar users based on rating patterns
        
        Args:
            user_id (int): User ID
            n_users (int): Number of similar users to find
            
        Returns:
            List[Dict[str, Any]]: List of similar users
        """
        if self.knn_user_model is None:
            raise ValueError("KNN user-based model not trained")
            
        try:
            # Get inner ID for the user
            user_inner_id = self.trainset.to_inner_uid(user_id)
            
            # Get nearest neighbors
            neighbors = self.knn_user_model.get_neighbors(user_inner_id, k=n_users)
            
            # Convert back to raw IDs
            similar_users = []
            for neighbor_inner_id in neighbors:
                neighbor_user_id = self.trainset.to_raw_uid(neighbor_inner_id)
                
                # Get user statistics
                user_ratings = self.ratings_df[self.ratings_df['userId'] == neighbor_user_id]
                
                similar_users.append({
                    'userId': neighbor_user_id,
                    'rating_count': len(user_ratings),
                    'avg_rating': round(user_ratings['rating'].mean(), 2),
                    'similarity_rank': len(similar_users) + 1
                })
                
            return similar_users
            
        except ValueError:
            print(f"User ID {user_id} not found in training set")
            return []
            
    def evaluate_models(self) -> Dict[str, Dict[str, float]]:
        """
        Evaluate all trained models using cross-validation
        
        Returns:
            Dict[str, Dict[str, float]]: Evaluation metrics for all models
        """
        if self.surprise_dataset is None:
            self.prepare_surprise_dataset()
            
        models_to_evaluate = {
            'SVD': SVD(random_state=42),
            'KNN_User': KNNWithMeans(sim_options={'name': 'cosine', 'user_based': True}),
            'KNN_Item': KNNWithMeans(sim_options={'name': 'cosine', 'user_based': False}),
            'NMF': NMF(random_state=42)
        }
        
        evaluation_results = {}
        
        for name, model in models_to_evaluate.items():
            # Perform cross-validation
            cv_results = cross_validate(
                model, 
                self.surprise_dataset, 
                measures=['RMSE', 'MAE'], 
                cv=5, 
                verbose=False
            )
            
            evaluation_results[name] = {
                'RMSE_mean': cv_results['test_rmse'].mean(),
                'RMSE_std': cv_results['test_rmse'].std(),
                'MAE_mean': cv_results['test_mae'].mean(),
                'MAE_std': cv_results['test_mae'].std()
            }
            
        print("✅ Model evaluation completed")
        return evaluation_results
        
    def save_model(self, model_path: str = "../models/collaborative_filtering_model.pkl") -> None:
        """
        Save all trained models
        
        Args:
            model_path (str): Path to save the models
        """
        model_data = {
            'svd_model': self.svd_model,
            'knn_user_model': self.knn_user_model,
            'knn_item_model': self.knn_item_model,
            'nmf_model': self.nmf_model,
            'model_metrics': self.model_metrics,
            'trainset': self.trainset,
            'movies_df': self.movies_df,
            'ratings_df': self.ratings_df
        }
        
        os.makedirs(os.path.dirname(model_path), exist_ok=True)
        
        with open(model_path, 'wb') as f:
            pickle.dump(model_data, f)
            
        print(f"✅ Models saved to {model_path}")
        
    def load_model(self, model_path: str = "../models/collaborative_filtering_model.pkl") -> None:
        """
        Load pre-trained models
        
        Args:
            model_path (str): Path to the saved models
        """
        try:
            with open(model_path, 'rb') as f:
                model_data = pickle.load(f)
                
            self.svd_model = model_data['svd_model']
            self.knn_user_model = model_data['knn_user_model']
            self.knn_item_model = model_data['knn_item_model']
            self.nmf_model = model_data['nmf_model']
            self.model_metrics = model_data['model_metrics']
            self.trainset = model_data['trainset']
            self.movies_df = model_data['movies_df']
            self.ratings_df = model_data['ratings_df']
            
            print(f"✅ Models loaded from {model_path}")
            
        except FileNotFoundError:
            print(f"❌ Model file not found at {model_path}")
            raise
            
    def get_model_info(self) -> Dict[str, Any]:
        """
        Get information about trained models
        
        Returns:
            Dict[str, Any]: Model information
        """
        info = {
            'total_users': self.ratings_df['userId'].nunique() if self.ratings_df is not None else 0,
            'total_movies': self.ratings_df['movieId'].nunique() if self.ratings_df is not None else 0,
            'total_ratings': len(self.ratings_df) if self.ratings_df is not None else 0,
            'trained_models': list(self.model_metrics.keys()),
            'model_metrics': self.model_metrics
        }
        
        return info


def main():
    """
    Main function to test the Collaborative Filtering Recommender
    """
    # Initialize recommender
    recommender = CollaborativeFilteringRecommender()
    
    # Load and prepare data
    recommender.load_data()
    recommender.prepare_surprise_dataset()
    
    # Train models
    print("\n🧪 Training Collaborative Filtering Models...")
    recommender.train_svd_model()
    recommender.train_knn_models()
    recommender.train_nmf_model()
    
    # Test recommendations
    try:
        # Get user recommendations
        user_recs = recommender.get_user_recommendations(1, 5, 'SVD')
        print(f"\n👤 User 1 Recommendations:")
        for i, rec in enumerate(user_recs, 1):
            print(f"{i}. {rec['title']} (Predicted: {rec['predicted_rating']})")
            
        # Get movie recommendations
        movie_recs = recommender.get_movie_recommendations(1, 5)
        print(f"\n🎬 Movies similar to Movie ID 1:")
        for i, rec in enumerate(movie_recs, 1):
            print(f"{i}. {rec['title']}")
            
        # Predict rating
        predicted = recommender.predict_rating(1, 10, 'SVD')
        print(f"\n⭐ Predicted rating for User 1, Movie 10: {predicted}")
        
        # Save models
        recommender.save_model()
        
        print("\n✅ All tests completed successfully!")
        
    except Exception as e:
        print(f"❌ Error during testing: {e}")


if __name__ == "__main__":
    main()
