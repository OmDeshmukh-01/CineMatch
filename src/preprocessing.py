"""
Data Preprocessing Module for Movie Recommendation System
Handles feature engineering, text processing, and data transformation
"""

import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer
from sklearn.preprocessing import StandardScaler, LabelEncoder
import re
from typing import Tuple, Dict, List, Any
import warnings
warnings.filterwarnings('ignore')


class DataPreprocessor:
    """
    A class to preprocess movie data for recommendation systems
    """
    
    def __init__(self):
        """
        Initialize DataPreprocessor with default parameters
        """
        self.tfidf_vectorizer = None
        self.count_vectorizer = None
        self.scaler = StandardScaler()
        self.label_encoder = LabelEncoder()
        self.movies_features = None
        self.feature_matrix = None
        
    def clean_movie_titles(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Clean and standardize movie titles
        
        Args:
            df (pd.DataFrame): DataFrame with movie titles
            
        Returns:
            pd.DataFrame: DataFrame with cleaned titles
        """
        df_cleaned = df.copy()
        
        if 'title' in df_cleaned.columns:
            # Remove year from title and store it separately
            df_cleaned['year'] = df_cleaned['title'].str.extract(r'\((\d{4})\)')
            df_cleaned['clean_title'] = df_cleaned['title'].str.replace(r'\(\d{4}\)', '').str.strip()
            
            # Handle missing years
            df_cleaned['year'] = pd.to_numeric(df_cleaned['year'], errors='coerce')
            
        print("✅ Movie titles cleaned and years extracted")
        return df_cleaned
        
    def process_genres(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Process movie genres and create genre features
        
        Args:
            df (pd.DataFrame): DataFrame with genres column
            
        Returns:
            pd.DataFrame: DataFrame with processed genre features
        """
        df_processed = df.copy()
        
        if 'genres' in df_processed.columns:
            # Split genres and create binary features
            all_genres = set()
            for genres in df_processed['genres'].str.split('|'):
                if isinstance(genres, list):
                    all_genres.update(genres)
            
            # Remove 'no genres listed' if present
            all_genres.discard('(no genres listed)')
            
            # Create binary genre columns
            for genre in sorted(all_genres):
                df_processed[f'genre_{genre.lower().replace(" ", "_").replace("-", "_")}'] = \
                    df_processed['genres'].str.contains(genre, case=False, na=False).astype(int)
            
            # Count number of genres per movie
            df_processed['genre_count'] = df_processed['genres'].str.split('|').str.len()
            
        print(f"✅ Processed {len(all_genres)} unique genres")
        return df_processed
        
    def create_text_features(self, df: pd.DataFrame, text_columns: List[str] = None) -> pd.DataFrame:
        """
        Create combined text features for content-based filtering
        
        Args:
            df (pd.DataFrame): Input DataFrame
            text_columns (List[str]): Columns to combine for text features
            
        Returns:
            pd.DataFrame: DataFrame with combined text features
        """
        df_text = df.copy()
        
        if text_columns is None:
            text_columns = ['title', 'genres']
            
        # Combine text columns
        available_columns = [col for col in text_columns if col in df_text.columns]
        
        if available_columns:
            # Fill missing values and combine text
            for col in available_columns:
                df_text[col] = df_text[col].fillna('')
            
            # Create combined text feature
            df_text['combined_features'] = df_text[available_columns].apply(
                lambda x: ' '.join(x.astype(str)), axis=1
            )
            
            # Clean combined text
            df_text['combined_features'] = df_text['combined_features'].str.replace('|', ' ')
            df_text['combined_features'] = df_text['combined_features'].str.lower()
            df_text['combined_features'] = df_text['combined_features'].str.replace(r'[^\w\s]', ' ')
            df_text['combined_features'] = df_text['combined_features'].str.replace(r'\s+', ' ').str.strip()
            
        print("✅ Combined text features created")
        return df_text
        
    def create_tfidf_features(self, df: pd.DataFrame, text_column: str = 'combined_features', 
                             max_features: int = 5000) -> np.ndarray:
        """
        Create TF-IDF features from text data
        
        Args:
            df (pd.DataFrame): DataFrame with text data
            text_column (str): Column name for text features
            max_features (int): Maximum number of features
            
        Returns:
            np.ndarray: TF-IDF feature matrix
        """
        if text_column not in df.columns:
            raise ValueError(f"Column '{text_column}' not found in DataFrame")
            
        # Initialize TF-IDF Vectorizer
        self.tfidf_vectorizer = TfidfVectorizer(
            max_features=max_features,
            stop_words='english',
            ngram_range=(1, 2),
            min_df=2,
            max_df=0.8
        )
        
        # Fit and transform text data
        tfidf_matrix = self.tfidf_vectorizer.fit_transform(df[text_column])
        
        print(f"✅ TF-IDF features created: {tfidf_matrix.shape}")
        self.feature_matrix = tfidf_matrix
        
        return tfidf_matrix
        
    def create_count_features(self, df: pd.DataFrame, text_column: str = 'combined_features',
                             max_features: int = 5000) -> np.ndarray:
        """
        Create Count Vectorizer features from text data
        
        Args:
            df (pd.DataFrame): DataFrame with text data
            text_column (str): Column name for text features
            max_features (int): Maximum number of features
            
        Returns:
            np.ndarray: Count feature matrix
        """
        if text_column not in df.columns:
            raise ValueError(f"Column '{text_column}' not found in DataFrame")
            
        # Initialize Count Vectorizer
        self.count_vectorizer = CountVectorizer(
            max_features=max_features,
            stop_words='english',
            ngram_range=(1, 2),
            min_df=2,
            max_df=0.8
        )
        
        # Fit and transform text data
        count_matrix = self.count_vectorizer.fit_transform(df[text_column])
        
        print(f"✅ Count features created: {count_matrix.shape}")
        
        return count_matrix
        
    def create_user_movie_features(self, ratings_df: pd.DataFrame, movies_df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """
        Create user and movie feature matrices for collaborative filtering
        
        Args:
            ratings_df (pd.DataFrame): Ratings DataFrame
            movies_df (pd.DataFrame): Movies DataFrame
            
        Returns:
            Tuple[pd.DataFrame, pd.DataFrame]: User features and Movie features
        """
        # User features
        user_stats = ratings_df.groupby('userId').agg({
            'rating': ['count', 'mean', 'std'],
            'movieId': 'nunique'
        }).round(3)
        
        user_stats.columns = ['rating_count', 'avg_rating', 'rating_std', 'movies_rated']
        user_stats['rating_std'] = user_stats['rating_std'].fillna(0)
        
        # Movie features
        movie_stats = ratings_df.groupby('movieId').agg({
            'rating': ['count', 'mean', 'std'],
            'userId': 'nunique'
        }).round(3)
        
        movie_stats.columns = ['rating_count', 'avg_rating', 'rating_std', 'unique_users']
        movie_stats['rating_std'] = movie_stats['rating_std'].fillna(0)
        
        # Merge with movie metadata
        movie_features = movie_stats.merge(movies_df[['movieId', 'title', 'genres']], 
                                         left_index=True, right_on='movieId', how='left')
        
        print(f"✅ User features created: {len(user_stats)} users")
        print(f"✅ Movie features created: {len(movie_features)} movies")
        
        return user_stats, movie_features
        
    def normalize_ratings(self, ratings_df: pd.DataFrame) -> pd.DataFrame:
        """
        Normalize ratings for better model performance
        
        Args:
            ratings_df (pd.DataFrame): Ratings DataFrame
            
        Returns:
            pd.DataFrame: DataFrame with normalized ratings
        """
        df_normalized = ratings_df.copy()
        
        # User-based normalization (subtract user mean)
        user_means = ratings_df.groupby('userId')['rating'].mean()
        df_normalized['user_mean'] = df_normalized['userId'].map(user_means)
        df_normalized['normalized_rating'] = df_normalized['rating'] - df_normalized['user_mean']
        
        # Movie-based normalization (subtract movie mean)
        movie_means = ratings_df.groupby('movieId')['rating'].mean()
        df_normalized['movie_mean'] = df_normalized['movieId'].map(movie_means)
        df_normalized['movie_normalized_rating'] = df_normalized['rating'] - df_normalized['movie_mean']
        
        print("✅ Ratings normalized (user and movie based)")
        
        return df_normalized
        
    def create_popularity_features(self, ratings_df: pd.DataFrame, movies_df: pd.DataFrame) -> pd.DataFrame:
        """
        Create popularity-based features for movies
        
        Args:
            ratings_df (pd.DataFrame): Ratings DataFrame
            movies_df (pd.DataFrame): Movies DataFrame
            
        Returns:
            pd.DataFrame: DataFrame with popularity features
        """
        # Calculate popularity metrics
        movie_popularity = ratings_df.groupby('movieId').agg({
            'rating': ['count', 'mean', 'median'],
            'userId': 'nunique'
        }).round(3)
        
        movie_popularity.columns = ['rating_count', 'avg_rating', 'median_rating', 'unique_users']
        
        # Calculate popularity score (weighted combination)
        movie_popularity['popularity_score'] = (
            0.4 * movie_popularity['rating_count'] / movie_popularity['rating_count'].max() +
            0.3 * movie_popularity['avg_rating'] / 5.0 +
            0.3 * movie_popularity['unique_users'] / movie_popularity['unique_users'].max()
        )
        
        # Create popularity tiers
        movie_popularity['popularity_tier'] = pd.qcut(
            movie_popularity['popularity_score'], 
            q=5, 
            labels=['Very Low', 'Low', 'Medium', 'High', 'Very High']
        )
        
        # Merge with movies data
        popularity_features = movie_popularity.merge(
            movies_df[['movieId', 'title', 'genres']], 
            left_index=True, right_on='movieId', how='left'
        )
        
        print("✅ Popularity features created")
        
        return popularity_features
        
    def create_temporal_features(self, ratings_df: pd.DataFrame) -> pd.DataFrame:
        """
        Create temporal features from timestamp data
        
        Args:
            ratings_df (pd.DataFrame): Ratings DataFrame with timestamp
            
        Returns:
            pd.DataFrame: DataFrame with temporal features
        """
        df_temporal = ratings_df.copy()
        
        if 'timestamp' in df_temporal.columns:
            # Convert timestamp to datetime
            df_temporal['datetime'] = pd.to_datetime(df_temporal['timestamp'], unit='s')
            
            # Extract temporal features
            df_temporal['year'] = df_temporal['datetime'].dt.year
            df_temporal['month'] = df_temporal['datetime'].dt.month
            df_temporal['day_of_week'] = df_temporal['datetime'].dt.dayofweek
            df_temporal['hour'] = df_temporal['datetime'].dt.hour
            
            # Create seasonal features
            df_temporal['season'] = df_temporal['month'].map({
                12: 'Winter', 1: 'Winter', 2: 'Winter',
                3: 'Spring', 4: 'Spring', 5: 'Spring',
                6: 'Summer', 7: 'Summer', 8: 'Summer',
                9: 'Fall', 10: 'Fall', 11: 'Fall'
            })
            
            # Calculate days since first rating for each user
            user_first_rating = df_temporal.groupby('userId')['datetime'].min()
            df_temporal['days_since_first'] = (
                df_temporal['datetime'] - df_temporal['userId'].map(user_first_rating)
            ).dt.days
            
        print("✅ Temporal features created")
        
        return df_temporal
        
    def get_feature_importance(self, feature_names: List[str] = None) -> Dict[str, float]:
        """
        Get feature importance from TF-IDF vectorizer
        
        Args:
            feature_names (List[str]): List of feature names
            
        Returns:
            Dict[str, float]: Feature importance scores
        """
        if self.tfidf_vectorizer is None:
            return {}
            
        if feature_names is None:
            feature_names = self.tfidf_vectorizer.get_feature_names_out()
            
        # Calculate average TF-IDF score for each feature
        if self.feature_matrix is not None:
            importance = np.array(self.feature_matrix.mean(axis=0)).flatten()
            feature_importance = dict(zip(feature_names, importance))
            
            # Sort by importance
            feature_importance = dict(sorted(feature_importance.items(), 
                                           key=lambda x: x[1], reverse=True))
            
            return feature_importance
            
        return {}


def main():
    """
    Main function to test the DataPreprocessor class
    """
    from data_loader import DataLoader
    
    # Initialize and load data
    loader = DataLoader()
    movies_df, ratings_df = loader.load_datasets()
    merged_df = loader.merge_datasets()
    
    # Initialize preprocessor
    preprocessor = DataPreprocessor()
    
    # Test preprocessing functions
    print("🧪 Testing DataPreprocessor...")
    
    # Clean titles
    movies_clean = preprocessor.clean_movie_titles(movies_df)
    
    # Process genres
    movies_processed = preprocessor.process_genres(movies_clean)
    
    # Create text features
    movies_text = preprocessor.create_text_features(movies_processed)
    
    # Create TF-IDF features
    tfidf_matrix = preprocessor.create_tfidf_features(movies_text)
    
    # Create user-movie features
    user_features, movie_features = preprocessor.create_user_movie_features(ratings_df, movies_df)
    
    # Create popularity features
    popularity_features = preprocessor.create_popularity_features(ratings_df, movies_df)
    
    print("\n✅ All preprocessing tests completed successfully!")


if __name__ == "__main__":
    main()
