"""
Data Loader Module for Movie Recommendation System
Handles loading, merging, and preprocessing of MovieLens dataset
"""

import pandas as pd
import numpy as np
import os
from typing import Tuple, Dict, Any


class DataLoader:
    """
    A class to load and handle MovieLens dataset operations
    """
    
    def __init__(self, data_path: str = "../dataset"):
        """
        Initialize DataLoader with dataset path
        
        Args:
            data_path (str): Path to the dataset directory
        """
        self.data_path = data_path
        self.movies_df = None
        self.ratings_df = None
        self.merged_df = None
        
    def load_datasets(self) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """
        Load movies and ratings datasets
        
        Returns:
            Tuple[pd.DataFrame, pd.DataFrame]: Movies and Ratings dataframes
        """
        try:
            # Load movies dataset
            movies_path = os.path.join(self.data_path, "movies.csv")
            self.movies_df = pd.read_csv(movies_path)
            
            # Load ratings dataset
            ratings_path = os.path.join(self.data_path, "ratings.csv")
            self.ratings_df = pd.read_csv(ratings_path)
            
            print(f"✅ Movies dataset loaded: {len(self.movies_df)} movies")
            print(f"✅ Ratings dataset loaded: {len(self.ratings_df)} ratings")
            
            return self.movies_df, self.ratings_df
            
        except FileNotFoundError as e:
            print(f"❌ Error loading datasets: {e}")
            print("Please ensure movies.csv and ratings.csv are in the dataset directory")
            raise
            
    def merge_datasets(self) -> pd.DataFrame:
        """
        Merge movies and ratings datasets on movieId
        
        Returns:
            pd.DataFrame: Merged dataset
        """
        if self.movies_df is None or self.ratings_df is None:
            self.load_datasets()
            
        try:
            # Merge datasets
            self.merged_df = pd.merge(self.ratings_df, self.movies_df, on='movieId')
            
            print(f"✅ Datasets merged successfully: {len(self.merged_df)} records")
            
            return self.merged_df
            
        except Exception as e:
            print(f"❌ Error merging datasets: {e}")
            raise
            
    def handle_missing_values(self, df: pd.DataFrame = None) -> pd.DataFrame:
        """
        Handle missing values in the dataset
        
        Args:
            df (pd.DataFrame): DataFrame to clean (default: merged_df)
            
        Returns:
            pd.DataFrame: Cleaned DataFrame
        """
        if df is None:
            df = self.merged_df
            
        if df is None:
            raise ValueError("No dataset available. Please load and merge datasets first.")
            
        try:
            # Check for missing values
            missing_values = df.isnull().sum()
            print("Missing values before cleaning:")
            print(missing_values[missing_values > 0])
            
            # Handle missing values
            # For ratings, we'll drop rows with missing ratings
            df_cleaned = df.dropna(subset=['rating'])
            
            # For other columns, fill with appropriate defaults
            if 'title' in df_cleaned.columns:
                df_cleaned['title'] = df_cleaned['title'].fillna('Unknown Title')
            if 'genres' in df_cleaned.columns:
                df_cleaned['genres'] = df_cleaned['genres'].fillna('Unknown')
                
            print(f"✅ Missing values handled: {len(df_cleaned)} records remaining")
            
            return df_cleaned
            
        except Exception as e:
            print(f"❌ Error handling missing values: {e}")
            raise
            
    def get_dataset_info(self) -> Dict[str, Any]:
        """
        Get comprehensive information about the loaded dataset
        
        Returns:
            Dict[str, Any]: Dataset statistics and information
        """
        if self.merged_df is None:
            self.merge_datasets()
            
        info = {
            'total_ratings': len(self.merged_df),
            'total_movies': self.merged_df['movieId'].nunique(),
            'total_users': self.merged_df['userId'].nunique(),
            'rating_range': {
                'min': self.merged_df['rating'].min(),
                'max': self.merged_df['rating'].max(),
                'mean': self.merged_df['rating'].mean()
            },
            'unique_genres': self._get_unique_genres(),
            'ratings_per_user': {
                'mean': self.merged_df.groupby('userId')['rating'].count().mean(),
                'min': self.merged_df.groupby('userId')['rating'].count().min(),
                'max': self.merged_df.groupby('userId')['rating'].count().max()
            },
            'ratings_per_movie': {
                'mean': self.merged_df.groupby('movieId')['rating'].count().mean(),
                'min': self.merged_df.groupby('movieId')['rating'].count().min(),
                'max': self.merged_df.groupby('movieId')['rating'].count().max()
            }
        }
        
        return info
        
    def _get_unique_genres(self) -> list:
        """
        Extract unique genres from the dataset
        
        Returns:
            list: List of unique genres
        """
        if self.movies_df is None:
            self.load_datasets()
            
        all_genres = []
        for genres in self.movies_df['genres'].str.split('|'):
            if isinstance(genres, list):
                all_genres.extend(genres)
                
        return sorted(list(set(all_genres)))
        
    def get_popular_movies(self, min_ratings: int = 50, top_n: int = 10) -> pd.DataFrame:
        """
        Get popular movies based on average rating and number of ratings
        
        Args:
            min_ratings (int): Minimum number of ratings to consider
            top_n (int): Number of top movies to return
            
        Returns:
            pd.DataFrame: Popular movies with their statistics
        """
        if self.merged_df is None:
            self.merge_datasets()
            
        # Calculate movie statistics
        movie_stats = self.merged_df.groupby('movieId').agg({
            'rating': ['count', 'mean'],
            'title': 'first'
        }).round(2)
        
        # Flatten column names
        movie_stats.columns = ['rating_count', 'avg_rating', 'title']
        
        # Filter movies with minimum ratings
        popular_movies = movie_stats[movie_stats['rating_count'] >= min_ratings]
        
        # Sort by average rating and rating count
        popular_movies = popular_movies.sort_values(
            ['avg_rating', 'rating_count'], 
            ascending=[False, False]
        ).head(top_n)
        
        return popular_movies.reset_index()
        
    def get_user_ratings(self, user_id: int) -> pd.DataFrame:
        """
        Get all ratings for a specific user
        
        Args:
            user_id (int): User ID
            
        Returns:
            pd.DataFrame: User's ratings
        """
        if self.merged_df is None:
            self.merge_datasets()
            
        user_ratings = self.merged_df[self.merged_df['userId'] == user_id]
        return user_ratings.sort_values('rating', ascending=False)
        
    def get_movie_ratings(self, movie_id: int) -> pd.DataFrame:
        """
        Get all ratings for a specific movie
        
        Args:
            movie_id (int): Movie ID
            
        Returns:
            pd.DataFrame: Movie's ratings
        """
        if self.merged_df is None:
            self.merge_datasets()
            
        movie_ratings = self.merged_df[self.merged_df['movieId'] == movie_id]
        return movie_ratings.sort_values('rating', ascending=False)


def main():
    """
    Main function to test the DataLoader class
    """
    # Initialize DataLoader
    loader = DataLoader()
    
    # Load datasets
    movies_df, ratings_df = loader.load_datasets()
    
    # Merge datasets
    merged_df = loader.merge_datasets()
    
    # Handle missing values
    cleaned_df = loader.handle_missing_values()
    
    # Get dataset information
    info = loader.get_dataset_info()
    print("\n📊 Dataset Information:")
    for key, value in info.items():
        print(f"  {key}: {value}")
    
    # Get popular movies
    popular = loader.get_popular_movies()
    print(f"\n🎬 Top 10 Popular Movies:")
    print(popular[['title', 'avg_rating', 'rating_count']].to_string(index=False))


if __name__ == "__main__":
    main()
