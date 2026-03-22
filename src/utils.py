"""
Utility Functions for Movie Recommendation System
Common helper functions, API integrations, and utilities
"""

import requests
import pandas as pd
import numpy as np
import os
from typing import List, Dict, Any, Optional, Tuple
import json
import re
from PIL import Image
import io
import base64
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')


class TMDBAPI:
    """
    TMDB (The Movie Database) API integration for movie posters and metadata
    """
    
    def __init__(self, api_key: str = None):
        """
        Initialize TMDB API client
        
        Args:
            api_key (str): TMDB API key (can be set via environment variable)
        """
        self.api_key = api_key or os.getenv('TMDB_API_KEY')
        self.base_url = "https://api.themoviedb.org/3"
        self.image_base_url = "https://image.tmdb.org/t/p/w500"
        
        if not self.api_key:
            print("⚠️ TMDB API key not found. Some features may be limited.")
            
    def search_movie(self, title: str, year: int = None) -> Optional[Dict[str, Any]]:
        """
        Search for a movie by title
        
        Args:
            title (str): Movie title to search
            year (int): Optional year for better matching
            
        Returns:
            Optional[Dict[str, Any]]: Movie information or None if not found
        """
        if not self.api_key:
            return None
            
        try:
            params = {
                'api_key': self.api_key,
                'query': title,
                'language': 'en-US',
                'page': 1
            }
            
            if year:
                params['year'] = year
                
            response = requests.get(f"{self.base_url}/search/movie", params=params)
            response.raise_for_status()
            
            data = response.json()
            
            if data['results']:
                # Return the first (most relevant) result
                return data['results'][0]
                
            return None
            
        except Exception as e:
            print(f"❌ Error searching TMDB: {e}")
            return None
            
    def get_movie_poster_url(self, title: str, year: int = None) -> Optional[str]:
        """
        Get movie poster URL
        
        Args:
            title (str): Movie title
            year (int): Optional year
            
        Returns:
            Optional[str]: Poster URL or None if not found
        """
        movie_data = self.search_movie(title, year)
        
        if movie_data and movie_data.get('poster_path'):
            return f"{self.image_base_url}{movie_data['poster_path']}"
            
        return None
        
    def get_movie_details(self, title: str, year: int = None) -> Optional[Dict[str, Any]]:
        """
        Get detailed movie information
        
        Args:
            title (str): Movie title
            year (int): Optional year
            
        Returns:
            Optional[Dict[str, Any]]: Detailed movie information
        """
        if not self.api_key:
            return None
            
        search_result = self.search_movie(title, year)
        
        if search_result:
            try:
                movie_id = search_result['id']
                
                params = {
                    'api_key': self.api_key,
                    'language': 'en-US',
                    'append_to_response': 'credits,videos'
                }
                
                response = requests.get(f"{self.base_url}/movie/{movie_id}", params=params)
                response.raise_for_status()
                
                return response.json()
                
            except Exception as e:
                print(f"❌ Error getting movie details: {e}")
                
        return None
        
    def download_poster(self, title: str, year: int = None, save_path: str = None) -> Optional[str]:
        """
        Download movie poster image
        
        Args:
            title (str): Movie title
            year (int): Optional year
            save_path (str): Path to save the poster
            
        Returns:
            Optional[str]: Path to saved poster or None if failed
        """
        poster_url = self.get_movie_poster_url(title, year)
        
        if not poster_url:
            return None
            
        try:
            response = requests.get(poster_url)
            response.raise_for_status()
            
            if save_path is None:
                # Create a safe filename
                safe_title = re.sub(r'[^\w\s-]', '', title).strip()
                safe_title = re.sub(r'[-\s]+', '_', safe_title)
                save_path = f"posters/{safe_title}.jpg"
                
            # Create directory if it doesn't exist
            os.makedirs(os.path.dirname(save_path), exist_ok=True)
            
            # Save image
            with open(save_path, 'wb') as f:
                f.write(response.content)
                
            return save_path
            
        except Exception as e:
            print(f"❌ Error downloading poster: {e}")
            return None


class DataVisualizer:
    """
    Utility class for creating data visualizations
    """
    
    @staticmethod
    def create_rating_distribution(ratings_df: pd.DataFrame) -> Dict[str, Any]:
        """
        Create rating distribution data
        
        Args:
            ratings_df (pd.DataFrame): Ratings DataFrame
            
        Returns:
            Dict[str, Any]: Rating distribution data
        """
        distribution = ratings_df['rating'].value_counts().sort_index()
        
        return {
            'ratings': distribution.index.tolist(),
            'counts': distribution.values.tolist(),
            'total_ratings': len(ratings_df),
            'avg_rating': ratings_df['rating'].mean(),
            'median_rating': ratings_df['rating'].median()
        }
        
    @staticmethod
    def create_genre_distribution(movies_df: pd.DataFrame) -> Dict[str, Any]:
        """
        Create genre distribution data
        
        Args:
            movies_df (pd.DataFrame): Movies DataFrame
            
        Returns:
            Dict[str, Any]: Genre distribution data
        """
        all_genres = []
        for genres in movies_df['genres'].str.split('|'):
            if isinstance(genres, list):
                all_genres.extend(genres)
                
        genre_counts = pd.Series(all_genres).value_counts()
        
        return {
            'genres': genre_counts.index.tolist(),
            'counts': genre_counts.values.tolist(),
            'total_movies': len(movies_df),
            'unique_genres': len(genre_counts)
        }
        
    @staticmethod
    def create_top_movies_chart(ratings_df: pd.DataFrame, movies_df: pd.DataFrame, 
                              min_ratings: int = 50, top_n: int = 10) -> Dict[str, Any]:
        """
        Create top movies by average rating data
        
        Args:
            ratings_df (pd.DataFrame): Ratings DataFrame
            movies_df (pd.DataFrame): Movies DataFrame
            min_ratings (int): Minimum number of ratings
            top_n (int): Number of top movies
            
        Returns:
            Dict[str, Any]: Top movies data
        """
        # Calculate movie statistics
        movie_stats = ratings_df.groupby('movieId').agg({
            'rating': ['count', 'mean']
        }).round(2)
        
        movie_stats.columns = ['rating_count', 'avg_rating']
        
        # Filter movies with minimum ratings
        popular_movies = movie_stats[movie_stats['rating_count'] >= min_ratings]
        
        # Get top movies
        top_movies = popular_movies.sort_values('avg_rating', ascending=False).head(top_n)
        
        # Merge with movie titles
        top_movies = top_movies.merge(movies_df[['movieId', 'title']], 
                                    left_index=True, right_on='movieId', how='left')
        
        return {
            'titles': top_movies['title'].tolist(),
            'avg_ratings': top_movies['avg_rating'].tolist(),
            'rating_counts': top_movies['rating_count'].tolist(),
            'min_ratings_filter': min_ratings
        }
        
    @staticmethod
    def create_user_activity_chart(ratings_df: pd.DataFrame) -> Dict[str, Any]:
        """
        Create user activity data
        
        Args:
            ratings_df (pd.DataFrame): Ratings DataFrame
            
        Returns:
            Dict[str, Any]: User activity data
        """
        user_stats = ratings_df.groupby('userId').agg({
            'rating': ['count', 'mean']
        }).round(2)
        
        user_stats.columns = ['rating_count', 'avg_rating']
        
        # Create bins for rating counts
        bins = [0, 10, 50, 100, 500, 1000, float('inf')]
        labels = ['1-10', '11-50', '51-100', '101-500', '501-1000', '1000+']
        
        user_stats['activity_bin'] = pd.cut(user_stats['rating_count'], 
                                          bins=bins, labels=labels, right=False)
        
        activity_distribution = user_stats['activity_bin'].value_counts().sort_index()
        
        return {
            'activity_levels': activity_distribution.index.tolist(),
            'user_counts': activity_distribution.values.tolist(),
            'avg_ratings_per_bin': user_stats.groupby('activity_bin')['avg_rating'].mean().round(2).tolist(),
            'total_users': len(user_stats)
        }


class MovieMatcher:
    """
    Utility class for matching movie titles and handling variations
    """
    
    @staticmethod
    def clean_title(title: str) -> str:
        """
        Clean and normalize movie title
        
        Args:
            title (str): Original title
            
        Returns:
            str: Cleaned title
        """
        # Remove year in parentheses
        title = re.sub(r'\(\d{4}\)', '', title).strip()
        
        # Remove special characters and convert to lowercase
        title = re.sub(r'[^\w\s]', '', title).lower()
        
        # Remove extra whitespace
        title = re.sub(r'\s+', ' ', title).strip()
        
        return title
        
    @staticmethod
    def find_best_match(search_title: str, movie_list: List[str], 
                       min_similarity: float = 0.6) -> Optional[str]:
        """
        Find best matching movie title from a list
        
        Args:
            search_title (str): Title to search for
            movie_list (List[str]): List of movie titles
            min_similarity (float): Minimum similarity threshold
            
        Returns:
            Optional[str]: Best matching title or None
        """
        from difflib import SequenceMatcher
        
        search_clean = MovieMatcher.clean_title(search_title)
        best_match = None
        best_score = 0
        
        for movie_title in movie_list:
            movie_clean = MovieMatcher.clean_title(movie_title)
            similarity = SequenceMatcher(None, search_clean, movie_clean).ratio()
            
            if similarity > best_score and similarity >= min_similarity:
                best_score = similarity
                best_match = movie_title
                
        return best_match
        
    @staticmethod
    def extract_year(title: str) -> Optional[int]:
        """
        Extract year from movie title
        
        Args:
            title (str): Movie title
            
        Returns:
            Optional[int]: Year or None if not found
        """
        year_match = re.search(r'\((\d{4})\)', title)
        if year_match:
            return int(year_match.group(1))
        return None


class RatingPredictor:
    """
    Utility class for rating predictions and confidence scores
    """
    
    @staticmethod
    def calculate_confidence_score(predicted_rating: float, 
                                 user_rating_count: int = 0,
                                 movie_rating_count: int = 0) -> Dict[str, Any]:
        """
        Calculate confidence score for prediction
        
        Args:
            predicted_rating (float): Predicted rating
            user_rating_count (int): Number of user's previous ratings
            movie_rating_count (int): Number of movie's ratings
            
        Returns:
            Dict[str, Any]: Confidence information
        """
        # Base confidence from rating extremity
        if predicted_rating >= 4.5 or predicted_rating <= 1.5:
            base_confidence = 0.8
        elif predicted_rating >= 4.0 or predicted_rating <= 2.0:
            base_confidence = 0.6
        else:
            base_confidence = 0.4
            
        # Adjust based on data availability
        if user_rating_count > 100:
            user_factor = 1.0
        elif user_rating_count > 20:
            user_factor = 0.8
        elif user_rating_count > 5:
            user_factor = 0.6
        else:
            user_factor = 0.4
            
        if movie_rating_count > 1000:
            movie_factor = 1.0
        elif movie_rating_count > 100:
            movie_factor = 0.8
        elif movie_rating_count > 20:
            movie_factor = 0.6
        else:
            movie_factor = 0.4
            
        # Calculate final confidence
        confidence = base_confidence * user_factor * movie_factor
        
        # Determine confidence level
        if confidence >= 0.7:
            level = "High"
        elif confidence >= 0.5:
            level = "Medium"
        else:
            level = "Low"
            
        return {
            'confidence_score': round(confidence, 3),
            'confidence_level': level,
            'user_factor': user_factor,
            'movie_factor': movie_factor,
            'base_confidence': base_confidence
        }
        
    @staticmethod
    def get_rating_distribution_stats(ratings: List[float]) -> Dict[str, Any]:
        """
        Get statistics for rating distribution
        
        Args:
            ratings (List[float]): List of ratings
            
        Returns:
            Dict[str, Any]: Rating statistics
        """
        if not ratings:
            return {}
            
        ratings_array = np.array(ratings)
        
        return {
            'count': len(ratings),
            'mean': round(np.mean(ratings_array), 2),
            'median': round(np.median(ratings_array), 2),
            'std': round(np.std(ratings_array), 2),
            'min': float(np.min(ratings_array)),
            'max': float(np.max(ratings_array)),
            'q25': round(np.percentile(ratings_array, 25), 2),
            'q75': round(np.percentile(ratings_array, 75), 2)
        }


class ConfigManager:
    """
    Configuration management utility
    """
    
    @staticmethod
    def load_config(config_path: str = "config.json") -> Dict[str, Any]:
        """
        Load configuration from JSON file
        
        Args:
            config_path (str): Path to config file
            
        Returns:
            Dict[str, Any]: Configuration dictionary
        """
        try:
            with open(config_path, 'r') as f:
                return json.load(f)
        except FileNotFoundError:
            print(f"⚠️ Config file {config_path} not found. Using defaults.")
            return ConfigManager.get_default_config()
        except json.JSONDecodeError as e:
            print(f"❌ Error parsing config file: {e}")
            return ConfigManager.get_default_config()
            
    @staticmethod
    def save_config(config: Dict[str, Any], config_path: str = "config.json") -> None:
        """
        Save configuration to JSON file
        
        Args:
            config (Dict[str, Any]): Configuration dictionary
            config_path (str): Path to save config
        """
        try:
            with open(config_path, 'w') as f:
                json.dump(config, f, indent=2)
            print(f"✅ Configuration saved to {config_path}")
        except Exception as e:
            print(f"❌ Error saving config: {e}")
            
    @staticmethod
    def get_default_config() -> Dict[str, Any]:
        """
        Get default configuration
        
        Returns:
            Dict[str, Any]: Default configuration
        """
        return {
            "data": {
                "dataset_path": "../dataset",
                "movies_file": "movies.csv",
                "ratings_file": "ratings.csv"
            },
            "models": {
                "content_based": {
                    "max_features": 5000,
                    "feature_weights": {
                        "title": 0.3,
                        "genres": 0.5,
                        "overview": 0.2
                    }
                },
                "collaborative": {
                    "svd": {
                        "n_factors": 100,
                        "n_epochs": 20,
                        "lr_all": 0.005,
                        "reg_all": 0.02
                    },
                    "knn": {
                        "sim_options": {
                            "name": "cosine",
                            "min_support": 5
                        }
                    }
                },
                "hybrid": {
                    "content_weight": 0.4,
                    "collaborative_weight": 0.6
                }
            },
            "api": {
                "tmdb_api_key": None,
                "poster_size": "w500"
            },
            "ui": {
                "default_recommendations": 10,
                "max_recommendations": 50,
                "confidence_threshold": 0.5
            }
        }


class PerformanceMonitor:
    """
    Performance monitoring utility
    """
    
    def __init__(self):
        """Initialize performance monitor"""
        self.metrics = {}
        
    def start_timer(self, operation: str) -> None:
        """
        Start timing an operation
        
        Args:
            operation (str): Operation name
        """
        self.metrics[operation] = {'start_time': datetime.now()}
        
    def end_timer(self, operation: str) -> float:
        """
        End timing an operation and return duration
        
        Args:
            operation (str): Operation name
            
        Returns:
            float: Duration in seconds
        """
        if operation not in self.metrics:
            return 0.0
            
        start_time = self.metrics[operation]['start_time']
        end_time = datetime.now()
        duration = (end_time - start_time).total_seconds()
        
        self.metrics[operation]['end_time'] = end_time
        self.metrics[operation]['duration'] = duration
        
        return duration
        
    def get_performance_report(self) -> Dict[str, Any]:
        """
        Get performance report
        
        Returns:
            Dict[str, Any]: Performance metrics
        """
        report = {}
        
        for operation, metrics in self.metrics.items():
            if 'duration' in metrics:
                report[operation] = {
                    'duration_seconds': metrics['duration'],
                    'duration_formatted': f"{metrics['duration']:.3f}s"
                }
                
        return report
        
    def log_performance(self, operation: str, details: Dict[str, Any] = None) -> None:
        """
        Log performance metrics
        
        Args:
            operation (str): Operation name
            details (Dict[str, Any]): Additional details
        """
        if operation in self.metrics and 'duration' in self.metrics[operation]:
            duration = self.metrics[operation]['duration']
            print(f"⏱️ {operation}: {duration:.3f}s")
            
            if details:
                for key, value in details.items():
                    print(f"   📊 {key}: {value}")


def create_sample_data(output_path: str = "../dataset") -> None:
    """
    Create sample dataset for testing
    
    Args:
        output_path (str): Path to save sample data
    """
    os.makedirs(output_path, exist_ok=True)
    
    # Sample movies data
    movies_data = {
        'movieId': [1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
        'title': [
            'Toy Story (1995)',
            'Jumanji (1995)',
            'Grumpier Old Men (1995)',
            'Waiting to Exhale (1995)',
            'Father of the Bride Part II (1995)',
            'Heat (1995)',
            'Sabrina (1995)',
            'Tom and Huck (1995)',
            'Sudden Death (1995)',
            'GoldenEye (1995)'
        ],
        'genres': [
            'Adventure|Animation|Children|Comedy|Fantasy',
            'Adventure|Children|Fantasy',
            'Comedy|Romance',
            'Comedy|Drama|Romance',
            'Comedy',
            'Action|Crime|Thriller',
            'Comedy|Romance',
            'Adventure|Children',
            'Action',
            'Action|Adventure|Thriller'
        ]
    }
    
    # Sample ratings data
    np.random.seed(42)
    ratings_data = []
    
    for user_id in range(1, 11):  # 10 users
        for movie_id in range(1, 11):  # 10 movies
            # Not all users rate all movies
            if np.random.random() > 0.3:  # 70% chance of rating
                rating = np.random.uniform(1, 5)
                rating = round(rating * 2) / 2  # Round to nearest 0.5
                timestamp = np.random.randint(1000000000, 1600000000)
                
                ratings_data.append({
                    'userId': user_id,
                    'movieId': movie_id,
                    'rating': rating,
                    'timestamp': timestamp
                })
    
    # Create DataFrames and save
    movies_df = pd.DataFrame(movies_data)
    ratings_df = pd.DataFrame(ratings_data)
    
    movies_df.to_csv(os.path.join(output_path, 'movies.csv'), index=False)
    ratings_df.to_csv(os.path.join(output_path, 'ratings.csv'), index=False)
    
    print(f"✅ Sample data created in {output_path}")
    print(f"   Movies: {len(movies_df)}")
    print(f"   Ratings: {len(ratings_df)}")


def main():
    """
    Main function to test utility functions
    """
    print("🧪 Testing Utility Functions...")
    
    # Test TMDB API (without API key)
    tmdb = TMDBAPI()
    print("✅ TMDB API initialized")
    
    # Test Movie Matcher
    titles = ["Toy Story (1995)", "Toy Story 2 (1999)", "Toy Story 3 (2010)"]
    best_match = MovieMatcher.find_best_match("toy story", titles)
    print(f"✅ Best match for 'toy story': {best_match}")
    
    # Test Rating Predictor
    confidence = RatingPredictor.calculate_confidence_score(4.2, 50, 200)
    print(f"✅ Confidence score: {confidence}")
    
    # Test Config Manager
    config = ConfigManager.get_default_config()
    print(f"✅ Default config loaded with {len(config)} sections")
    
    # Test Performance Monitor
    monitor = PerformanceMonitor()
    monitor.start_timer("test_operation")
    import time
    time.sleep(0.1)  # Simulate work
    duration = monitor.end_timer("test_operation")
    print(f"✅ Performance monitor: {duration:.3f}s")
    
    print("\n✅ All utility tests completed successfully!")


if __name__ == "__main__":
    main()
