"""
Dataset Download Script for Movie Recommendation System
Downloads the MovieLens dataset and prepares it for use
"""

import os
import sys
import urllib.request
import zipfile
import argparse
from pathlib import Path
import pandas as pd


def download_file(url: str, destination: str, description: str = "file") -> bool:
    """
    Download a file from URL with progress indication
    
    Args:
        url (str): URL to download from
        destination (str): Local file path to save
        description (str): Description for progress message
        
    Returns:
        bool: True if successful, False otherwise
    """
    try:
        print(f"📥 Downloading {description}...")
        
        def progress_hook(block_num, block_size, total_size):
            if total_size > 0:
                percent = min(100, (block_num * block_size * 100) // total_size)
                print(f"\r   Progress: {percent}%", end='', flush=True)
        
        urllib.request.urlretrieve(url, destination, progress_hook)
        print(f"\n✅ {description.capitalize()} downloaded successfully")
        return True
        
    except Exception as e:
        print(f"\n❌ Error downloading {description}: {e}")
        return False


def extract_zip(zip_path: str, extract_to: str) -> bool:
    """
    Extract ZIP file
    
    Args:
        zip_path (str): Path to ZIP file
        extract_to (str): Directory to extract to
        
    Returns:
        bool: True if successful, False otherwise
    """
    try:
        print(f"📦 Extracting {os.path.basename(zip_path)}...")
        
        with zipfile.ZipFile(zip_path, 'r') as zip_ref:
            zip_ref.extractall(extract_to)
            
        print(f"✅ Extracted to {extract_to}")
        return True
        
    except Exception as e:
        print(f"❌ Error extracting ZIP file: {e}")
        return False


def download_movielens_dataset(dataset_path: str = "dataset", size: str = "small") -> bool:
    """
    Download MovieLens dataset
    
    Args:
        dataset_path (str): Path to save dataset
        size (str): Dataset size ('small', 'full')
        
    Returns:
        bool: True if successful, False otherwise
    """
    # MovieLens dataset URLs
    datasets = {
        "small": {
            "url": "https://files.grouplens.org/datasets/movielens/ml-latest-small.zip",
            "filename": "ml-latest-small.zip",
            "description": "MovieLens Small Dataset (100k ratings)"
        },
        "full": {
            "url": "https://files.grouplens.org/datasets/movielens/ml-latest.zip",
            "filename": "ml-latest.zip",
            "description": "MovieLens Full Dataset (33M ratings)"
        }
    }
    
    if size not in datasets:
        print(f"❌ Invalid dataset size: {size}. Use 'small' or 'full'")
        return False
    
    dataset_info = datasets[size]
    
    # Create dataset directory
    os.makedirs(dataset_path, exist_ok=True)
    
    # Download dataset
    zip_path = os.path.join(dataset_path, dataset_info["filename"])
    
    if not download_file(dataset_info["url"], zip_path, dataset_info["description"]):
        return False
    
    # Extract dataset
    if not extract_zip(zip_path, dataset_path):
        return False
    
    # Move files to correct location
    extracted_folder = os.path.join(dataset_path, dataset_info["filename"].replace('.zip', ''))
    
    required_files = ['movies.csv', 'ratings.csv']
    
    for file_name in required_files:
        src_file = os.path.join(extracted_folder, file_name)
        dst_file = os.path.join(dataset_path, file_name)
        
        if os.path.exists(src_file):
            import shutil
            shutil.move(src_file, dst_file)
            print(f"📄 Moved {file_name} to dataset directory")
        else:
            print(f"⚠️ {file_name} not found in extracted files")
    
    # Clean up
    if os.path.exists(zip_path):
        os.remove(zip_path)
        print(f"🗑️ Removed ZIP file")
    
    if os.path.exists(extracted_folder):
        import shutil
        shutil.rmtree(extracted_folder)
        print(f"🗑️ Removed extracted folder")
    
    return True


def validate_dataset(dataset_path: str = "dataset") -> bool:
    """
    Validate that the dataset is properly downloaded and formatted
    
    Args:
        dataset_path (str): Path to dataset
        
    Returns:
        bool: True if valid, False otherwise
    """
    print("🔍 Validating dataset...")
    
    required_files = ['movies.csv', 'ratings.csv']
    
    for file_name in required_files:
        file_path = os.path.join(dataset_path, file_name)
        
        if not os.path.exists(file_path):
            print(f"❌ Missing required file: {file_name}")
            return False
        
        try:
            # Try to read the file
            df = pd.read_csv(file_path)
            
            if file_name == 'movies.csv':
                required_columns = ['movieId', 'title', 'genres']
                if not all(col in df.columns for col in required_columns):
                    print(f"❌ {file_name} missing required columns: {required_columns}")
                    return False
                print(f"   📊 {file_name}: {len(df)} movies")
                
            elif file_name == 'ratings.csv':
                required_columns = ['userId', 'movieId', 'rating', 'timestamp']
                if not all(col in df.columns for col in required_columns):
                    print(f"❌ {file_name} missing required columns: {required_columns}")
                    return False
                print(f"   📊 {file_name}: {len(df)} ratings")
                print(f"   👥 Users: {df['userId'].nunique()}")
                print(f"   ⭐ Rating range: {df['rating'].min()}-{df['rating'].max()}")
                
        except Exception as e:
            print(f"❌ Error reading {file_name}: {e}")
            return False
    
    print("✅ Dataset validation passed")
    return True


def create_sample_dataset(dataset_path: str = "dataset") -> bool:
    """
    Create a small sample dataset for testing
    
    Args:
        dataset_path (str): Path to save sample dataset
        
    Returns:
        bool: True if successful, False otherwise
    """
    print("🧪 Creating sample dataset...")
    
    try:
        # Sample movies
        movies_data = {
            'movieId': list(range(1, 21)),
            'title': [
                'Toy Story (1995)', 'Jumanji (1995)', 'Grumpier Old Men (1995)',
                'Waiting to Exhale (1995)', 'Father of the Bride Part II (1995)',
                'Heat (1995)', 'Sabrina (1995)', 'Tom and Huck (1995)',
                'Sudden Death (1995)', 'GoldenEye (1995)', 'The American President (1995)',
                'Dracula: Dead and Loving It (1995)', 'Balto (1995)', 'Nixon (1995)',
                'Cutthroat Island (1995)', 'Casino (1995)', 'Sense and Sensibility (1995)',
                'Four Rooms (1995)', 'Ace Ventura: When Nature Calls (1995)', 'Money Train (1995)'
            ],
            'genres': [
                'Adventure|Animation|Children|Comedy|Fantasy',
                'Adventure|Children|Fantasy', 'Comedy|Romance',
                'Comedy|Drama|Romance', 'Comedy', 'Action|Crime|Thriller',
                'Comedy|Romance', 'Adventure|Children', 'Action',
                'Action|Adventure|Thriller', 'Comedy|Drama|Romance',
                'Comedy|Horror', 'Adventure|Animation|Children',
                'Drama', 'Action|Adventure|Romance', 'Crime|Drama',
                'Drama|Romance', 'Comedy|Drama', 'Comedy',
                'Action|Comedy|Crime|Drama|Thriller'
            ]
        }
        
        # Sample ratings
        import numpy as np
        np.random.seed(42)
        
        ratings_data = []
        for user_id in range(1, 51):  # 50 users
            for movie_id in range(1, 21):  # 20 movies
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
        
        # Create DataFrames
        movies_df = pd.DataFrame(movies_data)
        ratings_df = pd.DataFrame(ratings_data)
        
        # Save to CSV
        movies_df.to_csv(os.path.join(dataset_path, 'movies.csv'), index=False)
        ratings_df.to_csv(os.path.join(dataset_path, 'ratings.csv'), index=False)
        
        print(f"   📊 Created sample dataset:")
        print(f"      Movies: {len(movies_df)}")
        print(f"      Ratings: {len(ratings_df)}")
        print(f"      Users: {ratings_df['userId'].nunique()}")
        
        return True
        
    except Exception as e:
        print(f"❌ Error creating sample dataset: {e}")
        return False


def main():
    """
    Main function
    """
    parser = argparse.ArgumentParser(description="Download MovieLens Dataset")
    parser.add_argument("--path", default="dataset", help="Path to save dataset")
    parser.add_argument("--size", choices=["small", "full"], default="small", 
                       help="Dataset size to download")
    parser.add_argument("--sample", action="store_true", 
                       help="Create sample dataset instead of downloading")
    parser.add_argument("--validate-only", action="store_true", 
                       help="Only validate existing dataset")
    
    args = parser.parse_args()
    
    print("🎬 MovieLens Dataset Downloader")
    print("=" * 50)
    
    # Create dataset directory
    os.makedirs(args.path, exist_ok=True)
    
    success = False
    
    if args.validate_only:
        success = validate_dataset(args.path)
    elif args.sample:
        success = create_sample_dataset(args.path)
        if success:
            validate_dataset(args.path)
    else:
        # Download dataset
        success = download_movielens_dataset(args.path, args.size)
        
        if success:
            # Validate downloaded dataset
            success = validate_dataset(args.path)
    
    if success:
        print("\n🎉 Dataset setup completed successfully!")
        print("\n📋 Next steps:")
        print("   1. Train the models: python train_models.py")
        print("   2. Run the app: streamlit run app/app.py")
    else:
        print("\n❌ Dataset setup failed. Please check the error messages above.")
        print("\n💡 Alternative: Create a sample dataset with --sample flag")


if __name__ == "__main__":
    main()
