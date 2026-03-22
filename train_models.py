"""
Model Training Script for Movie Recommendation System
Trains all recommendation models and saves them for later use
"""

import os
import sys
import argparse
from datetime import datetime

# Add src directory to path
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

from src.data_loader import DataLoader
from src.preprocessing import DataPreprocessor
from src.content_based import ContentBasedRecommender
from src.collaborative_filtering_simple import CollaborativeFilteringRecommender
from src.hybrid_recommender import HybridRecommender
from src.utils import PerformanceMonitor, ConfigManager


def train_content_based_model(data_path: str = "dataset", models_path: str = "models"):
    """
    Train the content-based recommendation model
    
    Args:
        data_path (str): Path to dataset
        models_path (str): Path to save models
    """
    print("\n🎬 Training Content-Based Model...")
    monitor = PerformanceMonitor()
    monitor.start_timer("content_based_training")
    
    try:
        # Initialize and train content-based recommender
        recommender = ContentBasedRecommender(data_path)
        recommender.load_data()
        recommender.preprocess_text_features()
        recommender.calculate_cosine_similarity()
        
        # Save model
        model_path = os.path.join(models_path, "content_based_model.pkl")
        recommender.save_model(model_path)
        
        # Get model info
        info = recommender.get_model_info()
        print(f"   📊 Model info: {info}")
        
        duration = monitor.end_timer("content_based_training")
        print(f"✅ Content-based model trained in {duration:.2f}s")
        
        return True
        
    except Exception as e:
        print(f"❌ Error training content-based model: {e}")
        return False


def train_collaborative_filtering_models(data_path: str = "dataset", models_path: str = "models"):
    """
    Train collaborative filtering models
    
    Args:
        data_path (str): Path to dataset
        models_path (str): Path to save models
    """
    print("\n👥 Training Collaborative Filtering Models...")
    monitor = PerformanceMonitor()
    monitor.start_timer("collaborative_training")
    
    try:
        # Initialize and train collaborative filtering recommender
        recommender = CollaborativeFilteringRecommender(data_path)
        recommender.load_data()
        recommender.create_user_item_matrix()
        
        # Train SVD model
        n_components = min(50, len(recommender.user_item_matrix.columns) - 1)
        recommender.train_svd_model(n_components=n_components)
        
        # Train similarity models
        recommender.calculate_user_similarity()
        recommender.calculate_item_similarity()
        
        # Evaluate models
        print("   📈 Evaluating models...")
        evaluation_results = recommender.evaluate_models()
        
        # Print evaluation results
        for model_name, metrics in evaluation_results.items():
            print(f"   {model_name}: RMSE={metrics['RMSE_mean']:.4f}, MAE={metrics['MAE_mean']:.4f}")
        
        # Save models
        model_path = os.path.join(models_path, "collaborative_filtering_model.pkl")
        recommender.save_model(model_path)
        
        # Get model info
        info = recommender.get_model_info()
        print(f"   📊 Model info: {info}")
        
        duration = monitor.end_timer("collaborative_training")
        print(f"✅ Collaborative filtering models trained in {duration:.2f}s")
        
        return True
        
    except Exception as e:
        print(f"❌ Error training collaborative filtering models: {e}")
        return False


def train_hybrid_model(data_path: str = "dataset", models_path: str = "models"):
    """
    Train the hybrid recommendation model
    
    Args:
        data_path (str): Path to dataset
        models_path (str): Path to save models
    """
    print("\n🔄 Training Hybrid Model...")
    monitor = PerformanceMonitor()
    monitor.start_timer("hybrid_training")
    
    try:
        # Initialize hybrid recommender
        hybrid = HybridRecommender(data_path)
        
        # Train component models
        hybrid.train_models()
        
        # Build user profiles
        hybrid.build_user_profiles()
        
        # Save hybrid model
        model_path = os.path.join(models_path, "hybrid_recommender.pkl")
        hybrid.save_model(model_path)
        
        # Get model info
        info = hybrid.get_model_info()
        print(f"   📊 Model info: {info}")
        
        duration = monitor.end_timer("hybrid_training")
        print(f"✅ Hybrid model trained in {duration:.2f}s")
        
        return True
        
    except Exception as e:
        print(f"❌ Error training hybrid model: {e}")
        return False


def test_models(data_path: str = "dataset", models_path: str = "models"):
    """
    Test trained models with sample inputs
    
    Args:
        data_path (str): Path to dataset
        models_path (str): Path to saved models
    """
    print("\n🧪 Testing Trained Models...")
    
    try:
        # Test content-based model
        print("   🎬 Testing content-based recommendations...")
        cb_recommender = ContentBasedRecommender(data_path)
        cb_model_path = os.path.join(models_path, "content_based_model.pkl")
        
        if os.path.exists(cb_model_path):
            cb_recommender.load_model(cb_model_path)
            recommendations = cb_recommender.get_recommendations("Toy Story (1995)", 3)
            print(f"      Found {len(recommendations)} recommendations")
            for i, rec in enumerate(recommendations[:2], 1):
                print(f"      {i}. {rec['title']} (Score: {rec['similarity_score']:.3f})")
        
        # Test collaborative filtering model
        print("   👥 Testing collaborative filtering recommendations...")
        cf_recommender = CollaborativeFilteringRecommender(data_path)
        cf_model_path = os.path.join(models_path, "collaborative_filtering_model.pkl")
        
        if os.path.exists(cf_model_path):
            cf_recommender.load_model(cf_model_path)
            recommendations = cf_recommender.get_user_recommendations(1, 3, 'SVD')
            print(f"      Found {len(recommendations)} recommendations")
            for i, rec in enumerate(recommendations[:2], 1):
                print(f"      {i}. {rec['title']} (Predicted: {rec['predicted_rating']})")
        
        # Test hybrid model
        print("   🔄 Testing hybrid recommendations...")
        hybrid = HybridRecommender(data_path)
        hybrid_model_path = os.path.join(models_path, "hybrid_recommender.pkl")
        
        if os.path.exists(hybrid_model_path):
            hybrid.load_all_models()
            hybrid.load_model(hybrid_model_path)
            recommendations = hybrid.get_hybrid_recommendations(1, "Toy Story (1995)", 3)
            print(f"      Found {len(recommendations)} recommendations")
            for i, rec in enumerate(recommendations[:2], 1):
                print(f"      {i}. {rec['title']} (Score: {rec['hybrid_score']:.3f})")
        
        print("✅ Model testing completed successfully")
        return True
        
    except Exception as e:
        print(f"❌ Error testing models: {e}")
        return False


def main():
    """
    Main training function
    """
    parser = argparse.ArgumentParser(description="Train Movie Recommendation Models")
    parser.add_argument("--data-path", default="dataset", help="Path to dataset directory")
    parser.add_argument("--models-path", default="models", help="Path to save models")
    parser.add_argument("--skip-content", action="store_true", help="Skip content-based model training")
    parser.add_argument("--skip-collaborative", action="store_true", help="Skip collaborative filtering training")
    parser.add_argument("--skip-hybrid", action="store_true", help="Skip hybrid model training")
    parser.add_argument("--test-only", action="store_true", help="Only test existing models")
    parser.add_argument("--config", help="Path to configuration file")
    
    args = parser.parse_args()
    
    # Load configuration if provided
    config = {}
    if args.config:
        config = ConfigManager.load_config(args.config)
        print(f"📋 Loaded configuration from {args.config}")
    
    # Create directories
    os.makedirs(args.models_path, exist_ok=True)
    
    print("🚀 Starting Movie Recommendation Model Training")
    print(f"📁 Data path: {args.data_path}")
    print(f"💾 Models path: {args.models_path}")
    print(f"⏰ Started at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    
    # Initialize performance monitor
    total_monitor = PerformanceMonitor()
    total_monitor.start_timer("total_training")
    
    success_count = 0
    total_models = 3
    
    # Test only mode
    if args.test_only:
        test_models(args.data_path, args.models_path)
        return
    
    # Train content-based model
    if not args.skip_content:
        if train_content_based_model(args.data_path, args.models_path):
            success_count += 1
    else:
        print("⏭️ Skipping content-based model training")
        total_models -= 1
    
    # Train collaborative filtering models
    if not args.skip_collaborative:
        if train_collaborative_filtering_models(args.data_path, args.models_path):
            success_count += 1
    else:
        print("⏭️ Skipping collaborative filtering training")
        total_models -= 1
    
    # Train hybrid model
    if not args.skip_hybrid:
        if train_hybrid_model(args.data_path, args.models_path):
            success_count += 1
    else:
        print("⏭️ Skipping hybrid model training")
        total_models -= 1
    
    # Test models
    if success_count > 0:
        test_models(args.data_path, args.models_path)
    
    # Final report
    total_duration = total_monitor.end_timer("total_training")
    
    print(f"\n🎉 Training completed!")
    print(f"✅ Successfully trained: {success_count}/{total_models} models")
    print(f"⏱️ Total time: {total_duration:.2f}s")
    print(f"📅 Finished at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    
    if success_count == total_models:
        print("🌟 All models trained successfully!")
        print("\n📋 Next steps:")
        print("   1. Run the Streamlit app: streamlit run app/app.py")
        print("   2. Open your browser to http://localhost:8501")
        print("   3. Start exploring movie recommendations!")
    else:
        print("⚠️ Some models failed to train. Check the error messages above.")


if __name__ == "__main__":
    main()
