"""
CineMatch - Movie Recommendation System
A complete Streamlit application with content-based, collaborative filtering, and hybrid recommendations
"""

import streamlit as st
import pandas as pd
import numpy as np
import os
import sys
from PIL import Image
import requests
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime
import io
import base64
import warnings
warnings.filterwarnings('ignore')

# Add src directory to path
src_path = os.path.join(os.path.dirname(__file__), '..', 'src')
if src_path not in sys.path:
    sys.path.insert(0, src_path)

try:
    from data_loader import DataLoader
    from content_based import ContentBasedRecommender
    from collaborative_filtering_simple import CollaborativeFilteringRecommender
    from hybrid_recommender import HybridRecommender
    from utils import TMDBAPI, DataVisualizer, MovieMatcher, RatingPredictor, PerformanceMonitor
    MODULES_AVAILABLE = True
except ImportError as e:
    print(f"Warning: Could not import modules: {e}")
    MODULES_AVAILABLE = False

# Helper functions
def get_image_as_base64(image):
    """Convert PIL Image to base64 string"""
    buffered = io.BytesIO()
    image.save(buffered, format="JPEG")
    img_str = base64.b64encode(buffered.getvalue()).decode()
    return img_str

# Page configuration
st.set_page_config(
    page_title="CineMatch - Movie Recommendation System",
    page_icon="🎬",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
def load_custom_css():
    """Load custom CSS for styling"""
    css = """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Poppins:wght@300;400;500;600;700&display=swap');
    
    * {
        font-family: 'Poppins', sans-serif;
    }
    
    /* Dark theme background */
    .stApp {
        background: linear-gradient(135deg, #0f0f1a 0%, #1a1a2e 100%);
    }
    
    /* Navigation bar styling */
    .nav-container {
        background: #1a1a2e;
        padding: 1rem;
        border-radius: 10px;
        margin-bottom: 2rem;
        box-shadow: 0 4px 6px rgba(0, 0, 0, 0.3);
    }
    
    .nav-button {
        background: #e50914;
        color: white;
        border: none;
        padding: 0.5rem 1.5rem;
        border-radius: 25px;
        font-weight: 600;
        cursor: pointer;
        transition: all 0.3s ease;
        margin: 0 0.5rem;
    }
    
    .nav-button:hover {
        background: #f40612;
        transform: translateY(-2px);
        box-shadow: 0 4px 8px rgba(229, 9, 20, 0.4);
    }
    
    .nav-button.active {
        background: #ff0a16;
        box-shadow: 0 0 20px rgba(229, 9, 20, 0.6);
    }
    
    /* Movie card styling */
    .movie-card {
        background: #2a2a3e;
        border-radius: 15px;
        padding: 1rem;
        margin: 0.5rem;
        box-shadow: 0 4px 6px rgba(0, 0, 0, 0.3);
        transition: all 0.3s ease;
        border: 1px solid #3a3a4e;
    }
    
    .movie-card:hover {
        transform: translateY(-5px);
        box-shadow: 0 8px 15px rgba(0, 0, 0, 0.5);
        border-color: #e50914;
    }
    
    .movie-title {
        color: #ffffff;
        font-weight: 600;
        font-size: 0.9rem;
        margin-bottom: 0.5rem;
    }
    
    .movie-genres {
        color: #b0b0c0;
        font-size: 0.8rem;
        margin-bottom: 0.5rem;
    }
    
    .movie-rating {
        color: #ffd700;
        font-size: 0.9rem;
        font-weight: 500;
    }
    
    /* Metric card styling */
    .metric-card {
        background: linear-gradient(135deg, #2a2a3e 0%, #3a3a4e 100%);
        border-radius: 15px;
        padding: 1.5rem;
        text-align: center;
        box-shadow: 0 4px 6px rgba(0, 0, 0, 0.3);
        border: 1px solid #4a4a5e;
    }
    
    .metric-value {
        font-size: 2rem;
        font-weight: 700;
        color: #e50914;
        margin-bottom: 0.5rem;
    }
    
    .metric-label {
        color: #b0b0c0;
        font-size: 0.9rem;
        font-weight: 500;
    }
    
    /* Hero section */
    .hero-container {
        position: relative;
        margin-bottom: 2rem;
        border-radius: 15px;
        overflow: hidden;
        box-shadow: 0 8px 15px rgba(0, 0, 0, 0.5);
    }
    
    .hero-overlay {
        position: absolute;
        top: 0;
        left: 0;
        right: 0;
        bottom: 0;
        background: linear-gradient(135deg, rgba(15, 15, 26, 0.8) 0%, rgba(26, 26, 46, 0.6) 100%);
        display: flex;
        flex-direction: column;
        justify-content: center;
        align-items: center;
        color: white;
        text-align: center;
    }
    
    .hero-title {
        font-size: 4rem;
        font-weight: 700;
        margin-bottom: 1rem;
        text-shadow: 2px 2px 4px rgba(0, 0, 0, 0.8);
    }
    
    .hero-subtitle {
        font-size: 1.2rem;
        font-weight: 400;
        max-width: 600px;
        line-height: 1.6;
    }
    
    /* Footer styling */
    .footer {
        background: #1a1a2e;
        color: white;
        padding: 2rem 0;
        margin-top: 3rem;
        border-top: 1px solid #3a3a4e;
    }
    
    /* Search bar styling */
    .search-container {
        max-width: 600px;
        margin: 2rem auto;
    }
    
    .stTextInput > div > div > input {
        background: #2a2a3e;
        border: 2px solid #3a3a4e;
        border-radius: 25px;
        padding: 0.75rem 1.5rem;
        color: white;
        font-size: 1rem;
    }
    
    .stTextInput > div > div > input:focus {
        border-color: #e50914;
        box-shadow: 0 0 10px rgba(229, 9, 20, 0.3);
    }
    
    /* Button styling */
    .stButton > button {
        background: #e50914;
        color: white;
        border: none;
        border-radius: 25px;
        padding: 0.75rem 2rem;
        font-weight: 600;
        transition: all 0.3s ease;
    }
    
    .stButton > button:hover {
        background: #f40612;
        transform: translateY(-2px);
        box-shadow: 0 4px 8px rgba(229, 9, 20, 0.4);
    }
    
    /* Selectbox styling */
    .stSelectbox > div > div > select {
        background: #2a2a3e;
        border: 2px solid #3a3a4e;
        border-radius: 10px;
        color: white;
    }
    
    /* Expander styling */
    .streamlit-expanderHeader {
        background: #2a2a3e;
        border-radius: 10px;
        color: white;
    }
    
    /* Chart styling */
    .chart-container {
        background: #2a2a3e;
        border-radius: 15px;
        padding: 1rem;
        margin: 1rem 0;
        box-shadow: 0 4px 6px rgba(0, 0, 0, 0.3);
    }
    
    /* Loading spinner */
    .spinner {
        border: 3px solid #3a3a4e;
        border-top: 3px solid #e50914;
        border-radius: 50%;
        width: 40px;
        height: 40px;
        animation: spin 1s linear infinite;
        margin: 2rem auto;
    }
    
    @keyframes spin {
        0% { transform: rotate(0deg); }
        100% { transform: rotate(360deg); }
    }
    
    /* Success message */
    .success-message {
        background: linear-gradient(135deg, #28a745 0%, #20c997 100%);
        color: white;
        padding: 1rem;
        border-radius: 10px;
        margin: 1rem 0;
        text-align: center;
        font-weight: 500;
    }
    
    /* Error message */
    .error-message {
        background: linear-gradient(135deg, #dc3545 0%, #c82333 100%);
        color: white;
        padding: 1rem;
        border-radius: 10px;
        margin: 1rem 0;
        text-align: center;
        font-weight: 500;
    }
    
    /* Info message */
    .info-message {
        background: linear-gradient(135deg, #17a2b8 0%, #138496 100%);
        color: white;
        padding: 1rem;
        border-radius: 10px;
        margin: 1rem 0;
        text-align: center;
        font-weight: 500;
    }
    </style>
    """
    st.markdown(css, unsafe_allow_html=True)

# Initialize session state
def init_session_state():
    """Initialize session state variables"""
    if 'current_page' not in st.session_state:
        st.session_state.current_page = 'Home'
    if 'searched_movie' not in st.session_state:
        st.session_state.searched_movie = ''
    if 'models_loaded' not in st.session_state:
        st.session_state.models_loaded = False
    if 'data_loaded' not in st.session_state:
        st.session_state.data_loaded = False
    if 'tmdb_api' not in st.session_state:
        if MODULES_AVAILABLE:
            st.session_state.tmdb_api = TMDBAPI()
        else:
            st.session_state.tmdb_api = None

# Simple data loader fallback
@st.cache_data
def load_simple_data():
    """Load simple data when modules aren't available"""
    try:
        # Try to load from dataset
        movies_path = os.path.join(os.path.dirname(__file__), '..', 'dataset', 'movies.csv')
        ratings_path = os.path.join(os.path.dirname(__file__), '..', 'dataset', 'ratings.csv')
        
        if os.path.exists(movies_path) and os.path.exists(ratings_path):
            movies_df = pd.read_csv(movies_path)
            ratings_df = pd.read_csv(ratings_path)
        else:
            # Create sample data
            st.warning("Using sample data. Run download_dataset.py to get the full dataset.")
            movies_df = pd.DataFrame({
                'movieId': range(1, 21),
                'title': [f'Movie {i} ({2000+i})' for i in range(1, 21)],
                'genres': ['Action|Adventure', 'Comedy|Romance', 'Drama|Thriller'] * 6 + ['Animation|Children', 'Sci-Fi|Fantasy'] * 2
            })
            
            ratings_df = pd.DataFrame({
                'userId': np.random.randint(1, 51, 1000),
                'movieId': np.random.randint(1, 21, 1000),
                'rating': np.random.uniform(1, 5, 1000).round(1),
                'timestamp': np.random.randint(1000000000, 1600000000, 1000)
            })
        
        return movies_df, ratings_df
    except Exception as e:
        st.error(f"Error loading data: {e}")
        return None, None

# Load data and models
@st.cache_resource
def load_data_and_models():
    """Load data and models with caching"""
    if not MODULES_AVAILABLE:
        st.warning("⚠️ Advanced modules not available. Using simplified mode.")
        movies_df, ratings_df = load_simple_data()
        if movies_df is not None and ratings_df is not None:
            return {
                'movies_df': movies_df,
                'ratings_df': ratings_df,
                'models_loaded': False,
                'simplified_mode': True
            }
        return None
        
    try:
        # Load data
        data_loader = DataLoader(os.path.join(os.path.dirname(__file__), '..', 'dataset'))
        movies_df, ratings_df = data_loader.load_datasets()
        merged_df = data_loader.merge_datasets()
        
        # Initialize recommenders
        content_recommender = ContentBasedRecommender(os.path.join(os.path.dirname(__file__), '..', 'dataset'))
        collaborative_recommender = CollaborativeFilteringRecommender(os.path.join(os.path.dirname(__file__), '..', 'dataset'))
        hybrid_recommender = HybridRecommender(os.path.join(os.path.dirname(__file__), '..', 'dataset'))
        
        # Try to load pre-trained models
        try:
            content_recommender.load_model(os.path.join(os.path.dirname(__file__), '..', 'models/content_based_model.pkl'))
            collaborative_recommender.load_model(os.path.join(os.path.dirname(__file__), '..', 'models/collaborative_filtering_model.pkl'))
            hybrid_recommender.load_all_models()
            hybrid_recommender.load_model(os.path.join(os.path.dirname(__file__), '..', 'models/hybrid_recommender.pkl'))
            models_loaded = True
        except:
            models_loaded = False
        
        return {
            'movies_df': movies_df,
            'ratings_df': ratings_df,
            'merged_df': merged_df,
            'data_loader': data_loader,
            'content_recommender': content_recommender,
            'collaborative_recommender': collaborative_recommender,
            'hybrid_recommender': hybrid_recommender,
            'models_loaded': models_loaded
        }
    except Exception as e:
        st.error(f"Error loading data: {e}")
        return None

# Navigation
def render_navigation():
    """Render navigation bar"""
    nav_container = st.container()
    
    with nav_container:
        cols = st.columns([1, 1, 1, 1, 2])
        
        with cols[0]:
            if st.button("🏠 Home", key="nav_home", 
                        help="Return to home page"):
                st.session_state.current_page = 'Home'
        
        with cols[1]:
            if st.button("🎬 Recommendations", key="nav_recs",
                        help="Get movie recommendations"):
                st.session_state.current_page = 'Recommendations'
        
        with cols[2]:
            if st.button("📊 Analysis", key="nav_analysis",
                        help="View data analysis"):
                st.session_state.current_page = 'Analysis'
        
        with cols[3]:
            if st.button("❓ Help", key="nav_help",
                        help="Get help and documentation"):
                st.session_state.current_page = 'Help'

# Footer
def render_footer():
    """Render footer"""
    st.markdown("""
    <div class="footer">
        <div style="display: flex; justify-content: space-between; align-items: center; max-width: 1200px; margin: 0 auto;">
            <div>© 2025 CineMatch. All rights reserved.</div>
            <div>
                <a href="#" style="color: #e50914; text-decoration: none; margin: 0 10px;">Privacy Policy</a>
                <a href="#" style="color: #e50914; text-decoration: none; margin: 0 10px;">Terms of Service</a>
                <a href="#" style="color: #e50914; text-decoration: none; margin: 0 10px;">Contact</a>
            </div>
            <div>Built with ❤️ using Streamlit & MovieLens</div>
        </div>
    </div>
    """, unsafe_allow_html=True)

# Home page
def render_home_page(data):
    """Render home page"""
    # Hero section with overlay
    try:
        hero_image_path = os.path.join(os.path.dirname(__file__), 'assets', 'CineMatch.jpg')
        hero_image = Image.open(hero_image_path)
        
        # Create overlay with title and description
        st.markdown("""
        <div class="hero-container" style="position: relative; margin-bottom: 2rem;">
            <img src="data:image/jpeg;base64,{}" style="width: 100%; height: auto; opacity: 0.7; border-radius: 10px;">
            <div class="hero-overlay" style="position: absolute; top: 50%; left: 50%; transform: translate(-50%, -50%); text-align: center; color: white; text-shadow: 2px 2px 4px rgba(0,0,0,0.8); width: 100%; padding: 0 2rem;">
                <div class="hero-title" style="font-size: 3rem; font-weight: bold; margin-bottom: 1rem;">🎬 CineMatch</div>
                <div class="hero-subtitle" style="font-size: 1.2rem; max-width: 800px; margin: 0 auto;">Your Intelligent Movie Recommendation Engine — Discover films tailored just for you.</div>
            </div>
        </div>
        """.format(get_image_as_base64(hero_image)), unsafe_allow_html=True)
    except Exception as e:
        # Fallback hero section if image not found
        st.markdown("""
        <div class="hero-container" style="height: 400px; background: linear-gradient(135deg, #e50914 0%, #b70710 100%); display: flex; align-items: center; justify-content: center; margin-bottom: 2rem; border-radius: 10px;">
            <div class="hero-overlay" style="text-align: center; color: white; text-shadow: 2px 2px 4px rgba(0,0,0,0.8);">
                <div class="hero-title" style="font-size: 3rem; font-weight: bold; margin-bottom: 1rem;">🎬 CineMatch</div>
                <div class="hero-subtitle" style="font-size: 1.2rem; max-width: 800px; margin: 0 auto;">Your Intelligent Movie Recommendation Engine — Discover films tailored just for you.</div>
            </div>
        </div>
        """, unsafe_allow_html=True)
    
    # Search section
    st.markdown('<div class="search-container">', unsafe_allow_html=True)
    
    col1, col2, col3 = st.columns([1, 2, 1])
    with col2:
        search_query = st.text_input(
            "🔍 Search a movie to find similar ones...",
            value=st.session_state.searched_movie,
            key="home_search"
        )
        
        if st.button("🔍 Search", key="home_search_btn", use_container_width=True):
            if search_query:
                st.session_state.searched_movie = search_query
                st.session_state.current_page = 'Recommendations'
                st.rerun()
            else:
                st.warning("Please enter a movie name to search.")
    
    st.markdown('</div>', unsafe_allow_html=True)
    
    # Metrics section
    st.markdown("### 📊 Dataset Statistics")
    
    if data:
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.markdown("""
            <div class="metric-card">
                <div class="metric-value">{}</div>
                <div class="metric-label">🎬 Total Movies</div>
            </div>
            """.format(len(data['movies_df'])), unsafe_allow_html=True)
        
        with col2:
            st.markdown("""
            <div class="metric-card">
                <div class="metric-value">{}</div>
                <div class="metric-label">⭐ Total Ratings</div>
            </div>
            """.format(len(data['ratings_df'])), unsafe_allow_html=True)
        
        with col3:
            st.markdown("""
            <div class="metric-card">
                <div class="metric-value">{}</div>
                <div class="metric-label">👥 Total Users</div>
            </div>
            """.format(data['ratings_df']['userId'].nunique()), unsafe_allow_html=True)
    
    # Popular movies section
    st.markdown("### 🔥 Trending Movies")
    
    if data:
        popular_movies = data['data_loader'].get_popular_movies(min_ratings=50, top_n=6)
        
        cols = st.columns(3)
        for i, (_, movie) in enumerate(popular_movies.iterrows()):
            with cols[i % 3]:
                st.markdown(f"""
                <div class="movie-card">
                    <div class="movie-title">{movie['title']}</div>
                    <div class="movie-genres">{movie['title'].split('(')[0].strip()}</div>
                    <div class="movie-rating">⭐ {movie['avg_rating']}/5 ({movie['rating_count']} ratings)</div>
                </div>
                """, unsafe_allow_html=True)

# Recommendations page
def render_recommendations_page(data):
    """Render recommendations page"""
    st.markdown("## 🎬 Movie Recommendations")
    
    if not data:
        st.error("Data not loaded. Please check your dataset.")
        return
    
    # Movie selection
    movie_list = data['movies_df']['title'].tolist()
    selected_movie = st.selectbox(
        "Select a movie:",
        options=movie_list,
        index=0,
        key="movie_selector"
    )
    
    # Recommendation type
    rec_type = st.selectbox(
        "Recommendation Type:",
        options=["Content Based", "Collaborative Filtering", "Hybrid"],
        key="rec_type_selector"
    )
    
    # Get recommendations button
    if st.button("🎯 Get Recommendations", key="get_recs_btn", use_container_width=True):
        with st.spinner("Generating recommendations..."):
            try:
                recommendations = []
                
                if rec_type == "Content Based":
                    if data['models_loaded']:
                        recommendations = data['content_recommender'].get_recommendations(selected_movie, 10)
                    else:
                        st.error("Content-based model not loaded. Please train models first.")
                        return
                
                elif rec_type == "Collaborative Filtering":
                    if data['models_loaded']:
                        # Use a sample user ID (in real app, this would be the logged-in user)
                        recommendations = data['collaborative_recommender'].get_user_recommendations(1, 10, 'SVD')
                    else:
                        st.error("Collaborative filtering model not loaded. Please train models first.")
                        return
                
                elif rec_type == "Hybrid":
                    if data['models_loaded']:
                        recommendations = data['hybrid_recommender'].get_hybrid_recommendations(1, selected_movie, 10)
                    else:
                        st.error("Hybrid model not loaded. Please train models first.")
                        return
                
                # Display recommendations
                if recommendations:
                    st.markdown("### 🎯 Recommended Movies")
                    
                    cols = st.columns(5)
                    for i, rec in enumerate(recommendations):
                        with cols[i % 5]:
                            # Try to get movie poster
                            poster_url = st.session_state.tmdb_api.get_movie_poster_url(rec['title'])
                            
                            if poster_url:
                                try:
                                    response = requests.get(poster_url)
                                    img = Image.open(io.BytesIO(response.content))
                                    st.image(img, use_column_width=True)
                                except:
                                    st.markdown("🎬", unsafe_allow_html=True)
                            else:
                                st.markdown("🎬", unsafe_allow_html=True)
                            
                            st.markdown(f"""
                            <div class="movie-card">
                                <div class="movie-title">{rec['title']}</div>
                                <div class="movie-genres">{rec.get('genres', 'N/A')}</div>
                                <div class="movie-rating">
                                    {'⭐ ' + str(rec.get('predicted_rating', rec.get('similarity_score', 'N/A'))) if 'predicted_rating' in rec else '🎯 ' + str(rec.get('similarity_score', 'N/A'))}
                                </div>
                            </div>
                            """, unsafe_allow_html=True)
                
            except Exception as e:
                st.error(f"Error generating recommendations: {e}")
    
    # User rating input section
    st.markdown("### ⭐ Rate a Movie")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        rating_movie = st.selectbox("Select movie to rate:", options=movie_list, key="rating_movie_selector")
    
    with col2:
        rating_value = st.slider("Your rating:", min_value=1, max_value=5, value=3, step=1, key="rating_slider")
    
    with col3:
        if st.button("📝 Submit Rating", key="submit_rating_btn"):
            st.success(f"Thank you for rating {rating_movie} {rating_value} stars!")
    
    # You may also like section
    st.markdown("### 💡 You May Also Like")
    
    if data:
        # Get random popular movies
        popular_movies = data['data_loader'].get_popular_movies(min_ratings=30, top_n=6)
        
        cols = st.columns(3)
        for i, (_, movie) in enumerate(popular_movies.iterrows()):
            with cols[i % 3]:
                st.markdown(f"""
                <div class="movie-card">
                    <div class="movie-title">{movie['title']}</div>
                    <div class="movie-genres">{movie['title'].split('(')[0].strip()}</div>
                    <div class="movie-rating">⭐ {movie['avg_rating']}/5</div>
                </div>
                """, unsafe_allow_html=True)

# Analysis page
def render_analysis_page(data):
    """Render analysis page"""
    st.markdown("## 📊 Data Analysis & Insights")
    
    if not data:
        st.error("Data not loaded. Please check your dataset.")
        return
    
    # Model evaluation metrics
    if data['models_loaded']:
        st.markdown("### 📈 Model Performance")
        
        try:
            cf_metrics = data['collaborative_recommender'].model_metrics
            if cf_metrics:
                cols = st.columns(2)
                
                with cols[0]:
                    if 'SVD' in cf_metrics:
                        st.markdown(f"""
                        <div class="metric-card">
                            <div class="metric-value">{cf_metrics['SVD']['RMSE']:.4f}</div>
                            <div class="metric-label">SVD RMSE</div>
                        </div>
                        """, unsafe_allow_html=True)
                
                with cols[1]:
                    if 'SVD' in cf_metrics:
                        st.markdown(f"""
                        <div class="metric-card">
                            <div class="metric-value">{cf_metrics['SVD']['MAE']:.4f}</div>
                            <div class="metric-label">SVD MAE</div>
                        </div>
                        """, unsafe_allow_html=True)
        except:
            pass
    
    # Visualizations
    visualizer = DataVisualizer()
    
    # Rating distribution
    st.markdown("### 📊 Rating Distribution")
    rating_dist = visualizer.create_rating_distribution(data['ratings_df'])
    
    fig = go.Figure(data=[
        go.Bar(x=rating_dist['ratings'], y=rating_dist['counts'],
               marker_color='#e50914')
    ])
    
    fig.update_layout(
        title="Distribution of Movie Ratings",
        xaxis_title="Rating",
        yaxis_title="Number of Ratings",
        plot_bgcolor='#2a2a3e',
        paper_bgcolor='#2a2a3e',
        font=dict(color='white')
    )
    
    st.plotly_chart(fig, use_container_width=True)
    
    # Genre distribution
    st.markdown("### 🎭 Genre Popularity")
    genre_dist = visualizer.create_genre_distribution(data['movies_df'])
    
    fig = go.Figure(data=[
        go.Bar(x=genre_dist['genres'], y=genre_dist['counts'],
               marker_color='#e50914')
    ])
    
    fig.update_layout(
        title="Number of Movies per Genre",
        xaxis_title="Genre",
        yaxis_title="Number of Movies",
        plot_bgcolor='#2a2a3e',
        paper_bgcolor='#2a2a3e',
        font=dict(color='white')
    )
    
    st.plotly_chart(fig, use_container_width=True)
    
    # Top rated movies
    st.markdown("### 🏆 Top Rated Movies")
    top_movies = visualizer.create_top_movies_chart(data['ratings_df'], data['movies_df'])
    
    fig = go.Figure(data=[
        go.Bar(y=top_movies['titles'], x=top_movies['avg_ratings'],
               orientation='h', marker_color='#e50914')
    ])
    
    fig.update_layout(
        title="Top Rated Movies (Minimum 50 Ratings)",
        yaxis_title="Movie",
        xaxis_title="Average Rating",
        plot_bgcolor='#2a2a3e',
        paper_bgcolor='#2a2a3e',
        font=dict(color='white'),
        height=600
    )
    
    st.plotly_chart(fig, use_container_width=True)
    
    # User activity
    st.markdown("### 👥 User Activity")
    user_activity = visualizer.create_user_activity_chart(data['ratings_df'])
    
    fig = go.Figure(data=[
        go.Bar(x=user_activity['activity_levels'], y=user_activity['user_counts'],
               marker_color='#e50914')
    ])
    
    fig.update_layout(
        title="User Activity Distribution",
        xaxis_title="Number of Ratings",
        yaxis_title="Number of Users",
        plot_bgcolor='#2a2a3e',
        paper_bgcolor='#2a2a3e',
        font=dict(color='white')
    )
    
    st.plotly_chart(fig, use_container_width=True)

# Help page
def render_help_page():
    """Render help page"""
    st.markdown("## ❓ Help & Documentation")
    
    # How to use
    with st.expander("📖 How to Use CineMatch", expanded=True):
        st.markdown("""
        **Getting Started with CineMatch is Easy!**
        
        1. **🏠 Home Page**: Start by searching for a movie you love in the search bar
        2. **🎬 Get Recommendations**: Click "Search" to find similar movies or navigate to the Recommendations page
        3. **📊 Choose Your Preference**: Select from Content-Based, Collaborative Filtering, or Hybrid recommendations
        4. **⭐ Rate Movies**: Help improve recommendations by rating movies you've watched
        5. **📈 View Analysis**: Explore data insights and model performance on the Analysis page
        
        **Pro Tips:**
        - Use specific movie titles for better results
        - Try different recommendation types to discover new movies
        - Rate more movies to get personalized recommendations
        """)
    
    # Content-based filtering
    with st.expander("🎯 What is Content-Based Filtering?"):
        st.markdown("""
        **Content-Based Filtering recommends movies based on their attributes.**
        
        **How it works:**
        - Analyzes movie features like genre, title, and description
        - Finds movies with similar characteristics to ones you like
        - Uses TF-IDF and cosine similarity to match movies
        
        **Best for:**
        - Finding movies similar to your favorites
        - Discovering movies in specific genres
        - When you have limited rating history
        
        **Example:** If you like "Toy Story", it will recommend other animated family movies.
        """)
    
    # Collaborative filtering
    with st.expander("👥 What is Collaborative Filtering?"):
        st.markdown("""
        **Collaborative Filtering recommends movies based on user behavior.**
        
        **How it works:**
        - Analyzes ratings from many users
        - Finds users with similar taste to you
        - Recommends movies that similar users liked
        
        **Types:**
        - **User-Based**: Finds similar users and recommends their favorites
        - **Item-Based**: Finds movies similar to ones you rated highly
        - **Matrix Factorization**: Uses advanced algorithms (SVD) to predict ratings
        
        **Best for:**
        - Personalized recommendations
        - Discovering hidden gems
        - When you have rated several movies
        
        **Example:** If users who like the same movies as you also loved "Inception", it will recommend "Inception" to you.
        """)
    
    # Hybrid recommendation
    with st.expander("🔄 What is Hybrid Recommendation?"):
        st.markdown("""
        **Hybrid Recommendation combines multiple approaches for better results.**
        
        **How it works:**
        - Combines content-based and collaborative filtering
        - Weights different approaches based on their strengths
        - Provides more diverse and accurate recommendations
        
        **Advantages:**
        - Solves cold-start problems for new users
        - Provides more diverse recommendations
        - Adapts to different user preferences
        
        **Example:** For a new user, it might rely more on content-based filtering. For an active user, it weights collaborative filtering higher.
        """)
    
    # Dataset info
    with st.expander("📊 Dataset Information"):
        st.markdown("""
        **MovieLens Dataset**
        
        **Source:** GroupLens Research Project
        **Version:** Latest Small Dataset (100,000 ratings)
        
        **Statistics:**
        - **Movies:** ~9,000 movies
        - **Ratings:** 100,000 ratings
        - **Users:** ~600 users
        - **Rating Scale:** 0.5 to 5.0 stars
        - **Time Period:** 1996-2018
        
        **Data Format:**
        - **movies.csv**: movieId, title, genres
        - **ratings.csv**: userId, movieId, rating, timestamp
        
        **Genres:** Action, Adventure, Animation, Children's, Comedy, Crime, Documentary, Drama, Fantasy, Film-Noir, Horror, Musical, Mystery, Romance, Sci-Fi, Thriller, War, Western
        """)
    
    # TMDB API setup
    with st.expander("🔑 TMDB API Setup"):
        st.markdown("""
        **Setting up TMDB API for Movie Posters**
        
        **Steps:**
        1. **Create Account**: Visit [TMDB](https://www.themoviedb.org/) and create a free account
        2. **Request API Key**: Go to Settings → API → Request an API Key
        3. **Choose Type**: Select "Developer" type
        4. **Fill Application**: Complete the application form with your details
        5. **Get API Key**: Copy your API key (v3 auth)
        
        **Environment Setup:**
        ```bash
        export TMDB_API_KEY="your_api_key_here"
        ```
        
        **Or in your code:**
        ```python
        tmdb_api = TMDBAPI(api_key="your_api_key_here")
        ```
        
        **Features with TMDB API:**
        - Movie posters in recommendations
        - Detailed movie information
        - Better movie matching
        """)
    
    # Contact/Feedback
    st.markdown("### 📧 Contact & Feedback")
    
    col1, col2 = st.columns(2)
    
    with col1:
        feedback_text = st.text_area(
            "Share your feedback or report issues:",
            placeholder="Tell us what you think about CineMatch...",
            height=100,
            key="feedback_text"
        )
    
    with col2:
        email = st.text_input(
            "Your email (optional):",
            placeholder="your@email.com",
            key="feedback_email"
        )
        
        if st.button("📤 Send Feedback", key="send_feedback_btn"):
            if feedback_text:
                st.success("Thank you for your feedback! We appreciate your input.")
            else:
                st.warning("Please enter your feedback before sending.")

# Main app
def main():
    """Main application function"""
    # Initialize session state
    init_session_state()
    
    # Load custom CSS
    load_custom_css()
    
    # Load data and models
    data = load_data_and_models()
    
    # Render navigation
    render_navigation()
    
    # Render current page
    if st.session_state.current_page == 'Home':
        render_home_page(data)
    elif st.session_state.current_page == 'Recommendations':
        render_recommendations_page(data)
    elif st.session_state.current_page == 'Analysis':
        render_analysis_page(data)
    elif st.session_state.current_page == 'Help':
        render_help_page()
    
    # Render footer
    render_footer()
    
    # Sidebar information
    with st.sidebar:
        st.markdown("### 🎬 CineMatch")
        st.markdown("---")
        
        if data:
            st.markdown("#### 📊 System Status")
            if data['models_loaded']:
                st.success("✅ Models Loaded")
            else:
                st.warning("⚠️ Models Not Trained")
                st.info("Run `python train_models.py` to train models")
            
            st.markdown("#### 📈 Dataset Info")
            st.markdown(f"- Movies: {len(data['movies_df'])}")
            st.markdown(f"- Ratings: {len(data['ratings_df'])}")
            st.markdown(f"- Users: {data['ratings_df']['userId'].nunique()}")
        
        st.markdown("---")
        st.markdown("#### 🔗 Quick Links")
        if st.button("🔄 Refresh Data", key="refresh_data"):
            st.cache_resource.clear()
            st.rerun()
        
        if st.button("📚 Documentation", key="documentation"):
            st.session_state.current_page = 'Help'
            st.rerun()

if __name__ == "__main__":
    main()
