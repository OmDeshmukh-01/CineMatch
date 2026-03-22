# 🎬 CineMatch - Movie Recommendation System

A complete end-to-end movie recommendation system built with Python, featuring content-based filtering, collaborative filtering, and hybrid approaches with a beautiful Streamlit web interface.

## 🌟 Features

- **🎯 Multiple Recommendation Algorithms:**
  - Content-Based Filtering (using TF-IDF and Cosine Similarity)
  - Collaborative Filtering (SVD, KNN, NMF algorithms)
  - Hybrid Recommendation (combining multiple approaches)

- **🎨 Beautiful Web Interface:**
  - Modern, responsive design with Streamlit
  - Movie poster integration with TMDB API
  - Interactive charts and visualizations
  - User-friendly navigation

- **📊 Data Analysis & Insights:**
  - Rating distribution analysis
  - Genre popularity charts
  - User activity patterns
  - Model performance metrics

- **⚡ Advanced Features:**
  - Cold-start problem handling
  - User profile building
  - Recommendation explanations
  - Performance monitoring

## 🏗️ Architecture

```
movie-recommendation-system/
├── dataset/                    # MovieLens dataset
│   ├── movies.csv             # Movie information
│   └── ratings.csv            # User ratings
├── src/                       # Core recommendation modules
│   ├── data_loader.py         # Data loading and preprocessing
│   ├── preprocessing.py       # Feature engineering
│   ├── content_based.py       # Content-based filtering
│   ├── collaborative_filtering.py  # Collaborative filtering
│   ├── hybrid_recommender.py  # Hybrid approach
│   └── utils.py               # Utility functions
├── app/                       # Streamlit web application
│   └── app.py                 # Main application
├── models/                    # Trained models
├── notebooks/                 # Jupyter notebooks for analysis
├── requirements.txt           # Python dependencies
├── train_models.py           # Model training script
├── download_dataset.py       # Dataset download script
└── README.md                 # This file
```

## 🚀 Quick Start

### 1. Prerequisites

- Python 3.8 - 3.11 (recommended: 3.9 or 3.10)
- pip package manager

### 2. Clone and Setup

```bash
git clone <repository-url>
cd movie-recommendation-system
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

**Note:** If you encounter compatibility issues with Python 3.12+, use Python 3.9-3.11:

```bash
# Using conda (recommended)
conda create -n movierec python=3.10
conda activate movierec
pip install -r requirements.txt

# Or using pyenv
pyenv install 3.10.12
pyenv local 3.10.12
pip install -r requirements.txt
```

### 4. Download Dataset

#### Option A: Full MovieLens Dataset (Recommended)
```bash
python download_dataset.py --size small
```

#### Option B: Sample Dataset (For Testing)
```bash
python download_dataset.py --sample
```

#### Option C: Manual Download
1. Visit [MovieLens Dataset](https://grouplens.org/datasets/movielens/)
2. Download the "latest-small" dataset
3. Extract and place `movies.csv` and `ratings.csv` in the `dataset/` folder

### 5. Train Models

```bash
python train_models.py
```

### 6. Run the Application

```bash
streamlit run app/app.py
```

Open your browser and navigate to `http://localhost:8501`

## 📱 Using CineMatch

### Home Page
- **Search Movies:** Find movies similar to your favorites
- **Dataset Statistics:** View overview of the movie database
- **Trending Movies:** Discover popular recommendations

### Recommendations Page
- **Select Movie:** Choose from the dropdown or use search results
- **Choose Algorithm:** 
  - Content-Based: Similar movies based on genre and content
  - Collaborative Filtering: Based on user preferences
  - Hybrid: Best of both approaches
- **Get Recommendations:** Receive personalized movie suggestions
- **Rate Movies:** Help improve recommendations by rating movies

### Analysis Page
- **Rating Distribution:** Histogram of all ratings
- **Genre Popularity:** Most common movie genres
- **Top Rated Movies:** Highest-rated films
- **User Activity:** Rating patterns across users
- **Model Performance:** RMSE and MAE metrics

### Help Page
- **Usage Instructions:** Step-by-step guide
- **Algorithm Explanations:** How each recommendation type works
- **TMDB API Setup:** Instructions for movie posters
- **Contact:** Feedback and support

## 🧠 Algorithms Explained

### Content-Based Filtering
- **How it works:** Analyzes movie attributes (genre, title, description)
- **Best for:** Finding similar movies to ones you already like
- **Technology:** TF-IDF Vectorization + Cosine Similarity

### Collaborative Filtering
- **How it works:** Finds users with similar taste and recommends their favorites
- **Best for:** Personalized recommendations based on user behavior
- **Technology:** SVD (Singular Value Decomposition), KNN, NMF

### Hybrid Recommendation
- **How it works:** Combines content-based and collaborative approaches
- **Best for:** Overcoming limitations of individual methods
- **Technology:** Weighted ensemble with user profile integration

## 🔧 Configuration

### TMDB API Setup (Optional)
For movie posters and enhanced metadata:

1. **Get API Key:**
   - Visit [TMDB](https://www.themoviedb.org/)
   - Create a free account
   - Request an API key (Developer type)

2. **Set Environment Variable:**
```bash
export TMDB_API_KEY="your_api_key_here"
```

3. **Or in Code:**
```python
from src.utils import TMDBAPI
tmdb = TMDBAPI(api_key="your_api_key_here")
```

### Model Parameters
Edit `config.json` or modify in code:

```python
# Content-based
max_features = 5000
feature_weights = {
    'title': 0.3,
    'genres': 0.5,
    'overview': 0.2
}

# Collaborative filtering
svd_params = {
    'n_factors': 100,
    'n_epochs': 20,
    'lr_all': 0.005,
    'reg_all': 0.02
}

# Hybrid weights
hybrid_weights = {
    'content_based': 0.4,
    'collaborative': 0.6
}
```

## 📊 Model Performance

Typical performance metrics on MovieLens dataset:

| Algorithm | RMSE | MAE |
|------------|------|-----|
| SVD | 0.87 | 0.69 |
| KNN-User | 0.91 | 0.72 |
| KNN-Item | 0.89 | 0.70 |
| NMF | 0.92 | 0.73 |

## 🛠️ Development

### Project Structure
- **Modular Design:** Each algorithm in separate module
- **Clean Architecture:** Clear separation of concerns
- **Extensible:** Easy to add new algorithms
- **Well Documented:** Comprehensive docstrings and comments

### Adding New Algorithms
1. Create new module in `src/`
2. Implement required methods
3. Add to hybrid recommender
4. Update UI accordingly

### Testing
```bash
# Test individual components
python src/data_loader.py
python src/content_based.py
python src/collaborative_filtering.py
python src/hybrid_recommender.py

# Test full pipeline
python train_models.py --test-only
```

## 📈 Performance Optimization

### Memory Usage
- Use sparse matrices for large datasets
- Implement batch processing for recommendations
- Cache frequently accessed data

### Speed Improvements
- Precompute similarity matrices
- Use approximate nearest neighbors for large datasets
- Implement parallel processing

### Scalability
- Database integration for production
- Microservices architecture
- Cloud deployment options

## 🌐 Deployment

### Local Development
```bash
streamlit run app/app.py
```

### Docker Deployment
```dockerfile
FROM python:3.10-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install -r requirements.txt
COPY . .
EXPOSE 8501
CMD ["streamlit", "run", "app/app.py"]
```

### Cloud Platforms
- **Streamlit Cloud:** Easiest deployment
- **Heroku:** Simple web app hosting
- **AWS/GCP:** Full control and scalability
- **Azure:** Enterprise solutions

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests if applicable
5. Submit a pull request

### Guidelines
- Follow PEP 8 style guide
- Add comprehensive docstrings
- Include type hints
- Write tests for new features
- Update documentation

## 📝 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 🙏 Acknowledgments

- **MovieLens Dataset:** GroupLens Research Project
- **Surprise Library:** Scikit-learn for recommender systems
- **Streamlit:** Beautiful web app framework
- **TMDB:** Movie database API

## 📞 Support

- **Issues:** Report bugs via GitHub Issues
- **Questions:** Use GitHub Discussions
- **Email:** [your-email@example.com]

## 🔮 Future Improvements

- **Deep Learning:** Neural collaborative filtering
- **Real-time Updates:** Live recommendation updates
- **Social Features:** Friend recommendations
- **Mobile App:** iOS and Android applications
- **Advanced Analytics:** More sophisticated insights
- **A/B Testing:** Algorithm performance comparison
- **Multi-language Support:** International recommendations

---

**Built with ❤️ using Python, Streamlit & MovieLens Dataset**
