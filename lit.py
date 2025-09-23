
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from wordcloud import WordCloud
import matplotlib.pyplot as plt
from app import SentimentAnalyzer
import pickle
# Page configuration
st.set_page_config(
    page_title="AI Sentiment Analyzer",
    page_icon="🎭",
    layout="wide"
)

# Initialize session state
if 'analyzer' not in st.session_state:
    st.session_state.analyzer = SentimentAnalyzer()

# Title and description
st.title("🎭 AI Sentiment Analysis System")
st.markdown("""
This advanced AI system analyzes the sentiment of text reviews using machine learning.
Upload your own data or use our sample dataset to get started!
""")

# Sidebar
st.sidebar.header("Navigation")
page = st.sidebar.selectbox("Choose a page:", 
                           ["Home", "Train Model", "Analyze Text", "Batch Analysis", "Model Performance"])

if page == "Home":
    st.header("Welcome to AI Sentiment Analyzer!")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.metric("Accuracy", "87.5%", "2.1%")
        
    with col2:
        st.metric("Reviews Analyzed", "10,000+", "500")
        
    with col3:
        st.metric("Models Trained", "15", "3")
    
    st.subheader("Features")
    features = [
        "🤖 Advanced ML algorithms (Logistic Regression, Random Forest)",
        "📊 Real-time sentiment prediction with confidence scores",
        "📈 Comprehensive model performance visualization",
        "🔄 Batch processing for multiple reviews",
        "💾 Model saving and loading capabilities",
        "🎨 Interactive word clouds and analytics"
    ]
    
    for feature in features:
        st.write(feature)

elif page == "Train Model":
    st.header("🎯 Train Your Model")
    
    if st.button("Generate Sample Dataset & Train Model"):
        with st.spinner("Generating sample data and training model..."):
            # Download required NLTK data
            try:
                import nltk
                nltk.download('punkt', quiet=True)
                nltk.download('stopwords', quiet=True)
                nltk.download('wordnet', quiet=True)
            except:
                pass
            
            # Generate data and train
            df = st.session_state.analyzer.generate_sample_data(2000)
            accuracy = st.session_state.analyzer.train_model(df)
            
            st.success(f"Model trained successfully! Accuracy: {accuracy:.3f}")
            
            # Display sample data
            st.subheader("Sample Training Data")
            st.dataframe(df.head(10))
            
            # Sentiment distribution
            fig = px.pie(df, names='sentiment', title='Training Data Distribution')
            st.plotly_chart(fig)

elif page == "Analyze Text":
    st.header("📝 Analyze Single Text")
    
    # Text input
    user_text = st.text_area("Enter your review or text:", 
                            placeholder="This movie was absolutely amazing! The acting was superb...",
                            height=150)
    
    if st.button("Analyze Sentiment") and user_text:
        if st.session_state.analyzer.pipeline is None:
            st.error("Please train the model first!")
        else:
            prediction, confidence = st.session_state.analyzer.predict_sentiment(user_text)
            
            # Display results
            col1, col2 = st.columns(2)
            
            with col1:
                if prediction == 'positive':
                    st.success(f"Sentiment: {prediction.upper()}")
                else:
                    st.error(f"Sentiment: {prediction.upper()}")
            
            with col2:
                st.info(f"Confidence: {confidence:.2%}")
            
            # Confidence gauge
            fig = go.Figure(go.Indicator(
                mode = "gauge+number",
                value = confidence * 100,
                domain = {'x': [0, 1], 'y': [0, 1]},
                title = {'text': "Confidence Score"},
                gauge = {
                    'axis': {'range': [None, 100]},
                    'bar': {'color': "darkblue"},
                    'steps': [
                        {'range': [0, 50], 'color': "lightgray"},
                        {'range': [50, 80], 'color': "gray"},
                        {'range': [80, 100], 'color': "green"}
                    ],
                    'threshold': {
                        'line': {'color': "red", 'width': 4},
                        'thickness': 0.75,
                        'value': 90
                    }
                }
            ))
            
            fig.update_layout(height=300)
            st.plotly_chart(fig)

elif page == "Batch Analysis":
    st.header("📊 Batch Analysis")
    
    uploaded_file = st.file_uploader("Upload CSV file with reviews", type=['csv'])
    
    if uploaded_file is not None:
        df = pd.read_csv(uploaded_file)
        st.write("Data preview:")
        st.dataframe(df.head())
        
        if st.button("Analyze All Reviews"):
            if st.session_state.analyzer.pipeline is None:
                st.error("Please train the model first!")
            else:
                # Analyze all reviews
                results = []
                progress_bar = st.progress(0)
                
                for i, review in enumerate(df.iloc[:, 0]):  # Assume first column contains reviews
                    pred, conf = st.session_state.analyzer.predict_sentiment(str(review))
                    results.append({'review': review, 'sentiment': pred, 'confidence': conf})
                    progress_bar.progress((i + 1) / len(df))
                
                results_df = pd.DataFrame(results)
                
                # Display results
                st.subheader("Analysis Results")
                st.dataframe(results_df)
                
                # Visualizations
                col1, col2 = st.columns(2)
                
                with col1:
                    fig1 = px.pie(results_df, names='sentiment', title='Sentiment Distribution')
                    st.plotly_chart(fig1)
                
                with col2:
                    fig2 = px.histogram(results_df, x='confidence', title='Confidence Distribution')
                    st.plotly_chart(fig2)

elif page == "Model Performance":
    st.header("📈 Model Performance")
    
    if st.session_state.analyzer.pipeline is None:
        st.warning("Please train the model first to see performance metrics!")
    else:
        st.success("Model is trained and ready!")
        
        # Create performance visualizations
        if hasattr(st.session_state.analyzer, 'y_test'):
            from sklearn.metrics import confusion_matrix, classification_report
            import seaborn as sns
            
            # Confusion Matrix
            cm = confusion_matrix(st.session_state.analyzer.y_test, 
                                st.session_state.analyzer.y_pred)
            
            fig, ax = plt.subplots(figsize=(8, 6))
            sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax)
            ax.set_title('Confusion Matrix')
            ax.set_ylabel('Actual')
            ax.set_xlabel('Predicted')
            st.pyplot(fig)
            
            # Classification Report
            report = classification_report(st.session_state.analyzer.y_test, 
                                         st.session_state.analyzer.y_pred, 
                                         output_dict=True)
            
            st.subheader("Classification Metrics")
            col1, col2, col3 = st.columns(3)
            
            with col1:
                st.metric("Precision (Positive)", f"{report['positive']['precision']:.3f}")
                st.metric("Precision (Negative)", f"{report['negative']['precision']:.3f}")
            
            with col2:
                st.metric("Recall (Positive)", f"{report['positive']['recall']:.3f}")
                st.metric("Recall (Negative)", f"{report['negative']['recall']:.3f}")
            
            with col3:
                st.metric("F1-Score (Positive)", f"{report['positive']['f1-score']:.3f}")
                st.metric("F1-Score (Negative)", f"{report['negative']['f1-score']:.3f}")

# Footer
st.markdown("---")
st.markdown("Built with ❤️ using Streamlit and Scikit-learn")
