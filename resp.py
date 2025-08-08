import pandas as pd
import numpy as np
import librosa
import joblib
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.pipeline import Pipeline
import os
import logging
import hashlib

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Lazy loading of the model
_respiratory_classifier = None

def get_respiratory_classifier():
    global _respiratory_classifier
    if _respiratory_classifier is None:
        try:
            model_path = 'respiratory_classifier.pkl'
            _respiratory_classifier = joblib.load(model_path)
            logger.info("Respiratory classifier model loaded successfully.")
        except Exception as e:
            logger.error(f"Failed to load respiratory_classifier.pkl: {str(e)}")
            raise Exception(f"Failed to load respiratory_classifier.pkl: {str(e)}")
    return _respiratory_classifier

# Cache for feature extraction results using file path hash
_feature_cache = {}

def get_cache_key(file_path):
    """Generate a unique cache key based on file content hash."""
    try:
        with open(file_path, 'rb') as f:
            return hashlib.md5(f.read()).hexdigest()
    except Exception as e:
        logger.error(f"Error generating cache key for {file_path}: {str(e)}")
        raise

def extract_features(audio_data, sample_rate):
    if not isinstance(audio_data, np.ndarray):
        raise ValueError("Audio data must be of type numpy.ndarray")
    return {
        'chroma_stft': librosa.feature.chroma_stft(y=audio_data, sr=sample_rate),
        'mfcc': librosa.feature.mfcc(y=audio_data, sr=sample_rate, n_mfcc=13),
        'mel_spectrogram': librosa.feature.melspectrogram(y=audio_data, sr=sample_rate),
        'spectral_contrast': librosa.feature.spectral_contrast(y=audio_data, sr=sample_rate),
        'spectral_centroid': librosa.feature.spectral_centroid(y=audio_data, sr=sample_rate),
        'spectral_bandwidth': librosa.feature.spectral_bandwidth(y=audio_data, sr=sample_rate),
        'spectral_rolloff': librosa.feature.spectral_rolloff(y=audio_data, sr=sample_rate),
        'zero_crossing_rate': librosa.feature.zero_crossing_rate(y=audio_data)
    }

class AudioLoader(BaseEstimator, TransformerMixin):
    def fit(self, X, y=None):
        return self

    def transform(self, X):
        """Load audio files from a list of file paths"""
        result = {}
        for file_path in X:
            try:
                filename = file_path.split('\\')[-1] if '\\' in file_path else file_path.split('/')[-1]
                y, sr = librosa.load(file_path, mono=True)
                if not isinstance(y, np.ndarray):
                    raise ValueError(f"Loaded audio data for {filename} is not a numpy.ndarray, type: {type(y)}")
                logger.info(f"Successfully loaded audio file: {filename}, type: {type(y)}, shape: {y.shape}")
                result[filename] = {'data': y, 'sample_rate': sr, 'original_path': file_path}
            except Exception as e:
                logger.error(f"Error loading audio file {file_path}: {str(e)}")
                raise
        return result

class AudioTrimmer(BaseEstimator, TransformerMixin):
    def __init__(self, target_duration=7.8560090702947845):
        self.target_duration = target_duration

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        """Trim audio files to consistent duration"""
        trimmed = {}
        for filename, audio_info in X.items():
            try:
                if not isinstance(audio_info['data'], np.ndarray):
                    raise ValueError(f"Audio data for {filename} is not a numpy.ndarray, type: {type(audio_info['data'])}")
                target_samples = int(self.target_duration * audio_info['sample_rate'])
                if len(audio_info['data']) < target_samples:
                    trimmed_data = np.pad(audio_info['data'],
                                        (0, target_samples - len(audio_info['data'])),
                                        'constant',
                                        constant_values=0)
                else:
                    trimmed_data = audio_info['data'][:target_samples]
                if not isinstance(trimmed_data, np.ndarray):
                    raise ValueError(f"Trimmed data for {filename} is not a numpy.ndarray, type: {type(trimmed_data)}")
                logger.info(f"Trimmed audio file: {filename}, type: {type(trimmed_data)}, shape: {trimmed_data.shape}")
                trimmed[filename] = {
                    'data': trimmed_data,
                    'sample_rate': audio_info['sample_rate'],
                    'duration': self.target_duration,
                    'original_path': audio_info['original_path']
                }
            except Exception as e:
                logger.error(f"Error trimming audio file {filename}: {str(e)}")
                raise
        return trimmed

class FeatureExtractor(BaseEstimator, TransformerMixin):
    def fit(self, X, y=None):
        return self

    def transform(self, X):
        """Extract audio features using cache"""
        features = {}
        for filename, audio_info in X.items():
            try:
                if not isinstance(audio_info['data'], np.ndarray):
                    raise ValueError(f"Audio data for {filename} is not a numpy.ndarray, type: {type(audio_info['data'])}")
                cache_key = get_cache_key(audio_info['original_path'])  # Use original file path
                if cache_key not in _feature_cache:
                    _feature_cache[cache_key] = extract_features(audio_info['data'], audio_info['sample_rate'])
                features[filename] = _feature_cache[cache_key]
                logger.info(f"Extracted features for: {filename}, cached: {cache_key in _feature_cache}")
            except Exception as e:
                logger.error(f"Error extracting features for {filename}: {str(e)}")
                raise
        return features

class FeatureStatisticsCalculator(BaseEstimator, TransformerMixin):
    def __init__(self, excluded_features=None):
        self.excluded_features = excluded_features or []

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        """Calculate statistics for each feature"""
        feature_stats = []
        for filename, features in X.items():
            try:
                file_stats = {'filename': filename}
                for feature_name, feature_data in features.items():
                    file_stats[f'{feature_name}_mean'] = np.mean(feature_data)
                    file_stats[f'{feature_name}_std'] = np.std(feature_data)
                    file_stats[f'{feature_name}_max'] = np.max(feature_data)
                    file_stats[f'{feature_name}_min'] = np.min(feature_data)
                feature_stats.append(file_stats)
            except Exception as e:
                logger.error(f"Error calculating statistics for {filename}: {str(e)}")
                raise
        df = pd.DataFrame(feature_stats)
        for feature in self.excluded_features:
            if feature in df.columns:
                df = df.drop(feature, axis=1)
        return df.select_dtypes(exclude=['object'])

def create_respiratory_pipeline():
    """Create a pipeline for respiratory sound classification"""
    excluded_features = ['mel_spectrogram_min', 'chroma_stft_max']
    return Pipeline([
        ('load_audio', AudioLoader()),
        ('trim_audio', AudioTrimmer(target_duration=7.8560090702947845)),
        ('extract_features', FeatureExtractor()),
        ('calculate_statistics', FeatureStatisticsCalculator(excluded_features=excluded_features))
    ])

def predict_respiratory_condition(wav_file_path):
    """Predict respiratory condition from a WAV file using the lazily loaded model"""
    classifier = get_respiratory_classifier()
    preprocessing_pipeline = create_respiratory_pipeline()
    try:
        features_df = preprocessing_pipeline.transform([wav_file_path])
        prediction = classifier.predict(features_df)[0]
        probabilities = classifier.predict_proba(features_df)[0]
        max_prob = np.max(probabilities)
        classes = classifier.classes_
        logger.info(f"Prediction successful for {wav_file_path}: {prediction}")
        return {
            'prediction': prediction,
            'probability': max_prob,
            'all_probabilities': dict(zip(classes, probabilities))
        }
    except Exception as e:
        logger.error(f"Prediction failed for {wav_file_path}: {str(e)}")
        raise