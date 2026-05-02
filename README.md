# Global-AQI-Forecaster
🌍 Global Live AQI Forecaster
An advanced, interactive web application built with Streamlit that provides 24-hour real-time Air Quality Index (AQI) forecasts for major global cities. By fusing live atmospheric feeds with deep sequence modeling, this tool predicts future pollution levels while adhering to atmospheric physics constraints.

✨ Core Features
1. Real-Time API Integration: Consumes historical data via Open-Meteo and live atmospheric parameters via the WAQI (World Air Quality Index) API.

2. Hardware-Aware Deep Learning: Automatically detects Apple Silicon (M1/M2/M3) GPUs for accelerated TensorFlow training, gracefully falling back to CPU if unavailable.

3. Advanced Feature Engineering: Generates rolling statistics (3h, 6h, 12h windows) and cyclical temporal encodings (Sine/Cosine for hour and day-of-week) to capture complex seasonalities.

4. Live Inference Engine: Employs temporal shock smoothing to blend historical sequences with live weather and AQI inputs, ensuring stable 24-hour autoregressive projections.

🧠 Machine Learning Architectures
The application allows users to select from five cutting-edge predictive models:

1. Physics-Informed CNN-Attention: A deep network utilizing 1D Convolutions for spatial weather feature extraction, followed by LSTMs and Multi-Head Attention.

2. Temporal Fusion Transformer (TFT-Lite): Implements Multi-Head Attention mechanisms optimized for multivariate time-series forecasting.

3. Stacking Ensemble (Mega-Stack): Combines Random Forest regressors with an XGBoost meta-learner.

4. XGBoost: High-performance, gradient-boosted decision trees.

5. Random Forest: Baseline ensemble modeling.

Custom Physics-Informed Loss Function

To prevent the deep learning models from hallucinating physically impossible atmospheric spikes (Exploding Gradients), the network relies on a custom loss function:

                      Loss=HuberLoss(ytrue ,ypred)+0.5×max(0,∣Δypred∣− 0.2)   

This function balances a gradient-safe Huber loss with a rigid penalty for sequence-to-sequence jumps exceeding 0.2 scaled units.


