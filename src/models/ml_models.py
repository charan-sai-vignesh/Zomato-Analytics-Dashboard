"""
Advanced Machine Learning Models for Zomato Analytics
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import classification_report, confusion_matrix, mean_absolute_error, r2_score
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.cluster import KMeans, DBSCAN
import xgboost as xgb
import joblib
import warnings
warnings.filterwarnings('ignore')

class ZomatoMLModels:
    def __init__(self):
        self.models = {}
        self.scalers = {}
        self.encoders = {}
        
    def prepare_features(self, customers_df, orders_df):
        """Prepare features for ML models"""
        # Customer features
        customer_features = customers_df.copy()
        
        # Order-based features
        order_features = orders_df.groupby('customer_id').agg({
            'order_value': ['mean', 'std', 'count'],
            'delivery_time': ['mean', 'std'],
            'customer_rating': ['mean', 'std'],
            'order_successful': 'mean',
            'is_peak_hour': 'mean',
            'is_weekend': 'mean'
        }).round(3)
        
        order_features.columns = ['avg_order_value', 'std_order_value', 'total_orders',
                                'avg_delivery_time', 'std_delivery_time', 'avg_rating',
                                'std_rating', 'success_rate', 'peak_hour_ratio', 'weekend_ratio']
        
        # Merge features
        features_df = customer_features.merge(order_features, left_on='customer_id', right_index=True, how='left')
        
        # Fill missing values
        features_df.fillna(features_df.mean(), inplace=True)
        
        return features_df
    
    def train_clv_model(self, features_df):
        """Train Customer Lifetime Value prediction model"""
        print("🎯 Training CLV Prediction Model...")
        
        # Prepare features
        feature_columns = ['age', 'total_orders', 'avg_order_value', 'days_since_last_order',
                          'avg_delivery_time', 'avg_rating_given', 'is_premium_member',
                          'success_rate', 'peak_hour_ratio', 'weekend_ratio']
        
        X = features_df[feature_columns]
        y = features_df['total_spent']
        
        # Train-test split
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
        
        # Scale features
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)
        
        # Train XGBoost model
        model = xgb.XGBRegressor(
            n_estimators=100,
            max_depth=6,
            learning_rate=0.1,
            random_state=42
        )
        
        model.fit(X_train_scaled, y_train)
        
        # Predictions
        y_pred = model.predict(X_test_scaled)
        
        # Model evaluation
        mae = mean_absolute_error(y_test, y_pred)
        r2 = r2_score(y_test, y_pred)
        
        print(f"CLV Model Performance:")
        print(f"MAE: ₹{mae:.2f}")
        print(f"R² Score: {r2:.3f}")
        
        # Save model and scaler
        self.models['clv'] = model
        self.scalers['clv'] = scaler
        
        return model, scaler, mae, r2
    
    def train_churn_model(self, features_df):
        """Train customer churn prediction model"""
        print("🚨 Training Churn Prediction Model...")
        
        # Create churn target (customers with high churn probability)
        features_df['is_churn'] = (features_df['churn_probability'] > 0.5).astype(int)
        
        # Prepare features
        feature_columns = ['age', 'total_orders', 'avg_order_value', 'days_since_last_order',
                          'avg_delivery_time', 'avg_rating_given', 'is_premium_member',
                          'success_rate', 'peak_hour_ratio', 'weekend_ratio']
        
        X = features_df[feature_columns]
        y = features_df['is_churn']
        
        # Train-test split
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
        
        # Scale features
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)
        
        # Train Random Forest model
        model = RandomForestClassifier(
            n_estimators=100,
            max_depth=10,
            random_state=42,
            class_weight='balanced'
        )
        
        model.fit(X_train_scaled, y_train)
        
        # Predictions
        y_pred = model.predict(X_test_scaled)
        y_pred_proba = model.predict_proba(X_test_scaled)[:, 1]
        
        # Model evaluation
        report = classification_report(y_test, y_pred)
        cm = confusion_matrix(y_test, y_pred)
        
        print("Churn Model Performance:")
        print(report)
        
        # Save model and scaler
        self.models['churn'] = model
        self.scalers['churn'] = scaler
        
        return model, scaler, report, cm
    
    def train_segmentation_model(self, features_df):
        """Train customer segmentation model using K-means"""
        print("👥 Training Customer Segmentation Model...")
        
        # Prepare features for clustering
        feature_columns = ['total_orders', 'avg_order_value', 'days_since_last_order',
                          'avg_delivery_time', 'avg_rating_given', 'success_rate']
        
        X = features_df[feature_columns]
        
        # Scale features
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)
        
        # Determine optimal number of clusters using elbow method
        inertias = []
        K_range = range(2, 11)
        
        for k in K_range:
            kmeans = KMeans(n_clusters=k, random_state=42)
            kmeans.fit(X_scaled)
            inertias.append(kmeans.inertia_)
        
        # Use elbow method to find optimal k (simplified - would use more sophisticated method)
        optimal_k = 5
        
        # Final clustering
        kmeans = KMeans(n_clusters=optimal_k, random_state=42)
        features_df['cluster'] = kmeans.fit_predict(X_scaled)
        
        # Analyze clusters
        cluster_analysis = features_df.groupby('cluster').agg({
            'total_orders': 'mean',
            'avg_order_value': 'mean',
            'total_spent': 'mean',
            'days_since_last_order': 'mean',
            'churn_probability': 'mean'
        }).round(2)
        
        print("Cluster Analysis:")
        print(cluster_analysis)
        
        # Save model and scaler
        self.models['segmentation'] = kmeans
        self.scalers['segmentation'] = scaler
        
        return kmeans, scaler, cluster_analysis
    
    def train_pricing_model(self, orders_df):
        """Train dynamic pricing model"""
        print("💰 Training Dynamic Pricing Model...")
        
        # Prepare features for pricing
        orders_df['hour'] = orders_df['order_date'].dt.hour
        orders_df['day_of_week'] = orders_df['order_date'].dt.dayofweek
        orders_df['is_peak_hour'] = orders_df['hour'].isin([12, 13, 19, 20, 21])
        orders_df['is_weekend'] = orders_df['day_of_week'] >= 5
        
        # Create pricing features
        pricing_features = orders_df.groupby('customer_id').agg({
            'order_value': ['mean', 'std'],
            'delivery_time': 'mean',
            'is_peak_hour': 'mean',
            'is_weekend': 'mean',
            'surge_multiplier': 'mean'
        }).round(3)
        
        pricing_features.columns = ['avg_order_value', 'std_order_value', 'avg_delivery_time',
                                  'peak_hour_ratio', 'weekend_ratio', 'avg_surge']
        
        # Merge with customer data
        customers_pricing = orders_df.groupby('customer_id').first().merge(
            pricing_features, left_on='customer_id', right_index=True
        )
        
        # Prepare features
        feature_columns = ['avg_order_value', 'avg_delivery_time', 'peak_hour_ratio', 'weekend_ratio']
        X = customers_pricing[feature_columns]
        y = customers_pricing['surge_multiplier']
        
        # Train-test split
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
        
        # Scale features
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)
        
        # Train Random Forest model
        model = RandomForestRegressor(
            n_estimators=100,
            max_depth=8,
            random_state=42
        )
        
        model.fit(X_train_scaled, y_train)
        
        # Predictions
        y_pred = model.predict(X_test_scaled)
        
        # Model evaluation
        mae = mean_absolute_error(y_test, y_pred)
        r2 = r2_score(y_test, y_pred)
        
        print(f"Pricing Model Performance:")
        print(f"MAE: {mae:.3f}")
        print(f"R² Score: {r2:.3f}")
        
        # Save model and scaler
        self.models['pricing'] = model
        self.scalers['pricing'] = scaler
        
        return model, scaler, mae, r2
    
    def train_all_models(self, customers_df, orders_df):
        """Train all ML models"""
        print("🚀 Training All ML Models...")
        
        # Prepare features
        features_df = self.prepare_features(customers_df, orders_df)
        
        # Train individual models
        clv_model, clv_scaler, clv_mae, clv_r2 = self.train_clv_model(features_df)
        churn_model, churn_scaler, churn_report, churn_cm = self.train_churn_model(features_df)
        seg_model, seg_scaler, seg_analysis = self.train_segmentation_model(features_df)
        pricing_model, pricing_scaler, pricing_mae, pricing_r2 = self.train_pricing_model(orders_df)
        
        print("✅ All models trained successfully!")
        
        return {
            'clv': (clv_model, clv_scaler, clv_mae, clv_r2),
            'churn': (churn_model, churn_scaler, churn_report, churn_cm),
            'segmentation': (seg_model, seg_scaler, seg_analysis),
            'pricing': (pricing_model, pricing_scaler, pricing_mae, pricing_r2)
        }
    
    def predict_clv(self, customer_data):
        """Predict customer lifetime value"""
        if 'clv' not in self.models:
            raise ValueError("CLV model not trained yet")
        
        # Prepare features
        feature_columns = ['age', 'total_orders', 'avg_order_value', 'days_since_last_order',
                          'avg_delivery_time', 'avg_rating_given', 'is_premium_member',
                          'success_rate', 'peak_hour_ratio', 'weekend_ratio']
        
        X = customer_data[feature_columns]
        X_scaled = self.scalers['clv'].transform(X)
        
        # Predict
        predictions = self.models['clv'].predict(X_scaled)
        
        return predictions
    
    def predict_churn(self, customer_data):
        """Predict customer churn probability"""
        if 'churn' not in self.models:
            raise ValueError("Churn model not trained yet")
        
        # Prepare features
        feature_columns = ['age', 'total_orders', 'avg_order_value', 'days_since_last_order',
                          'avg_delivery_time', 'avg_rating_given', 'is_premium_member',
                          'success_rate', 'peak_hour_ratio', 'weekend_ratio']
        
        X = customer_data[feature_columns]
        X_scaled = self.scalers['churn'].transform(X)
        
        # Predict
        predictions = self.models['churn'].predict(X_scaled)
        probabilities = self.models['churn'].predict_proba(X_scaled)[:, 1]
        
        return predictions, probabilities
    
    def segment_customers(self, customer_data):
        """Segment customers using trained model"""
        if 'segmentation' not in self.models:
            raise ValueError("Segmentation model not trained yet")
        
        # Prepare features
        feature_columns = ['total_orders', 'avg_order_value', 'days_since_last_order',
                          'avg_delivery_time', 'avg_rating_given', 'success_rate']
        
        X = customer_data[feature_columns]
        X_scaled = self.scalers['segmentation'].transform(X)
        
        # Predict
        segments = self.models['segmentation'].predict(X_scaled)
        
        return segments
    
    def predict_pricing(self, order_data):
        """Predict optimal pricing for orders"""
        if 'pricing' not in self.models:
            raise ValueError("Pricing model not trained yet")
        
        # Prepare features
        feature_columns = ['avg_order_value', 'avg_delivery_time', 'peak_hour_ratio', 'weekend_ratio']
        
        X = order_data[feature_columns]
        X_scaled = self.scalers['pricing'].transform(X)
        
        # Predict
        surge_multipliers = self.models['pricing'].predict(X_scaled)
        
        return surge_multipliers
    
    def save_models(self, filepath='models/'):
        """Save all trained models"""
        import os
        os.makedirs(filepath, exist_ok=True)
        
        for model_name, model in self.models.items():
            joblib.dump(model, f"{filepath}{model_name}_model.pkl")
        
        for scaler_name, scaler in self.scalers.items():
            joblib.dump(scaler, f"{filepath}{scaler_name}_scaler.pkl")
        
        print(f"✅ Models saved to {filepath}")
    
    def load_models(self, filepath='models/'):
        """Load pre-trained models"""
        for model_name in ['clv', 'churn', 'segmentation', 'pricing']:
            try:
                self.models[model_name] = joblib.load(f"{filepath}{model_name}_model.pkl")
                self.scalers[model_name] = joblib.load(f"{filepath}{model_name}_scaler.pkl")
            except FileNotFoundError:
                print(f"Warning: {model_name} model not found")
        
        print("✅ Models loaded successfully")

def main():
    """Main function to train all models"""
    # Load data
    customers = pd.read_csv('../data/raw/customers.csv')
    orders = pd.read_csv('../data/raw/orders.csv')
    
    # Convert date columns
    customers['registration_date'] = pd.to_datetime(customers['registration_date'])
    customers['last_order_date'] = pd.to_datetime(customers['last_order_date'])
    orders['order_date'] = pd.to_datetime(orders['order_date'])
    
    # Initialize ML models
    ml_models = ZomatoMLModels()
    
    # Train all models
    results = ml_models.train_all_models(customers, orders)
    
    # Save models
    ml_models.save_models()
    
    return ml_models, results

if __name__ == "__main__":
    ml_models, results = main()
