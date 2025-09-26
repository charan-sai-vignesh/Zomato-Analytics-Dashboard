"""
Zomato Data Processing Module
Generates realistic synthetic data for comprehensive analysis
"""

import pandas as pd
import numpy as np
import random
from datetime import datetime, timedelta
import json
import os

class ZomatoDataGenerator:
    def __init__(self):
        self.cities = ['Mumbai', 'Delhi', 'Bangalore', 'Chennai', 'Kolkata', 'Hyderabad', 'Pune', 'Ahmedabad']
        self.cuisines = ['Indian', 'Chinese', 'Italian', 'Mexican', 'Thai', 'Japanese', 'Continental', 'Fast Food']
        self.restaurant_chains = ['McDonald\'s', 'KFC', 'Pizza Hut', 'Domino\'s', 'Subway', 'Burger King', 
                                 'Local Restaurant 1', 'Local Restaurant 2', 'Fine Dining 1', 'Fine Dining 2']
        
    def generate_customer_data(self, n_customers=10000):
        """Generate comprehensive customer data"""
        np.random.seed(42)
        
        data = []
        for i in range(n_customers):
            # Basic demographics
            age = np.random.normal(28, 8)
            age = max(18, min(65, int(age)))
            
            # Geographic distribution
            city = np.random.choice(self.cities, p=[0.25, 0.20, 0.15, 0.10, 0.08, 0.08, 0.07, 0.07])
            
            # Customer behavior patterns
            registration_date = datetime.now() - timedelta(days=np.random.exponential(365))
            last_order_date = datetime.now() - timedelta(days=np.random.exponential(30))
            
            # Order frequency and value patterns
            total_orders = np.random.poisson(25)
            avg_order_value = np.random.lognormal(4.5, 0.8)  # Mean around 90, log-normal distribution
            total_spent = total_orders * avg_order_value
            
            # Customer preferences
            preferred_cuisine = np.random.choice(self.cuisines, p=[0.35, 0.20, 0.15, 0.08, 0.07, 0.05, 0.05, 0.05])
            
            # Delivery preferences
            avg_delivery_time = np.random.normal(35, 10)
            avg_delivery_time = max(15, min(90, avg_delivery_time))
            
            # Customer satisfaction and loyalty
            avg_rating_given = np.random.normal(4.2, 0.6)
            avg_rating_given = max(1, min(5, avg_rating_given))
            
            # Churn probability factors
            days_since_last_order = (datetime.now() - last_order_date).days
            churn_probability = min(0.8, days_since_last_order / 90)
            
            # Customer segmentation based on total spent and order frequency
            if total_spent > 5000 and total_orders > 30:
                customer_segment = 'High Value'
            elif total_spent > 2000 and total_orders > 15:
                customer_segment = 'Medium Value'
            elif total_orders > 5:
                customer_segment = 'Regular'
            else:
                customer_segment = 'New/Low Activity'
            
            data.append({
                'customer_id': f'CUST_{i:06d}',
                'age': age,
                'city': city,
                'registration_date': registration_date,
                'last_order_date': last_order_date,
                'total_orders': total_orders,
                'avg_order_value': round(avg_order_value, 2),
                'total_spent': round(total_spent, 2),
                'preferred_cuisine': preferred_cuisine,
                'avg_delivery_time': round(avg_delivery_time, 1),
                'avg_rating_given': round(avg_rating_given, 1),
                'days_since_last_order': days_since_last_order,
                'churn_probability': round(churn_probability, 3),
                'is_premium_member': np.random.random() < 0.15,
                'preferred_payment_method': np.random.choice(['UPI', 'Credit Card', 'Cash', 'Wallet'], 
                                                           p=[0.45, 0.25, 0.20, 0.10]),
                'customer_segment': customer_segment
            })
        
        return pd.DataFrame(data)
    
    def generate_order_data(self, customers_df, n_orders=50000):
        """Generate detailed order data"""
        np.random.seed(42)
        
        orders = []
        for i in range(n_orders):
            customer = customers_df.sample(1).iloc[0]
            
            # Order timing
            order_date = customer['last_order_date'] - timedelta(days=np.random.exponential(15))
            
            # Restaurant selection based on customer preferences
            restaurant = np.random.choice(self.restaurant_chains)
            
            # Order value with some correlation to customer's average
            base_value = customer['avg_order_value']
            order_value = np.random.lognormal(np.log(base_value), 0.3)
            order_value = max(50, min(2000, order_value))
            
            # Delivery details
            delivery_time = np.random.normal(customer['avg_delivery_time'], 8)
            delivery_time = max(10, min(120, delivery_time))
            
            # Order success and rating
            order_successful = np.random.random() < 0.95
            customer_rating = np.random.normal(customer['avg_rating_given'], 0.5) if order_successful else 1
            customer_rating = max(1, min(5, int(customer_rating)))
            
            # Time-based patterns
            hour = order_date.hour
            is_peak_hour = hour in [12, 13, 19, 20, 21]
            is_weekend = order_date.weekday() >= 5
            
            # Surge pricing
            surge_multiplier = 1.0
            if is_peak_hour:
                surge_multiplier += np.random.uniform(0.1, 0.3)
            if is_weekend:
                surge_multiplier += np.random.uniform(0.05, 0.15)
            
            final_value = order_value * surge_multiplier
            
            orders.append({
                'order_id': f'ORD_{i:08d}',
                'customer_id': customer['customer_id'],
                'restaurant_name': restaurant,
                'order_date': order_date,
                'order_value': round(final_value, 2),
                'delivery_time': round(delivery_time, 1),
                'customer_rating': customer_rating,
                'order_successful': order_successful,
                'cuisine_type': np.random.choice(self.cuisines),
                'payment_method': customer['preferred_payment_method'],
                'is_peak_hour': is_peak_hour,
                'is_weekend': is_weekend,
                'surge_multiplier': round(surge_multiplier, 2),
                'delivery_fee': round(np.random.uniform(20, 50), 2),
                'discount_applied': round(np.random.uniform(0, 50), 2) if np.random.random() < 0.3 else 0
            })
        
        return pd.DataFrame(orders)
    
    def generate_restaurant_data(self):
        """Generate restaurant and market data"""
        restaurants = []
        for i, chain in enumerate(self.restaurant_chains):
            for city in self.cities:
                restaurants.append({
                    'restaurant_id': f'REST_{i:03d}_{city}',
                    'restaurant_name': f'{chain} - {city}',
                    'city': city,
                    'cuisine_type': np.random.choice(self.cuisines),
                    'avg_rating': round(np.random.normal(4.0, 0.5), 1),
                    'total_orders': np.random.poisson(1000),
                    'avg_delivery_time': round(np.random.normal(30, 8), 1),
                    'is_chain': i < 6,  # First 6 are chains
                    'delivery_radius_km': round(np.random.uniform(3, 8), 1),
                    'min_order_value': round(np.random.uniform(100, 300), 2),
                    'commission_rate': round(np.random.uniform(0.15, 0.25), 3)
                })
        
        return pd.DataFrame(restaurants)
    
    def generate_market_data(self):
        """Generate market and geographic data"""
        market_data = []
        for city in self.cities:
            # Population and economic indicators
            population = np.random.uniform(500000, 5000000)
            gdp_per_capita = np.random.uniform(30000, 150000)
            
            # Zomato market penetration
            market_penetration = np.random.uniform(0.1, 0.4)
            potential_customers = population * market_penetration
            
            # Competition metrics
            competitor_count = np.random.poisson(15)
            market_saturation = min(1.0, competitor_count / 20)
            
            market_data.append({
                'city': city,
                'population': int(population),
                'gdp_per_capita': round(gdp_per_capita, 2),
                'market_penetration': round(market_penetration, 3),
                'potential_customers': int(potential_customers),
                'competitor_count': competitor_count,
                'market_saturation': round(market_saturation, 3),
                'avg_income': round(gdp_per_capita * 0.8, 2),
                'digital_adoption_rate': round(np.random.uniform(0.6, 0.9), 3)
            })
        
        return pd.DataFrame(market_data)

def main():
    """Generate all datasets"""
    print("Generating Zomato datasets...")
    
    generator = ZomatoDataGenerator()
    
    # Generate datasets
    print(" Creating customer data...")
    customers_df = generator.generate_customer_data(10000)
    
    print(" Creating order data...")
    orders_df = generator.generate_order_data(customers_df, 50000)
    
    print(" Creating restaurant data...")
    restaurants_df = generator.generate_restaurant_data()
    
    print(" Creating market data...")
    market_df = generator.generate_market_data()
    
    # Save datasets
    os.makedirs('data/raw', exist_ok=True)
    
    customers_df.to_csv('data/raw/customers.csv', index=False)
    orders_df.to_csv('data/raw/orders.csv', index=False)
    restaurants_df.to_csv('data/raw/restaurants.csv', index=False)
    market_df.to_csv('data/raw/market_data.csv', index=False)
    
    print(" Data generation complete!")
    print(f" Generated {len(customers_df)} customers, {len(orders_df)} orders, {len(restaurants_df)} restaurants")
    
    # Display sample data
    print("\n Sample Customer Data:")
    print(customers_df.head())
    
    print("\n Sample Order Data:")
    print(orders_df.head())
    
    return customers_df, orders_df, restaurants_df, market_df

if __name__ == "__main__":
    main()
