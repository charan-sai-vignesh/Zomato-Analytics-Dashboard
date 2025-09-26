"""
Advanced Visualization Module for Zomato Analytics
"""

import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import matplotlib.pyplot as plt
import seaborn as sns
import folium
from folium import plugins
import warnings
warnings.filterwarnings('ignore')

class ZomatoVisualizations:
    def __init__(self):
        self.colors = {
            'primary': '#FF6B35',
            'secondary': '#1f77b4',
            'success': '#2ca02c',
            'warning': '#ff7f0e',
            'danger': '#d62728',
            'info': '#17a2b8'
        }
    
    def create_customer_segmentation_chart(self, customers_df):
        """Create customer segmentation visualization"""
        # RFM Analysis
        customers_df['recency'] = customers_df['days_since_last_order']
        customers_df['frequency'] = customers_df['total_orders']
        customers_df['monetary'] = customers_df['total_spent']
        
        # Create RFM scores
        customers_df['r_score'] = pd.qcut(customers_df['recency'], 5, labels=[5,4,3,2,1], duplicates='drop')
        customers_df['f_score'] = pd.qcut(customers_df['frequency'], 5, labels=[1,2,3,4,5], duplicates='drop')
        customers_df['m_score'] = pd.qcut(customers_df['monetary'], 5, labels=[1,2,3,4,5], duplicates='drop')
        
        # Create segments
        def segment_customers(row):
            if row['r_score'] >= 4 and row['f_score'] >= 4 and row['m_score'] >= 4:
                return 'Champions'
            elif row['r_score'] >= 3 and row['f_score'] >= 3 and row['m_score'] >= 3:
                return 'Loyal Customers'
            elif row['r_score'] >= 4 and row['f_score'] <= 2:
                return 'New Customers'
            elif row['r_score'] <= 2 and row['f_score'] >= 3 and row['m_score'] >= 3:
                return 'At Risk'
            elif row['r_score'] <= 2 and row['f_score'] <= 2:
                return 'Lost Customers'
            else:
                return 'Potential Loyalists'
        
        customers_df['customer_segment'] = customers_df.apply(segment_customers, axis=1)
        
        # Create visualization
        fig = make_subplots(
            rows=2, cols=2,
            subplot_titles=('Customer Segments', 'RFM Distribution', 'Segment Revenue', 'Segment Characteristics'),
            specs=[[{"type": "pie"}, {"type": "scatter3d"}],
                   [{"type": "bar"}, {"type": "bar"}]]
        )
        
        # Pie chart for segments
        segment_counts = customers_df['customer_segment'].value_counts()
        fig.add_trace(
            go.Pie(labels=segment_counts.index, values=segment_counts.values, name="Segments"),
            row=1, col=1
        )
        
        # 3D scatter for RFM
        fig.add_trace(
            go.Scatter3d(
                x=customers_df['recency'],
                y=customers_df['frequency'],
                z=customers_df['monetary'],
                mode='markers',
                marker=dict(
                    size=5,
                    color=customers_df['monetary'],
                    colorscale='Viridis',
                    opacity=0.6
                ),
                text=customers_df['customer_segment'],
                name="RFM Analysis"
            ),
            row=1, col=2
        )
        
        # Revenue by segment
        segment_revenue = customers_df.groupby('customer_segment')['total_spent'].sum().sort_values(ascending=True)
        fig.add_trace(
            go.Bar(x=segment_revenue.values, y=segment_revenue.index, orientation='h', name="Revenue"),
            row=2, col=1
        )
        
        # Segment characteristics
        segment_metrics = customers_df.groupby('customer_segment').agg({
            'total_orders': 'mean',
            'avg_order_value': 'mean',
            'days_since_last_order': 'mean'
        }).round(2)
        
        fig.add_trace(
            go.Bar(x=segment_metrics.index, y=segment_metrics['total_orders'], name="Avg Orders"),
            row=2, col=2
        )
        
        fig.update_layout(height=800, title_text="Customer Segmentation Analysis", showlegend=False)
        
        return fig
    
    def create_revenue_analysis_chart(self, orders_df):
        """Create comprehensive revenue analysis"""
        # Prepare data
        orders_df['hour'] = orders_df['order_date'].dt.hour
        orders_df['day_of_week'] = orders_df['order_date'].dt.day_name()
        orders_df['month'] = orders_df['order_date'].dt.month
        
        # Create subplots
        fig = make_subplots(
            rows=3, cols=2,
            subplot_titles=('Revenue Trend', 'Hourly Revenue Pattern', 'Weekly Revenue Pattern',
                           'Order Value Distribution', 'Revenue by Restaurant', 'Peak Hours Analysis'),
            specs=[[{"type": "scatter"}, {"type": "bar"}],
                   [{"type": "bar"}, {"type": "histogram"}],
                   [{"type": "bar"}, {"type": "bar"}]]
        )
        
        # Daily revenue trend
        daily_revenue = orders_df.groupby(orders_df['order_date'].dt.date)['order_value'].sum().reset_index()
        fig.add_trace(
            go.Scatter(x=daily_revenue['order_date'], y=daily_revenue['order_value'],
                      mode='lines+markers', name='Daily Revenue'),
            row=1, col=1
        )
        
        # Hourly revenue pattern
        hourly_revenue = orders_df.groupby('hour')['order_value'].sum()
        fig.add_trace(
            go.Bar(x=hourly_revenue.index, y=hourly_revenue.values, name='Hourly Revenue'),
            row=1, col=2
        )
        
        # Weekly revenue pattern
        weekly_revenue = orders_df.groupby('day_of_week')['order_value'].sum()
        fig.add_trace(
            go.Bar(x=weekly_revenue.index, y=weekly_revenue.values, name='Weekly Revenue'),
            row=2, col=1
        )
        
        # Order value distribution
        fig.add_trace(
            go.Histogram(x=orders_df['order_value'], nbinsx=30, name='Order Value Distribution'),
            row=2, col=2
        )
        
        # Revenue by restaurant
        restaurant_revenue = orders_df.groupby('restaurant_name')['order_value'].sum().sort_values(ascending=True).tail(10)
        fig.add_trace(
            go.Bar(x=restaurant_revenue.values, y=restaurant_revenue.index, orientation='h', name='Restaurant Revenue'),
            row=3, col=1
        )
        
        # Peak hours analysis
        peak_hours = orders_df[orders_df['is_peak_hour'] == True]['hour'].value_counts().sort_index()
        fig.add_trace(
            go.Bar(x=peak_hours.index, y=peak_hours.values, name='Peak Hours'),
            row=3, col=2
        )
        
        fig.update_layout(height=1200, title_text="Revenue Analysis Dashboard", showlegend=False)
        
        return fig
    
    def create_geographic_analysis_map(self, customers_df, orders_df, market_data):
        """Create geographic analysis map"""
        # Prepare data
        city_analysis = orders_df.groupby('customer_id').first().merge(
            customers_df[['customer_id', 'city']], on='customer_id'
        ).groupby('city').agg({
            'order_value': ['count', 'sum', 'mean'],
            'delivery_time': 'mean',
            'customer_rating': 'mean'
        }).round(2)
        
        city_analysis.columns = ['Total_Orders', 'Total_Revenue', 'Avg_Order_Value', 'Avg_Delivery_Time', 'Avg_Rating']
        city_analysis = city_analysis.merge(market_data.set_index('city'), left_index=True, right_index=True)
        
        # Create map
        m = folium.Map(location=[20.5937, 78.9629], zoom_start=5)
        
        # Add city markers
        for city in city_analysis.index:
            # Get city coordinates (simplified - would use actual coordinates)
            coords = {
                'Mumbai': [19.0760, 72.8777],
                'Delhi': [28.7041, 77.1025],
                'Bangalore': [12.9716, 77.5946],
                'Chennai': [13.0827, 80.2707],
                'Kolkata': [22.5726, 88.3639],
                'Hyderabad': [17.3850, 78.4867],
                'Pune': [18.5204, 73.8567],
                'Ahmedabad': [23.0225, 72.5714]
            }
            
            if city in coords:
                lat, lon = coords[city]
                
                # Create popup content
                popup_content = f"""
                <b>{city}</b><br>
                Revenue: ₹{city_analysis.loc[city, 'Total_Revenue']:,.0f}<br>
                Orders: {city_analysis.loc[city, 'Total_Orders']:,}<br>
                Avg Order Value: ₹{city_analysis.loc[city, 'Avg_Order_Value']:.0f}<br>
                Market Penetration: {city_analysis.loc[city, 'market_penetration']:.1%}<br>
                Population: {city_analysis.loc[city, 'population']:,}
                """
                
                # Color based on revenue
                revenue = city_analysis.loc[city, 'Total_Revenue']
                if revenue > 1000000:
                    color = 'red'
                elif revenue > 500000:
                    color = 'orange'
                else:
                    color = 'green'
                
                folium.CircleMarker(
                    location=[lat, lon],
                    radius=revenue / 50000,
                    popup=popup_content,
                    color=color,
                    fill=True,
                    fillColor=color,
                    fillOpacity=0.6
                ).add_to(m)
        
        return m
    
    def create_customer_behavior_analysis(self, customers_df, orders_df):
        """Create customer behavior analysis charts"""
        # Prepare data
        behavior_data = orders_df.groupby('customer_id').agg({
            'order_value': ['mean', 'std', 'count'],
            'delivery_time': 'mean',
            'customer_rating': 'mean',
            'order_successful': 'mean',
            'is_peak_hour': 'mean',
            'is_weekend': 'mean'
        }).round(3)
        
        behavior_data.columns = ['avg_order_value', 'std_order_value', 'total_orders',
                                'avg_delivery_time', 'avg_rating', 'success_rate',
                                'peak_hour_ratio', 'weekend_ratio']
        
        behavior_data = behavior_data.merge(
            customers_df[['customer_id', 'age', 'total_spent', 'churn_probability']],
            left_index=True, right_on='customer_id'
        )
        
        # Create subplots
        fig = make_subplots(
            rows=2, cols=3,
            subplot_titles=('Order Value vs Age', 'Delivery Time vs Satisfaction', 'Peak Hour Usage',
                           'Weekend vs Weekday Orders', 'Churn Probability Distribution', 'Success Rate Analysis'),
            specs=[[{"type": "scatter"}, {"type": "scatter"}, {"type": "histogram"}],
                   [{"type": "bar"}, {"type": "histogram"}, {"type": "scatter"}]]
        )
        
        # Order value vs age
        fig.add_trace(
            go.Scatter(x=behavior_data['age'], y=behavior_data['avg_order_value'],
                      mode='markers', name='Order Value vs Age',
                      marker=dict(color=behavior_data['churn_probability'], colorscale='Reds')),
            row=1, col=1
        )
        
        # Delivery time vs satisfaction
        fig.add_trace(
            go.Scatter(x=behavior_data['avg_delivery_time'], y=behavior_data['avg_rating'],
                      mode='markers', name='Delivery Time vs Rating',
                      marker=dict(color=behavior_data['total_spent'], colorscale='Viridis')),
            row=1, col=2
        )
        
        # Peak hour usage
        fig.add_trace(
            go.Histogram(x=behavior_data['peak_hour_ratio'], nbinsx=20, name='Peak Hour Usage'),
            row=1, col=3
        )
        
        # Weekend vs weekday
        weekend_ratio = behavior_data['weekend_ratio'].mean()
        weekday_ratio = 1 - weekend_ratio
        
        fig.add_trace(
            go.Bar(x=['Weekday', 'Weekend'], y=[weekday_ratio, weekend_ratio], name='Order Timing'),
            row=2, col=1
        )
        
        # Churn probability distribution
        fig.add_trace(
            go.Histogram(x=behavior_data['churn_probability'], nbinsx=20, name='Churn Probability'),
            row=2, col=2
        )
        
        # Success rate analysis
        fig.add_trace(
            go.Scatter(x=behavior_data['success_rate'], y=behavior_data['total_spent'],
                      mode='markers', name='Success Rate vs Spending',
                      marker=dict(color=behavior_data['churn_probability'], colorscale='Reds')),
            row=2, col=3
        )
        
        fig.update_layout(height=800, title_text="Customer Behavior Analysis", show_legend=False)
        
        return fig
    
    def create_business_metrics_dashboard(self, customers_df, orders_df):
        """Create business metrics dashboard"""
        # Calculate key metrics
        total_revenue = orders_df['order_value'].sum()
        total_orders = len(orders_df)
        avg_order_value = orders_df['order_value'].mean()
        unique_customers = orders_df['customer_id'].nunique()
        
        # Customer retention
        retention_rate = (customers_df['days_since_last_order'] <= 30).mean()
        churn_rate = (customers_df['churn_probability'] > 0.5).mean()
        
        # Create metrics cards
        fig = make_subplots(
            rows=2, cols=3,
            subplot_titles=('Revenue Trend', 'Order Volume', 'Customer Metrics',
                           'Retention Analysis', 'Churn Analysis', 'Performance Summary'),
            specs=[[{"type": "scatter"}, {"type": "bar"}, {"type": "indicator"}],
                   [{"type": "pie"}, {"type": "bar"}, {"type": "table"}]]
        )
        
        # Revenue trend
        daily_revenue = orders_df.groupby(orders_df['order_date'].dt.date)['order_value'].sum().reset_index()
        fig.add_trace(
            go.Scatter(x=daily_revenue['order_date'], y=daily_revenue['order_value'],
                      mode='lines+markers', name='Revenue Trend'),
            row=1, col=1
        )
        
        # Order volume
        hourly_orders = orders_df.groupby(orders_df['order_date'].dt.hour)['order_id'].count()
        fig.add_trace(
            go.Bar(x=hourly_orders.index, y=hourly_orders.values, name='Hourly Orders'),
            row=1, col=2
        )
        
        # Customer metrics gauge
        fig.add_trace(
            go.Indicator(
                mode="gauge+number+delta",
                value=retention_rate * 100,
                domain={'x': [0, 1], 'y': [0, 1]},
                title={'text': "Retention Rate (%)"},
                gauge={
                    'axis': {'range': [None, 100]},
                    'bar': {'color': "darkblue"},
                    'steps': [
                        {'range': [0, 50], 'color': "lightgray"},
                        {'range': [50, 80], 'color': "yellow"},
                        {'range': [80, 100], 'color': "green"}
                    ],
                    'threshold': {
                        'line': {'color': "red", 'width': 4},
                        'thickness': 0.75,
                        'value': 90
                    }
                }
            ),
            row=1, col=3
        )
        
        # Retention analysis
        retention_data = {
            'Retained': retention_rate,
            'Churned': churn_rate,
            'At Risk': 1 - retention_rate - churn_rate
        }
        fig.add_trace(
            go.Pie(labels=list(retention_data.keys()), values=list(retention_data.values()),
                   name="Retention Analysis"),
            row=2, col=1
        )
        
        # Churn analysis
        churn_by_segment = customers_df.groupby('customer_segment')['churn_probability'].mean().sort_values(ascending=True)
        fig.add_trace(
            go.Bar(x=churn_by_segment.index, y=churn_by_segment.values, name='Churn by Segment'),
            row=2, col=2
        )
        
        # Performance summary table
        summary_data = [
            ['Total Revenue', f'₹{total_revenue:,.0f}'],
            ['Total Orders', f'{total_orders:,}'],
            ['Avg Order Value', f'₹{avg_order_value:.0f}'],
            ['Active Customers', f'{unique_customers:,}'],
            ['Retention Rate', f'{retention_rate:.1%}'],
            ['Churn Rate', f'{churn_rate:.1%}']
        ]
        
        fig.add_trace(
            go.Table(
                header=dict(values=['Metric', 'Value'], fill_color='paleturquoise'),
                cells=dict(values=list(zip(*summary_data)), fill_color='lavender')
            ),
            row=2, col=3
        )
        
        fig.update_layout(height=800, title_text="Business Metrics Dashboard", show_legend=False)
        
        return fig
    
    def create_predictive_analysis_chart(self, customers_df, orders_df):
        """Create predictive analysis visualization"""
        # Prepare data for predictions
        # This would use actual ML model predictions in production
        
        # Simulate predictions
        np.random.seed(42)
        customers_df['predicted_clv'] = customers_df['total_spent'] * np.random.uniform(0.8, 1.5, len(customers_df))
        customers_df['predicted_churn'] = np.random.uniform(0, 1, len(customers_df))
        customers_df['predicted_segment'] = np.random.choice(['High Value', 'Medium Value', 'Low Value'], len(customers_df))
        
        # Create subplots
        fig = make_subplots(
            rows=2, cols=2,
            subplot_titles=('CLV Prediction', 'Churn Risk Analysis', 'Segment Predictions', 'Revenue Forecast'),
            specs=[[{"type": "scatter"}, {"type": "histogram"}],
                   [{"type": "pie"}, {"type": "scatter"}]]
        )
        
        # CLV prediction
        fig.add_trace(
            go.Scatter(x=customers_df['total_spent'], y=customers_df['predicted_clv'],
                      mode='markers', name='CLV Prediction',
                      marker=dict(color=customers_df['predicted_churn'], colorscale='Reds')),
            row=1, col=1
        )
        
        # Churn risk analysis
        fig.add_trace(
            go.Histogram(x=customers_df['predicted_churn'], nbinsx=20, name='Churn Risk Distribution'),
            row=1, col=2
        )
        
        # Segment predictions
        segment_counts = customers_df['predicted_segment'].value_counts()
        fig.add_trace(
            go.Pie(labels=segment_counts.index, values=segment_counts.values, name='Predicted Segments'),
            row=2, col=1
        )
        
        # Revenue forecast
        # Simulate future revenue
        future_dates = pd.date_range(start=orders_df['order_date'].max(), periods=30, freq='D')
        future_revenue = np.random.uniform(50000, 100000, 30)
        
        fig.add_trace(
            go.Scatter(x=future_dates, y=future_revenue, mode='lines+markers', name='Revenue Forecast'),
            row=2, col=2
        )
        
        fig.update_layout(height=800, title_text="Predictive Analysis Dashboard", show_legend=False)
        
        return fig

def main():
    """Main function to create all visualizations"""
    # Load data
    customers = pd.read_csv('../data/raw/customers.csv')
    orders = pd.read_csv('../data/raw/orders.csv')
    market_data = pd.read_csv('../data/raw/market_data.csv')
    
    # Convert date columns
    customers['registration_date'] = pd.to_datetime(customers['registration_date'])
    customers['last_order_date'] = pd.to_datetime(customers['last_order_date'])
    orders['order_date'] = pd.to_datetime(orders['order_date'])
    
    # Initialize visualizations
    viz = ZomatoVisualizations()
    
    # Create visualizations
    print("Creating customer segmentation chart...")
    seg_chart = viz.create_customer_segmentation_chart(customers)
    seg_chart.show()
    
    print("Creating revenue analysis chart...")
    revenue_chart = viz.create_revenue_analysis_chart(orders)
    revenue_chart.show()
    
    print("Creating geographic analysis map...")
    geo_map = viz.create_geographic_analysis_map(customers, orders, market_data)
    geo_map.save('geographic_analysis.html')
    
    print("Creating customer behavior analysis...")
    behavior_chart = viz.create_customer_behavior_analysis(customers, orders)
    behavior_chart.show()
    
    print("Creating business metrics dashboard...")
    metrics_chart = viz.create_business_metrics_dashboard(customers, orders)
    metrics_chart.show()
    
    print("Creating predictive analysis chart...")
    predictive_chart = viz.create_predictive_analysis_chart(customers, orders)
    predictive_chart.show()
    
    print("✅ All visualizations created successfully!")

if __name__ == "__main__":
    main()
