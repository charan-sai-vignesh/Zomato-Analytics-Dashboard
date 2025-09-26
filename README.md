# Zomato Analytics Dashboard

A comprehensive data analytics dashboard for Zomato food delivery platform analysis.

## Features

- **Customer Analytics**: Customer segmentation, behavior patterns, and demographics
- **Order Analysis**: Order patterns, delivery performance, and revenue insights
- **Geographic Analysis**: City-wise performance and market penetration
- **Predictive Modeling**: Customer churn prediction and business forecasting
- **Interactive Visualizations**: Dynamic charts and maps using Plotly

## Project Structure

```
├── dashboard/
│   └── app.py              # Streamlit dashboard
├── src/
│   ├── data_processing.py  # Data generation script
│   ├── models/
│   │   └── ml_models.py    # Machine learning models
│   └── visualizations.py   # Visualization functions
├── data/
│   └── raw/                # Generated CSV datasets
├── notebooks/              # Jupyter notebooks for analysis
├── reports/                # Analysis reports
└── requirements.txt        # Python dependencies
```

## Quick Start

1. **Generate Data**:
   ```bash
   python src/data_processing.py
   ```

2. **Run Dashboard**:
   ```bash
   streamlit run dashboard/app.py
   ```

3. **Access Dashboard**: Open http://localhost:8501

## Data Generated

- **10,000 customers** with demographics and behavior patterns
- **50,000 orders** with detailed transaction data
- **80 restaurants** across 8 major Indian cities
- **Market data** for geographic analysis

## Technologies Used

- **Streamlit** - Web dashboard framework
- **Pandas** - Data manipulation
- **Plotly** - Interactive visualizations
- **Scikit-learn** - Machine learning
- **Folium** - Geographic mapping

## Deployment

This project is deployed on Streamlit Cloud and accessible at: [https://zomato-analytics-dashboard-5h9s9bvmo5fquzxvaj2ejj.streamlit.app/]

## Author


Zomato Product Analyst Project
