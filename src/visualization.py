import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go

# Custom color palette matching the modern financial dashboard theme
COLOR_GOOD = "#10B981"  # Emerald green
COLOR_BAD = "#EF4444"   # Crimson red
COLOR_NEUTRAL = "#3B82F6" # Royal Blue
COLOR_BG = "#1F2937"    # Dark slate card bg
COLOR_GRID = "#374151"  # Subtle grey for grid lines

def plot_class_distribution(df):
    """
    Plots the target variable class distribution using a Plotly Pie Chart.
    """
    counts = df["Creditworthy"].value_counts().reset_index()
    counts.columns = ["Credit Status", "Count"]
    
    fig = px.pie(
        counts, 
        values="Count", 
        names="Credit Status",
        color="Credit Status",
        color_discrete_map={"Good Credit": COLOR_GOOD, "Bad Credit": COLOR_BAD},
        hole=0.4,
        title="Creditworthiness Distribution"
    )
    
    fig.update_traces(textinfo="percent+label", pull=[0, 0.05], hovertemplate="<b>%{label}</b><br>Count: %{value}<br>Ratio: %{percent}")
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#E5E7EB"),
        title_font=dict(size=16, color="#E5E7EB"),
        legend=dict(font=dict(color="#E5E7EB"))
    )
    return fig

def plot_income_distribution(df):
    """
    Plots Annual Income distribution split by Creditworthy status.
    """
    fig = px.histogram(
        df,
        x="Annual_Income",
        color="Creditworthy",
        color_discrete_map={"Good Credit": COLOR_GOOD, "Bad Credit": COLOR_BAD},
        marginal="box",
        barmode="overlay",
        opacity=0.7,
        nbins=50,
        title="Annual Income Distribution"
    )
    
    fig.update_layout(
        xaxis_title="Annual Income ($)",
        yaxis_title="Count",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#E5E7EB"),
        title_font=dict(size=16, color="#E5E7EB"),
        xaxis=dict(gridcolor=COLOR_GRID, linecolor=COLOR_GRID),
        yaxis=dict(gridcolor=COLOR_GRID, linecolor=COLOR_GRID)
    )
    return fig

def plot_debt_distribution(df):
    """
    Plots Debt distribution box plot split by Creditworthy status.
    """
    fig = px.box(
        df,
        y="Debt",
        x="Creditworthy",
        color="Creditworthy",
        color_discrete_map={"Good Credit": COLOR_GOOD, "Bad Credit": COLOR_BAD},
        title="Debt Distribution by Credit Status"
    )
    
    fig.update_layout(
        xaxis_title="Credit Status",
        yaxis_title="Total Debt ($)",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#E5E7EB"),
        title_font=dict(size=16, color="#E5E7EB"),
        xaxis=dict(gridcolor=COLOR_GRID, linecolor=COLOR_GRID),
        yaxis=dict(gridcolor=COLOR_GRID, linecolor=COLOR_GRID),
        showlegend=False
    )
    return fig

def plot_correlation_heatmap(df):
    """
    Calculates and plots a correlation heatmap of numerical features.
    """
    # Select a subset of numerical columns for better readability
    cols_to_corr = [
        "Age", "Annual_Income", "Savings", "Debt", "Loan_Amount", 
        "Credit_History_Length", "Previous_Defaults", "Late_Payments", 
        "Credit_Card_Utilization", "Payment_History_Score"
    ]
    
    # Check if they exist in df
    cols_present = [c for c in cols_to_corr if c in df.columns]
    
    corr_matrix = df[cols_present].corr()
    
    fig = go.Figure(data=go.Heatmap(
        z=corr_matrix.values,
        x=corr_matrix.columns,
        y=corr_matrix.index,
        colorscale="RdBu",
        zmin=-1,
        zmax=1,
        hovertemplate="Feature 1: %{y}<br>Feature 2: %{x}<br>Correlation: %{z:.4f}<extra></extra>"
    ))
    
    fig.update_layout(
        title="Key Features Correlation Matrix",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#E5E7EB"),
        title_font=dict(size=16, color="#E5E7EB"),
        xaxis=dict(tickangle=-45),
        height=500
    )
    return fig

def plot_loan_amount_histogram(df):
    """
    Plots a histogram of requested loan amounts.
    """
    fig = px.histogram(
        df,
        x="Loan_Amount",
        color_discrete_sequence=[COLOR_NEUTRAL],
        opacity=0.8,
        nbins=40,
        title="Requested Loan Amount Distribution"
    )
    
    fig.update_layout(
        xaxis_title="Loan Amount ($)",
        yaxis_title="Count",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#E5E7EB"),
        title_font=dict(size=16, color="#E5E7EB"),
        xaxis=dict(gridcolor=COLOR_GRID, linecolor=COLOR_GRID),
        yaxis=dict(gridcolor=COLOR_GRID, linecolor=COLOR_GRID)
    )
    return fig

def plot_payment_history_distribution(df):
    """
    Plots Payment History Score (e.g. FICO score equivalents) split by Creditworthy status.
    """
    fig = px.violin(
        df,
        y="Payment_History_Score",
        x="Creditworthy",
        color="Creditworthy",
        color_discrete_map={"Good Credit": COLOR_GOOD, "Bad Credit": COLOR_BAD},
        box=True,
        points="all",
        title="Payment History Score Distribution"
    )
    
    fig.update_layout(
        xaxis_title="Credit Status",
        yaxis_title="Payment History Score (300-850)",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#E5E7EB"),
        title_font=dict(size=16, color="#E5E7EB"),
        xaxis=dict(gridcolor=COLOR_GRID, linecolor=COLOR_GRID),
        yaxis=dict(gridcolor=COLOR_GRID, linecolor=COLOR_GRID),
        showlegend=False
    )
    return fig

def plot_plotly_feature_importance(importances, feature_names):
    """
    Plots model feature importances as a horizontal Plotly bar chart.
    """
    df_fi = pd.DataFrame({
        "Feature": feature_names,
        "Importance": importances
    }).sort_values(by="Importance", ascending=True).tail(12)
    
    fig = px.bar(
        df_fi,
        y="Feature",
        x="Importance",
        orientation="h",
        title="Top 12 Features Importance (Champion Model)",
        color="Importance",
        color_continuous_scale="viridis"
    )
    
    fig.update_layout(
        xaxis_title="Importance Score",
        yaxis_title="Feature",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#E5E7EB"),
        title_font=dict(size=16, color="#E5E7EB"),
        coloraxis_showscale=False,
        xaxis=dict(gridcolor=COLOR_GRID, linecolor=COLOR_GRID),
        yaxis=dict(gridcolor=COLOR_GRID, linecolor=COLOR_GRID)
    )
    return fig

def plot_probability_gauge(prob_good):
    """
    Plots a creditworthiness probability gauge chart.
    """
    # 0 to 100
    score = prob_good * 100
    
    # Determine credit category text
    if score >= 85:
        category = "EXCELLENT"
        color = COLOR_GOOD
    elif score >= 70:
        category = "GOOD"
        color = "#10B981" # green
    elif score >= 50:
        category = "FAIR"
        color = "#F59E0B" # yellow-orange
    else:
        category = "POOR"
        color = COLOR_BAD
        
    fig = go.Figure(go.Indicator(
        mode = "gauge+number",
        value = score,
        domain = {'x': [0, 1], 'y': [0, 1]},
        title = {'text': f"Creditworthiness Rating: {category}", 'font': {'size': 18, 'color': '#E5E7EB'}},
        gauge = {
            'axis': {'range': [0, 100], 'tickwidth': 1, 'tickcolor': "#E5E7EB"},
            'bar': {'color': color},
            'bgcolor': "white",
            'borderwidth': 2,
            'bordercolor': "gray",
            'steps': [
                {'range': [0, 50], 'color': 'rgba(239, 68, 68, 0.15)'},
                {'range': [50, 70], 'color': 'rgba(245, 158, 11, 0.15)'},
                {'range': [70, 85], 'color': 'rgba(16, 185, 129, 0.15)'},
                {'range': [85, 100], 'color': 'rgba(16, 185, 129, 0.3)'}
            ],
            'threshold': {
                'line': {'color': "white", 'width': 4},
                'thickness': 0.75,
                'value': score
            }
        }
    ))
    
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#E5E7EB"),
        height=280,
        margin=dict(l=10, r=10, t=40, b=10)
    )
    return fig
