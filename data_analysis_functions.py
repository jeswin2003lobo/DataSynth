''' This file contains all the functions that are used in the main file. 
This is so as to reduce the clutter in the main file and isolate the core functionalites of the application in seprate file
'''

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from collections import Counter
import plotly.express as px

# Function to load the csv data to a dataframe
@st.cache_data
def load_data(file):
    return pd.read_csv(file)

# Function to find categorical and numerical columns/variables in dataset
def categorical_numerical(df):
    num_columns,cat_columns = [],[]
    for col in df.columns:
        if len(df[col].unique()) <= 30 or df[col].dtype== np.object_:
            cat_columns.append(col.strip())

        else:
            num_columns.append(col.strip())

    return num_columns,cat_columns


# Function to display dataset overview
def display_dataset_overview(df,cat_columns,num_columns):
    
    display_rows = st.slider("Display Rows", 1, len(df), len(df) if len(df) < 20 else 20)

    st.write(df.head(display_rows))

    st.subheader("2. Dataset Overview")
    st.write(f"**Rows:** {df.shape[0]}")
    st.write(f"**Columns:** {df.shape[1]}")
    st.write(f"**Duplicates:** {df.shape[0] - df.drop_duplicates().shape[0]}")
    st.write(f"**Categorical Columns:** {len(cat_columns)}")
    st.write(cat_columns)
    st.write(f"**Numerical Columns:** {len(num_columns)}")
    st.write(num_columns)
    

# Function to find the missing values in the dataset
def display_missing_values(df):
    missing_count = df.isnull().sum()
    missing_percentage = (missing_count / len(df)) * 100
    missing_data = pd.DataFrame({'Missing Count': missing_count, 'Missing Percentage': missing_percentage})
    missing_data = missing_data[missing_data['Missing Count'] > 0].sort_values(by='Missing Count', ascending=False)
    if not missing_data.empty:
        st.write("Missing Data Summary:")
        st.write(missing_data)

    else:
        st.info("No Missing Value present in the Dataset")

# Function to display basic statistics and visualizations about the dataset
def display_statistics_visualization(df,cat_columns,num_columns):
    st.write("Summary Statistics for Numerical Columns")

    if len(num_columns)!=0:
        num_df = df[num_columns]
        st.write(num_df.describe())

    else:
        st.info("The dataset does not have any numerical columns")

    
    st.write("Statistics for Categorical Columns")
    if len(cat_columns)!=0:
        num_cat_columns = st.number_input("Select the number of categorical columns to visualize:",min_value=1,max_value=len(cat_columns))
        selected_cat_columns = st.multiselect("Select the Categorical Columns for bar chart",cat_columns,cat_columns[:num_cat_columns])

        for column in selected_cat_columns:
            st.write(f"**{column}**")
            value_counts = df[column].value_counts()
            st.bar_chart(value_counts)

            # display the value count in tabular format
            st.write(f"Value Count for {column}")
            value_counts_table = df[column].value_counts().reset_index()
            value_counts_table.columns = ['Value','Count']
            st.write(value_counts_table)

    else:
        st.info("The dataset does not have any categorical columns")

# Funciton to display the datatypes
def display_data_types(df):

    data_types_df = pd.DataFrame({'Data Type':df.dtypes})
    st.write(data_types_df)

# Function to search for a particular column or particular datatype in the dataset
def search_column(df):
    search_query = st.text_input("Search for a column:")

    selected_data_type = st.selectbox("Filter by Data Type:", ['All'] + df.dtypes.unique().tolist())

    # Apply filters to the DataFrame
    filtered_df = df.copy()

    # Filter by search query
    if search_query:
        filtered_df = filtered_df.loc[:, filtered_df.columns.str.contains(search_query, case=False)]

    # Filter by data type
    if selected_data_type != 'All':
        filtered_df = filtered_df.select_dtypes(include=[selected_data_type])

    # Display the filtered DataFrame
    st.write(filtered_df)



## FUNCTIONS FOR TAB2: Data Exploration and Visualization
@st.cache_data
def _create_distribution_plot(_df, feature, plot_type):
    if plot_type == 'Histogram':
        fig = px.histogram(_df, x=feature, title=f'Histogram of {feature}')
    elif plot_type == 'Scatter Plot':
        fig = px.scatter(_df, x=feature, y=feature, title=f'Scatter plot of {feature}')
    elif plot_type == 'Density Plot':
        fig = px.density_contour(_df, x=feature, title=f'Density plot of {feature}')
    else:  # Box Plot
        fig = px.box(_df, y=feature, title=f'Box plot of {feature}')
    return fig

def display_individual_feature_distribution(df, num_columns):
    st.subheader("Analyze Individual Feature Distribution")
    st.markdown("Here, you can explore individual numerical features, visualize their distributions, and analyze relationships between features.")

    if not num_columns:
        st.info("The dataset does not have any numerical columns")
        return

    st.write("#### Understanding Numerical Features")
    feature = st.selectbox(label="Select Numerical Feature", options=num_columns, index=0)

    # Display summary statistics
    df_description = df.describe()
    null_count = df[feature].isnull().sum()
    st.write(f"Count: {df_description[feature]['count']}")
    st.write(f"Missing Count: {null_count}")
    st.write(f"Mean: {df_description[feature]['mean']:.2f}")
    st.write(f"Standard Deviation: {df_description[feature]['std']:.2f}")
    st.write(f"Minimum: {df_description[feature]['min']:.2f}")
    st.write(f"Maximum: {df_description[feature]['max']:.2f}")

    # Create plots for distribution
    st.subheader("Distribution Plots")
    plot_type = st.selectbox(label="Select Plot Type", options=['Histogram', 'Scatter Plot', 'Density Plot', 'Box Plot'])

    fig = _create_distribution_plot(df, feature, plot_type)
    st.plotly_chart(fig, use_container_width=True)

@st.cache_data
def _create_scatter_plot(_df, x_feature, y_feature):
    return px.scatter(_df, x=x_feature, y=y_feature, title=f'Scatter Plot: {x_feature} vs {y_feature}')

def display_scatter_plot_of_two_numeric_features(df, num_columns):
    if len(num_columns) < 2:
        st.info("Requires at least two numerical columns for scatter plots.")
        return
    
    x_feature = st.selectbox(label="Select X-Axis Feature", options=num_columns, index=0)
    y_feature = st.selectbox(label="Select Y-Axis Feature", options=num_columns, index=1)

    scatter_fig = _create_scatter_plot(df, x_feature, y_feature)
    st.plotly_chart(scatter_fig, use_container_width=True)

@st.cache_data
def _create_categorical_plot(_df, categorical_feature, plot_type, second_feature=None):
    if plot_type == "Bar Chart":
        return px.bar(_df, x=categorical_feature, title=f"Bar Chart of {categorical_feature}")
    if plot_type == "Pie Chart":
        return px.pie(_df, names=categorical_feature, title=f"Pie Chart of {categorical_feature}")
    if plot_type == "Stacked Bar Chart":
        return px.bar(_df, x=categorical_feature, color=second_feature, title=f"Stacked Bar Chart of {categorical_feature} by {second_feature}")
    return None

def categorical_variable_analysis(df, cat_columns):
    categorical_feature = st.selectbox(label="Select Categorical Feature", options=cat_columns)
    categorical_plot_type = st.selectbox(label="Select Plot Type", options=["Bar Chart", "Pie Chart", "Stacked Bar Chart", "Frequency Count"])
    
    if categorical_plot_type == "Frequency Count":
        st.write(f"Frequency Count for {categorical_feature}:")
        st.write(df[categorical_feature].value_counts())
    else:
        second_categorical_feature = None
        if categorical_plot_type == "Stacked Bar Chart":
            st.write("Select a second categorical feature for stacking")
            second_categorical_feature = st.selectbox(label="Select Second Categorical Feature", options=[c for c in cat_columns if c != categorical_feature])

        fig = _create_categorical_plot(df, categorical_feature, categorical_plot_type, second_categorical_feature)
        if fig:
            st.plotly_chart(fig, use_container_width=True)

@st.cache_data
def _create_scatter_matrix(_df, dimensions):
    return px.scatter_matrix(_df, dimensions=dimensions, title="Scatter Plot Matrix")

@st.cache_data
def _create_pair_plot(_df, features):
    return sns.pairplot(_df[features])

@st.cache_data
def _create_correlation_heatmap(_df, features):
    fig, ax = plt.subplots(figsize=(10, 6))
    correlation_matrix = _df[features].corr()
    sns.heatmap(correlation_matrix, annot=True, cmap="viridis", linewidths=0.5, ax=ax)
    ax.set_title("Correlation Heatmap")
    return fig

def feature_exploration_numerical_variables(df, num_columns):
    selected_features = st.multiselect("Select Features for Exploration:", num_columns, default=num_columns[:2] if len(num_columns) >= 2 else num_columns, key="feature_exploration")

    if len(selected_features) < 2:
        st.warning("Please select at least two numerical features for exploration.")
    else:
        st.subheader("Explore Relationships Between Features")

        if st.button("Generate Scatter Plot Matrix"):
            fig = _create_scatter_matrix(df, selected_features)
            st.plotly_chart(fig, use_container_width=True)

        if st.button("Generate Pair Plot"):
            fig = _create_pair_plot(df, selected_features)
            st.pyplot(fig)

        if st.button("Generate Correlation Heatmap"):
            fig = _create_correlation_heatmap(df, selected_features)
            st.pyplot(fig)

@st.cache_data
def _create_cat_num_plot(_df, cat_feature, num_feature):
    grouped_data = _df.groupby(cat_feature)[num_feature].mean().reset_index()
    return px.bar(grouped_data, x=cat_feature, y=num_feature, title=f"Mean of {num_feature} by {cat_feature}")

def categorical_numerical_variable_analysis(df, cat_columns, num_columns):
    categorical_feature_1 = st.selectbox(label="Categorical Feature", options=cat_columns)
    numerical_feature_1 = st.selectbox(label="Numerical Feature", options=num_columns)

    st.subheader("Relationship between Categorical and Numerical Variables")
    fig = _create_cat_num_plot(df, categorical_feature_1, numerical_feature_1)
    st.plotly_chart(fig, use_container_width=True)
