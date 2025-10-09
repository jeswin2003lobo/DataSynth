''' This file contains all the functions that are used in the main file. 
This is so as to reduce the clutter in the main file and isolate the core functionalites of the application in seprate file
'''

import io
from typing import List

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.express as px
import seaborn as sns
import streamlit as st

# Function to load the csv data to a dataframe
@st.cache_data(show_spinner=False)
def load_data(file_bytes: bytes, file_name: str) -> pd.DataFrame:
    """Load uploaded data supporting CSV and Excel formats."""

    if not file_bytes:
        raise ValueError("Uploaded file is empty.")

    buffer = io.BytesIO(file_bytes)
    suffix = file_name.lower()

    try:
        if suffix.endswith((".xlsx", ".xls")):
            df = pd.read_excel(buffer)
        else:
            df = pd.read_csv(buffer, low_memory=False)
    finally:
        buffer.close()

    if df.empty:
        raise ValueError("Uploaded file contains no data.")

    return df

# Function to find categorical and numerical columns/variables in dataset
def categorical_numerical(df: pd.DataFrame) -> tuple[List[str], List[str]]:
    num_columns: List[str] = []
    cat_columns: List[str] = []

    for col in df.columns:
        column_name = col.strip()
        series = df[col]

        if series.dtype.kind in {"O", "b"}:
            cat_columns.append(column_name)
            continue

        unique_count = series.nunique(dropna=True)
        if unique_count <= 30:
            cat_columns.append(column_name)
        else:
            num_columns.append(column_name)

    return num_columns, cat_columns


# Function to display dataset overview
def display_dataset_overview(df,cat_columns,num_columns):
    if df.empty:
        st.warning("The dataset is empty. Please upload data with rows to explore.")
        return

    max_rows = len(df)
    default_rows = max_rows if max_rows < 20 else 20
    display_rows = st.slider("Display Rows", 1, max_rows, default_rows)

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
        default_count = min(len(cat_columns), 5)
        num_cat_columns = int(
            st.number_input(
                "Select the number of categorical columns to visualize:",
                min_value=1,
                max_value=len(cat_columns),
                value=default_count,
                step=1,
                format="%d",
            )
        )
        suggested_columns = cat_columns[:num_cat_columns]
        selected_cat_columns = st.multiselect(
            "Select the Categorical Columns for bar chart",
            cat_columns,
            suggested_columns,
        )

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

    dtype_options = ['All'] + [str(dtype) for dtype in df.dtypes.unique().tolist()]
    dtype_map = {str(dtype): dtype for dtype in df.dtypes.unique().tolist()}
    selected_label = st.selectbox("Filter by Data Type:", dtype_options)

    # Apply filters to the DataFrame
    filtered_df = df.copy()

    # Filter by search query
    if search_query:
        filtered_df = filtered_df.loc[:, filtered_df.columns.str.contains(search_query, case=False)]

    # Filter by data type
    if selected_label != 'All':
        filtered_df = filtered_df.select_dtypes(include=[dtype_map[selected_label]])

    # Display the filtered DataFrame
    st.write(filtered_df)



## FUNCTIONS FOR TAB2: Data Exploration and Visualization
@st.cache_data
def _create_distribution_plot(_df, feature, plot_type):
    series = _df[feature].dropna()
    if len(series) > 10000:
        series = series.sample(10000, random_state=42)

    sampled_df = pd.DataFrame({feature: series})

    if plot_type == 'Histogram':
        fig = px.histogram(sampled_df, x=feature, title=f'Histogram of {feature}')
    elif plot_type == 'Scatter Plot':
        fig = px.scatter(sampled_df, x=feature, y=feature, title=f'Scatter plot of {feature}')
    elif plot_type == 'Density Plot':
        fig = px.density_heatmap(sampled_df, x=feature, title=f'Density plot of {feature}')
    else:  # Box Plot
        fig = px.box(sampled_df, y=feature, title=f'Box plot of {feature}')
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
    df_description = df[num_columns].describe()
    null_count = df[feature].isnull().sum()
    st.write(f"Count: {df_description[feature]['count']:.0f}")
    st.write(f"Missing Count: {int(null_count)}")
    st.write(f"Mean: {df_description[feature]['mean']:.2f}")
    st.write(f"Standard Deviation: {df_description[feature]['std']:.2f}")
    st.write(f"Minimum: {df_description[feature]['min']:.2f}")
    st.write(f"Maximum: {df_description[feature]['max']:.2f}")

    # Create plots for distribution
    st.subheader("Distribution Plots")
    plot_type = st.selectbox(label="Select Plot Type", options=['Histogram', 'Scatter Plot', 'Density Plot', 'Box Plot'])

    fig = _create_distribution_plot(df, feature, plot_type)
    st.plotly_chart(fig, use_container_width=True, config={"displaylogo": False})

@st.cache_data
def _create_scatter_plot(_df, x_feature, y_feature):
    data = _df[[x_feature, y_feature]].dropna()
    if len(data) > 10000:
        data = data.sample(10000, random_state=42)
    return px.scatter(data, x=x_feature, y=y_feature, title=f'Scatter Plot: {x_feature} vs {y_feature}')

def display_scatter_plot_of_two_numeric_features(df, num_columns):
    if len(num_columns) < 2:
        st.info("Requires at least two numerical columns for scatter plots.")
        return
    
    x_feature = st.selectbox(label="Select X-Axis Feature", options=num_columns, index=0)
    y_feature = st.selectbox(label="Select Y-Axis Feature", options=num_columns, index=1)

    scatter_fig = _create_scatter_plot(df, x_feature, y_feature)
    st.plotly_chart(scatter_fig, use_container_width=True, config={"displaylogo": False})

@st.cache_data
def _create_categorical_plot(_df, categorical_feature, plot_type, second_feature=None):
    if plot_type == "Bar Chart":
        counts = _df[categorical_feature].value_counts().reset_index()
        counts.columns = [categorical_feature, "count"]
        return px.bar(counts, x=categorical_feature, y="count", title=f"Bar Chart of {categorical_feature}")
    if plot_type == "Pie Chart":
        counts = _df[categorical_feature].value_counts().reset_index()
        counts.columns = [categorical_feature, "count"]
        return px.pie(counts, names=categorical_feature, values="count", title=f"Pie Chart of {categorical_feature}")
    if plot_type == "Stacked Bar Chart" and second_feature:
        grouped = _df.groupby([categorical_feature, second_feature]).size().reset_index(name="count")
        return px.bar(grouped, x=categorical_feature, y="count", color=second_feature, title=f"Stacked Bar Chart of {categorical_feature} by {second_feature}")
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
            st.plotly_chart(fig, use_container_width=True, config={"displaylogo": False})

@st.cache_data
def _create_scatter_matrix(_df, dimensions):
    data = _df[list(dimensions)].dropna()
    if len(data) > 2000:
        data = data.sample(2000, random_state=42)
    return px.scatter_matrix(data, dimensions=dimensions, title="Scatter Plot Matrix")

@st.cache_data
def _create_pair_plot(_df, features):
    data = _df[list(features)].dropna()
    if len(data) > 2000:
        data = data.sample(2000, random_state=42)
    grid = sns.pairplot(data)
    return grid.fig

@st.cache_data
def _create_correlation_heatmap(_df, features):
    fig, ax = plt.subplots(figsize=(10, 6))
    correlation_matrix = _df[features].corr().fillna(0)
    sns.heatmap(correlation_matrix, annot=True, cmap="viridis", linewidths=0.5, ax=ax)
    ax.set_title("Correlation Heatmap")
    return fig

def feature_exploration_numerical_variables(df, num_columns):
    selected_features = st.multiselect("Select Features for Exploration:", num_columns, default=num_columns[:2] if len(num_columns) >= 2 else num_columns, key="feature_exploration")

    if len(selected_features) < 2:
        st.warning("Please select at least two numerical features for exploration.")
    else:
        st.subheader("Explore Relationships Between Features")

        if st.button("Generate Scatter Plot Matrix", key="scatter_matrix_button"):
            fig = _create_scatter_matrix(df, selected_features)
            st.plotly_chart(fig, use_container_width=True, config={"displaylogo": False})

        if st.button("Generate Pair Plot", key="pair_plot_button"):
            fig = _create_pair_plot(df, selected_features)
            if fig:
                st.pyplot(fig)
            else:
                st.warning("Unable to generate pair plot for the selected features.")

        if st.button("Generate Correlation Heatmap", key="correlation_heatmap_button"):
            fig = _create_correlation_heatmap(df, selected_features)
            if fig:
                st.pyplot(fig)

@st.cache_data
def _create_cat_num_plot(_df, cat_feature, num_feature):
    grouped_data = _df[[cat_feature, num_feature]].dropna()
    grouped_data = grouped_data.groupby(cat_feature)[num_feature].mean().reset_index()
    return px.bar(grouped_data, x=cat_feature, y=num_feature, title=f"Mean of {num_feature} by {cat_feature}")

def categorical_numerical_variable_analysis(df, cat_columns, num_columns):
    categorical_feature_1 = st.selectbox(label="Categorical Feature", options=cat_columns)
    numerical_feature_1 = st.selectbox(label="Numerical Feature", options=num_columns)

    st.subheader("Relationship between Categorical and Numerical Variables")
    fig = _create_cat_num_plot(df, categorical_feature_1, numerical_feature_1)
    st.plotly_chart(fig, use_container_width=True, config={"displaylogo": False})
