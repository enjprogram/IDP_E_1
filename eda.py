# eda.py

# required imports
import numpy as np 
import pandas as pd 
import matplotlib.pyplot as plt 
import seaborn as sns 

#---------------Summaries

# Inspecting dataset shape, data types and summary statistics
def dataset_summary(df):
    print(f"{'#'*50}\n{'Dataset Shape, Data Types and Summary Statistics'}\n{'#'*50}\n")
    print(f'Dataset information: \n {df.info()} \n')
    print(f'Dataset dimensions: \n {df.shape}\n')
    print(f'Dataset types: \n {df.dtypes} \n')
    print(f'The Summary Statistics is as follows: \n {df.describe()}')

# Extract names of numerical and categorical columns
def output_numerical_categorical(df):
    numerical_columns = df.select_dtypes(include=[np.number]).columns.tolist()
    categorical_columns = df.select_dtypes(include=['object','string', 'category']).columns.tolist()
    print(f'The numerical columns are {numerical_columns}')
    print(f'The categorical columns are {categorical_columns}')

# Checking missing values:
def check_missing_values(df):
    print('Summary on missing values across the dataset: \n', df.isna().sum()) # missing values


# Identifyng outliers using inter-quantile range
def detect_outliers_iqr(df, column):
    Q1 = df[column].quantile(0.25)
    Q3 = df[column].quantile(0.75)
    IQR = Q3 - Q1

    lower = Q1 - 1.5 * IQR
    upper = Q3 + 1.5 * IQR

    outliers = df[(df[column] < lower) | (df[column] > upper)]
    return outliers, lower, upper

# Identifying and displaying outliers using inter-quantile range
def detect_outliers_across_numerical_columns(df, numerical_columns):
    results = {}
    
    for col in numerical_columns:
        outliers, lower, upper = detect_outliers_iqr(df, col)
    #     results[col] = {
    #         'outliers': outliers,
    #         'lower': lower,
    #         'upper': upper
    #     }
    # return results

        print(f"\n=== Column: {col} ===")
        print(f"Lower bound: {lower}, Upper bound: {upper}")
        print(f"Number of outliers: {len(outliers)}")
        if len(outliers) > 0:
            print("\n--- Head of outliers ---")
            print(outliers.head())          # show first few rows
            print("\n--- All outliers ---")
            print(outliers)                 # show all rows
        else:
            print("No outliers detected.")

#outlier_results = detect_outliers_across_numerical_columns(df, numerical_columns)


#---------------Univariate Analysis

# The function to plot whisker box plots for the numerical data
def plot_whisker_box(df):

    if df is None:
        print('Data are not loaded. Please load the data')
        return
    
    sns.set(style = 'whitegrid')

    plt.figure(figsize = (15, 15))
    plt.suptitle('Numerical Data Whisker Plots', fontsize = 24)

    for index, column in enumerate(df.select_dtypes(include = [np.number]).columns):
        plt.subplot(len(df.columns) // 3 + 1, 3, index + 1)
        sns.boxplot(y = df[column] )
    
    plt.tight_layout()
    plt.show()


# The function to plot violinplots across the numerical data as part of univariate analysis
def plot_violinplot(df):

    if df is None:
        print('Data are not loaded. Please load the data')
        return
    
    sns.set(style = 'whitegrid')

    plt.figure(figsize = (15, 15))
    plt.suptitle('Numerical Data Violin Plots', fontsize = 24)

    for index, column in enumerate(df.select_dtypes(include = [np.number]).columns):
        plt.subplot(len(df.columns) // 3 + 1, 3, index + 1)
        sns.violinplot(y = df[column])
    
    plt.tight_layout()
    plt.show()

# Histplots
def plot_histplot(df):

    if df is None:
        print('Data are not loaded. Please call the method to load data')

    numerical_columns = df.select_dtypes(include = [np.number]).columns
    
    if len(numerical_columns) == 0:
        raise ValueError('There are no numerical columns in the dataset')
    
    # set Seaborn style
    sns.set(style = 'whitegrid')

    plt.figure(figsize = (15, 15))
    plt.suptitle('Numerical Data HistPlots', fontsize = 24)

    for index, column in enumerate(df.select_dtypes(include = [np.number]).columns):
        plt.subplot(len(df.columns) // 3 + 1, 3, index + 1)
        sns.histplot(data = df, x = df[column], kde = True)
        
    
    plt.tight_layout()
    plt.show()

# Countplots
# def plot_countplot(df):

#     if df is None:
#         print('Data are not loaded. Please call the method to load data')

#     categorical_columns = df.select_dtypes(include = ['object', 'string', 'category']).columns
    
#     if len(categorical_columns) == 0:
#         raise ValueError('There are no categorical columns in the dataset')
    
#     # set Seaborn style
#     sns.set(style = 'whitegrid')

#     plt.figure(figsize = (15, 15))
#     plt.suptitle('Categorical Data Count Plots', fontsize = 24)

#     for index, column in enumerate(df.select_dtypes(include = ['string', 'object', 'category']).columns):
#         plt.subplot(len(df.columns) // 3 + 1, 3, index + 1)
#         sns.countplot(data = df, x = df[column])
        
    
#     plt.tight_layout()
#     plt.show()

def plot_countplot(df):
    try:
        # Check if df is None
        if df is None:
            print('Data are not loaded. Please call the method to load data.')
            return  # Exit function early if df is None

        # Debugging: Print the data types of all columns
        print("Data Types of Columns:\n", df.dtypes)

        # Check for categorical columns (object, string, and category types)
        categorical_columns = df.select_dtypes(include=['object', 'string', 'category']).columns
        
        # Check if there are categorical columns
        if len(categorical_columns) == 0:
            print('Warning: There are no categorical columns in the dataset')
            return  # Exit gracefully if no categorical columns

        # Set Seaborn style
        sns.set(style='whitegrid')

        # Create a plot
        plt.figure(figsize=(15, 15))
        plt.suptitle('Categorical Data Count Plots', fontsize=24)

        # Loop through each categorical column and create countplot
        for index, column in enumerate(categorical_columns):
            plt.subplot(len(categorical_columns) // 3 + 1, 3, index + 1)
            sns.countplot(data=df, x=column)
        
        # Adjust layout and show the plot
        plt.tight_layout()
        plt.show()

    except ValueError as e:
        print(f"ValueError: {e}")
    except KeyError as e:
        print(f"KeyError: {e}")
    except Exception as e:
        print(f"An unexpected error occurred: {e}")



#--------------Bivariate Analysis

# Pairplot display
def make_pairplot(df):
    sns.pairplot(df, diag_kind = 'kde')
    plt.suptitle('Pairplot', fontsize = 24)
    plt.subplots_adjust(top = 0.95)
    plt.show()


# Heatmap display
def plot_heatmap(df):

    # set warning for missing dataset
    if df is None:
        print('Data are not loaded. Please call the data loading method')
        return
    
    # set Seaborn style
    sns.set(style = 'white')

    # Computing correlation matrix only for numerical data
    numeric_df = df.select_dtypes(include = [np.number])
    corr = numeric_df.corr()

    # Set a mask to reflect the lower part of the color palette
    mask = np.triu(np.ones_like(corr, dtype = bool))

    # Setting a color palette
    cmap = sns.diverging_palette(230, 20, as_cmap = True)

    # Creating a heatmap
    plt.figure(figsize = (20, 15))
    sns.heatmap(corr, mask = mask, cmap = cmap, vmax = 3, center = 0,
                    square =  True, linewidths=.5, cbar_kws = {'shrink': .5}, annot = True)
    
    # Setting a tite
    plt.title('Correlation Heatmap', fontsize = 24)

    # Display the plot
    plt.show()


# Identifyng outliers using inter-quantile range
def detect_outliers_iqr(df, column):
    Q1 = df[column].quantile(0.25)
    Q3 = df[column].quantile(0.75)
    IQR = Q3 - Q1

    lower = Q1 - 1.5 * IQR
    upper = Q3 + 1.5 * IQR

    outliers = df[(df[column] < lower) | (df[column] > upper)]
    return outliers, lower, upper

def detect_outliers_across_numerical_columns(df, numerical_columns):
    results = {}
    
    for col in numerical_columns:
        outliers, lower, upper = detect_outliers_iqr(df, col)
    #     results[col] = {
    #         'outliers': outliers,
    #         'lower': lower,
    #         'upper': upper
    #     }
    # return results

        print(f"\n=== Column: {col} ===")
        print(f"Lower bound: {lower}, Upper bound: {upper}")
        print(f"Number of outliers: {len(outliers)}")
        if len(outliers) > 0:
            print("\n--- Head of outliers ---")
            print(outliers.head())          # show first few rows
            print("\n--- All outliers ---")
            print(outliers)                 # show all rows
        else:
            print("No outliers detected.")


def bivariate_analysis(df, numerical_columns, categorical_columns, hue=None):

    num_cols = [col for col in numerical_columns if col in df.columns]
    cat_cols = [col for col in categorical_columns if col in df.columns]

    if len(num_cols) == 0 or len(cat_cols) == 0:
        raise ValueError("No numerical or categorical columns found in the dataset.")

    # ---- Categorical vs Numerical (Violin/Boxplots) ----
    total_plots = len(cat_cols) * len(num_cols)
    n_cols_grid = 3
    n_rows_grid = (total_plots + n_cols_grid - 1) // n_cols_grid

    fig, axes = plt.subplots(n_rows_grid, n_cols_grid, figsize=(5 * n_cols_grid, 5 * n_rows_grid))
    axes = axes.flatten()

    plot_index = 0
    for x in cat_cols:
        for y in num_cols:
            ax = axes[plot_index]
            plot_index += 1

            if hue:
                sns.violinplot(x=x, y=y, data=df, ax=ax, hue=hue, palette="Set2", inner="quart")
            else:
                sns.violinplot(x=x, y=y, data=df, ax=ax, palette="Set2", inner="quart")
            
            ax.set_title(f'Violinplot: {x} by {y}')
            ax.set_xlabel(x)
            ax.set_ylabel(y)

    # Remove empty subplots
    for j in range(plot_index, len(axes)):
        fig.delaxes(axes[j])

    plt.tight_layout()
    plt.show()

    # ---- Numerical vs Numerical (Scatterplots) ----
    total_scatter = len(num_cols) * (len(num_cols) - 1) // 2
    if total_scatter > 0:
        n_cols_grid = 3
        n_rows_grid = (total_scatter + n_cols_grid - 1) // n_cols_grid
        fig, axes = plt.subplots(n_rows_grid, n_cols_grid, figsize=(5 * n_cols_grid, 5 * n_rows_grid))
        axes = axes.flatten()
        plot_index = 0

        for i, x in enumerate(num_cols):
            for y in num_cols[i+1:]:
                ax = axes[plot_index]
                plot_index += 1

                if hue:
                    sns.scatterplot(x=x, y=y, data=df, ax=ax, hue=hue, palette="Set2")
                else:
                    sns.scatterplot(x=x, y=y, data=df, ax=ax)
                
                ax.set_title(f'Scatterplot: {x} vs {y}')
                ax.set_xlabel(x)
                ax.set_ylabel(y)

        for j in range(plot_index, len(axes)):
            fig.delaxes(axes[j])

        plt.tight_layout()
        plt.show()


def plot_bivariate_violinplot(df):

    if df is None:
        print('Data are not loaded. Please call the method to load data')

    categorical_columns = df.select_dtypes(include = ['object', 'string', 'category']).columns
    numerical_columns = df.select_dtypes(include = [np.number]).columns
    
    if len(categorical_columns) == 0:
        raise ValueError('There are no categorical columns in the dataset')
    
    # set Seaborn style
    sns.set(style = 'whitegrid')

    # figure layout configurations
    total_plots = len(numerical_columns.tolist()) * len(categorical_columns.tolist())
    n_cols = 3
    n_rows = (total_plots + n_cols - 1)//n_cols

    plt.figure(figsize=(5 * n_cols, 4 * n_rows))
    plt.suptitle('Bivariate Analysis - Violin Plots', fontsize=22, y=1.02)

    plot_index = 1

    for c in numerical_columns:
        for x in categorical_columns:
            hue = 'Make' if 'Make' in df.columns.tolist() and x != 'Make' else None
            ax = plt.subplot(n_rows, n_cols, plot_index)
            sns.violinplot(x = x,  y = c, data = df, hue = hue)
            plot_index += 1
        
    plt.tight_layout()
    plt.show()


def plot_bivariate_boxplot(df):

    if df is None:
        print('Data are not loaded. Please call the method to load data')

    categorical_columns = df.select_dtypes(include = ['object', 'string', 'category']).columns
    numerical_columns = df.select_dtypes(include = [np.number]).columns
    
    if len(categorical_columns) == 0:
        raise ValueError('There are no categorical columns in the dataset')
    
    # set Seaborn style
    sns.set(style = 'whitegrid')

    # figure layout configurations
    total_plots = len(numerical_columns.tolist()) * len(categorical_columns.tolist())
    n_cols = 3
    n_rows = (total_plots + n_cols - 1)//n_cols

    plt.figure(figsize=(5 * n_cols, 4 * n_rows))
    plt.suptitle('Bivariate Analysis - Violin Plots', fontsize=22, y=1.02)

    plot_index = 1

    for c in numerical_columns:
        for x in categorical_columns:
            hue = 'Make' if 'Make' in df.columns.tolist() and x != 'Make' else None
            ax = plt.subplot(n_rows, n_cols, plot_index)
            sns.boxplot(x = x,  y = c, data = df)
            plot_index += 1
        
    plt.tight_layout()
    plt.show()


def bivariate_analysis(df, numerical_columns, categorical_columns, hue=None):

    num_cols = [col for col in numerical_columns if col in df.columns]
    cat_cols = [col for col in categorical_columns if col in df.columns]

    if len(num_cols) == 0 or len(cat_cols) == 0:
        raise ValueError("No numerical or categorical columns found in the dataset.")

    # ---- Categorical vs Numerical (Violin/Boxplots) ----
    total_plots = len(cat_cols) * len(num_cols)
    n_cols_grid = 3
    n_rows_grid = (total_plots + n_cols_grid - 1) // n_cols_grid

    fig, axes = plt.subplots(n_rows_grid, n_cols_grid, figsize=(5 * n_cols_grid, 5 * n_rows_grid))
    axes = axes.flatten()

    plot_index = 0
    for x in cat_cols:
        for y in num_cols:
            ax = axes[plot_index]
            plot_index += 1

            if hue:
                sns.violinplot(x=x, y=y, data=df, ax=ax, hue=hue, palette="Set2", inner="quart")
            else:
                sns.violinplot(x=x, y=y, data=df, ax=ax, palette="Set2", inner="quart")
            
            ax.set_title(f'Violinplot: {x} by {y}')
            ax.set_xlabel(x)
            ax.set_ylabel(y)

    # Remove empty subplots
    for j in range(plot_index, len(axes)):
        fig.delaxes(axes[j])

    plt.tight_layout()
    plt.show()

    # ---- Numerical vs Numerical (Scatterplots) ----
    total_scatter = len(num_cols) * (len(num_cols) - 1) // 2
    if total_scatter > 0:
        n_cols_grid = 3
        n_rows_grid = (total_scatter + n_cols_grid - 1) // n_cols_grid
        fig, axes = plt.subplots(n_rows_grid, n_cols_grid, figsize=(5 * n_cols_grid, 5 * n_rows_grid))
        axes = axes.flatten()
        plot_index = 0

        for i, x in enumerate(num_cols):
            for y in num_cols[i+1:]:
                ax = axes[plot_index]
                plot_index += 1

                if hue:
                    sns.scatterplot(x=x, y=y, data=df, ax=ax, hue=hue, palette="Set2")
                else:
                    sns.scatterplot(x=x, y=y, data=df, ax=ax)
                
                ax.set_title(f'Scatterplot: {x} vs {y}')
                ax.set_xlabel(x)
                ax.set_ylabel(y)

        for j in range(plot_index, len(axes)):
            fig.delaxes(axes[j])

        plt.tight_layout()
        plt.show()