# ============================================================
#  Predict US Elections with Python & Machine Learning
#  Built by: KKR GenAI Innovations
#  Website:  https://kkrgenaiinnovations.com
#  Difficulty: Beginner to Intermediate
#  Topic: Classification, EDA, Feature Importance, Visualization
# ============================================================

import pandas as pd
import numpy as np
from sklearn.model_selection import cross_val_score
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings('ignore')


# ============================================================
# STEP 1: Load Historical Election Data
# ============================================================

def load_election_data(filepath='election_data.csv'):
    """
    Loads historical US presidential election data from a CSV file.
    Falls back to built-in sample data if file is not found.

    Returns:
    - df : pandas DataFrame with election features and winner column
    """
    try:
        df = pd.read_csv(filepath)
        print(f"✅ Data loaded from file: {filepath}")
    except FileNotFoundError:
        print("⚠️  'election_data.csv' not found. Using built-in sample data.")
        df = get_sample_data()

    print(f"📊 Dataset shape: {df.shape[0]} elections × {df.shape[1]} columns")
    print(f"📅 Years covered: {df['year'].min()} to {df['year'].max()}")
    return df


def get_sample_data():
    """
    Built-in dataset: US Presidential Elections 1948 – 2020.

    Columns:
    - year            : Election year
    - gdp_growth      : GDP growth rate (%) in election year
    - unemployment    : Unemployment rate (%) in election year
    - approval_rating : Presidential approval rating (%) before election
    - polling_avg     : Average poll difference (Republican % - Democrat %)
    - incumbent_running: 1 if sitting president is on the ballot, else 0
    - winner          : 1 = Republican won | 0 = Democrat won
    """
    data = {
        'year':             [1948, 1952, 1956, 1960, 1964, 1968, 1972, 1976,
                             1980, 1984, 1988, 1992, 1996, 2000, 2004, 2008, 2012, 2016, 2020],
        'gdp_growth':       [4.0,  3.9,  2.1,  2.5,  5.8,  4.9,  5.3,  3.8,
                             -0.3, 7.2,  4.1,  3.4,  3.8,  4.1,  3.5, -0.1,  2.3,  1.9, -3.5],
        'unemployment':     [3.8,  3.0,  4.1,  5.5,  5.2,  3.6,  5.6,  7.7,
                              7.1,  7.5,  5.5,  7.5,  5.4,  4.0,  5.5,  7.2,  7.9,  4.7,  8.1],
        'approval_rating':  [36,   32,   69,   66,   74,   35,   62,   53,
                             37,   62,   63,   37,   60,   61,   51,   25,   52,   57,   44],
        'polling_avg':      [-4.5, 10.2, 15.3, -0.2,-22.6,  0.7, 23.2, -2.1,
                              9.7, 18.2,  7.7, -5.5, -8.5,  0.5,  2.5, -7.3, -3.9,  1.2, -8.4],
        'incumbent_running':[1,    0,    1,    0,    1,    0,    1,    0,
                             1,    1,    0,    1,    1,    0,    1,    0,    1,    0,    1],
        'winner':           [0,    1,    1,    0,    0,    1,    1,    0,
                             1,    1,    1,    0,    0,    1,    1,    0,    0,    1,    0]
        # winner: 1 = Republican | 0 = Democrat
    }
    return pd.DataFrame(data)


# ============================================================
# STEP 2: Explore the Data (EDA)
# ============================================================

def explore_data(df):
    """
    Prints a summary of the dataset to understand its structure,
    value ranges, and class distribution before training.
    """
    print("\n" + "=" * 62)
    print("  EXPLORATORY DATA ANALYSIS (EDA)")
    print("=" * 62)

    print("\n📋 First 5 rows:")
    print(df.head().to_string(index=False))

    print("\n📊 Summary Statistics:")
    print(df.describe().round(2).to_string())

    print("\n🗳️  Election Results (1948 – 2020):")
    rep_wins = (df['winner'] == 1).sum()
    dem_wins = (df['winner'] == 0).sum()
    print(f"   🔴 Republican wins : {rep_wins}")
    print(f"   🔵 Democrat wins   : {dem_wins}")

    print("\n🔍 Missing Values: ", df.isnull().sum().sum(),
          "(None — clean dataset!)")

    return df


# ============================================================
# STEP 3: Preprocess Data
# ============================================================

def preprocess_data(df):
    """
    Selects features and target, then applies StandardScaler.

    Why scale?
    - Logistic Regression is sensitive to feature magnitude.
    - StandardScaler transforms each feature to mean=0, std=1.
    - Decision Tree / Random Forest do NOT need scaling, but it
      does not hurt them either.

    Returns:
    - X            : Raw feature DataFrame
    - X_scaled     : Scaled feature DataFrame
    - y            : Target series (winner: 0 or 1)
    - scaler       : Fitted StandardScaler (used later for new predictions)
    - feature_cols : List of feature column names
    """
    feature_cols = [
        'gdp_growth',
        'unemployment',
        'approval_rating',
        'polling_avg',
        'incumbent_running'
    ]

    X = df[feature_cols]
    y = df['winner']

    print("\n" + "=" * 62)
    print("  DATA PREPROCESSING")
    print("=" * 62)
    print(f"\n✅ Features  : {feature_cols}")
    print(f"✅ Target    : 'winner'  (1 = Republican | 0 = Democrat)")
    print(f"✅ Samples   : {len(X)}")

    scaler = StandardScaler()
    X_scaled = pd.DataFrame(
        scaler.fit_transform(X),
        columns=feature_cols
    )

    print("\n📐 Feature Scaling Applied (StandardScaler)")
    print("   Each feature now has mean ≈ 0 and std ≈ 1")

    return X, X_scaled, y, scaler, feature_cols


# ============================================================
# STEP 4: Train & Evaluate Three Models
# ============================================================

def train_models(X_scaled, y):
    """
    Trains three classifiers and evaluates them with 5-fold
    cross-validation (CV).

    Why cross-validation?
    - Our dataset is small (19 rows). A simple train/test split
      would be unreliable.
    - CV splits data into 5 parts, trains on 4, tests on 1,
      repeating 5 times — giving a more reliable accuracy estimate.

    Models:
    1. Logistic Regression  — linear, fast, easy to interpret
    2. Decision Tree        — visual, rule-based, non-linear
    3. Random Forest        — ensemble of trees, usually most accurate

    Returns:
    - results : dict  {model_name: {model, cv_mean, cv_std, ...}}
    """
    print("\n" + "=" * 62)
    print("  MODEL TRAINING & EVALUATION  (5-Fold Cross-Validation)")
    print("=" * 62)

    models = {
        'Logistic Regression': LogisticRegression(max_iter=1000, random_state=42),
        'Decision Tree':       DecisionTreeClassifier(max_depth=3, random_state=42),
        'Random Forest':       RandomForestClassifier(n_estimators=100, max_depth=3, random_state=42)
    }

    results = {}

    for name, model in models.items():
        # 5-fold cross-validation accuracy
        cv_scores = cross_val_score(model, X_scaled, y, cv=5, scoring='accuracy')

        # Fit on full data (for feature importance & predictions later)
        model.fit(X_scaled, y)
        train_acc = accuracy_score(y, model.predict(X_scaled))

        results[name] = {
            'model':     model,
            'cv_mean':   cv_scores.mean(),
            'cv_std':    cv_scores.std(),
            'train_acc': train_acc,
            'cv_scores': cv_scores
        }

        print(f"\n  📌 {name}")
        print(f"     Cross-Val Accuracy : {cv_scores.mean():.1%}  ±  {cv_scores.std():.1%}")
        print(f"     Training Accuracy  : {train_acc:.1%}")

    return results


# ============================================================
# STEP 5: Show Feature Importance
# ============================================================

def show_feature_importance(results, feature_cols):
    """
    Prints which features the Random Forest considers most
    important for predicting the election winner.

    Feature importance = how much each feature reduces prediction
    error across all trees in the forest.
    A higher value means the feature is more useful.
    """
    print("\n" + "=" * 62)
    print("  FEATURE IMPORTANCE  (Random Forest)")
    print("=" * 62)

    rf_model    = results['Random Forest']['model']
    importances = rf_model.feature_importances_

    # Sort by importance (highest first)
    sorted_pairs = sorted(
        zip(feature_cols, importances),
        key=lambda x: x[1],
        reverse=True
    )

    print(f"\n  {'Feature':<22} {'Importance':>10}   Bar")
    print("  " + "-" * 50)
    for feat, imp in sorted_pairs:
        bar = "█" * int(imp * 40)
        print(f"  {feat:<22} {imp:>8.1%}   {bar}")

    return sorted_pairs


# ============================================================
# STEP 6: Predict a New (Hypothetical) Election
# ============================================================

def predict_election(model, scaler, feature_cols):
    """
    Uses the best trained model to predict the winner of a
    hypothetical future election scenario.

    You can change the values in `new_election` to explore
    different scenarios (e.g., recession year, high approval, etc.)
    """
    print("\n" + "=" * 62)
    print("  PREDICT A NEW ELECTION  (Hypothetical Scenario)")
    print("=" * 62)

    # ---- Change these values to test different scenarios ----
    new_election = {
        'gdp_growth':       2.5,   # % GDP growth — moderate economy
        'unemployment':     4.1,   # % unemployment — low
        'approval_rating':  43,    # % presidential approval — below average
        'polling_avg':     -2.0,   # Republican polling lead over Democrat
        'incumbent_running': 0     # 0 = incumbent not running
    }
    # ---------------------------------------------------------

    print("\n  📋 Hypothetical Election Scenario:")
    print(f"  {'Feature':<22} {'Value':>8}")
    print("  " + "-" * 32)
    for k, v in new_election.items():
        print(f"  {k:<22} {v:>8}")

    # Scale and predict
    new_df     = pd.DataFrame([new_election])[feature_cols]
    new_scaled = scaler.transform(new_df)

    prediction    = model.predict(new_scaled)[0]
    probabilities = model.predict_proba(new_scaled)[0]

    party = "Republican  🔴" if prediction == 1 else "Democrat  🔵"

    print(f"\n  🎯 Predicted Winner    : {party}")
    print(f"  📊 Win Probability     :")
    print(f"     🔴 Republican : {probabilities[1]:.1%}")
    print(f"     🔵 Democrat   : {probabilities[0]:.1%}")

    return prediction, probabilities


# ============================================================
# STEP 7: Visualize Results  (4 charts)
# ============================================================

def visualize_results(df, results, feature_cols):
    """
    Generates 4 charts saved as 'election_analysis.png':
    1. GDP Growth vs Polling Average (scatter — colored by winner)
    2. Approval Rating distribution by winner (histogram)
    3. Model accuracy comparison (bar chart)
    4. Feature importance (horizontal bar chart)
    """
    print("\n" + "=" * 62)
    print("  GENERATING CHARTS  →  election_analysis.png")
    print("=" * 62)

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle(
        'US Election Prediction — KKR GenAI Innovations\n'
        'https://kkrgenaiinnovations.com',
        fontsize=13, fontweight='bold'
    )

    rep_color = '#c62828'   # Red  — Republican
    dem_color = '#1565c0'   # Blue — Democrat
    colors_map = {1: rep_color, 0: dem_color}

    # ---- Chart 1: GDP Growth vs Polling Average ----
    ax1 = axes[0, 0]
    for winner, group in df.groupby('winner'):
        label = 'Republican' if winner == 1 else 'Democrat'
        ax1.scatter(
            group['gdp_growth'], group['polling_avg'],
            color=colors_map[winner], label=label, s=80, alpha=0.85
        )
        for _, row in group.iterrows():
            ax1.annotate(str(int(row['year'])),
                         (row['gdp_growth'], row['polling_avg']),
                         fontsize=7, alpha=0.7,
                         xytext=(3, 3), textcoords='offset points')
    ax1.axhline(0, color='gray', linestyle='--', linewidth=0.8, alpha=0.6)
    ax1.axvline(0, color='gray', linestyle='--', linewidth=0.8, alpha=0.6)
    ax1.set_xlabel('GDP Growth (%)')
    ax1.set_ylabel('Polling Average (R minus D %)')
    ax1.set_title('Chart 1 — GDP Growth vs Polling Avg')
    ax1.legend(fontsize=9)
    ax1.grid(alpha=0.3)

    # ---- Chart 2: Approval Rating Distribution ----
    ax2 = axes[0, 1]
    rep_app = df[df['winner'] == 1]['approval_rating']
    dem_app = df[df['winner'] == 0]['approval_rating']
    ax2.hist(rep_app, bins=7, alpha=0.7, color=rep_color, label='Republican', edgecolor='white')
    ax2.hist(dem_app, bins=7, alpha=0.7, color=dem_color, label='Democrat', edgecolor='white')
    ax2.axvline(rep_app.mean(), color=rep_color, linestyle='--', linewidth=1.5,
                label=f'Rep mean ({rep_app.mean():.0f}%)')
    ax2.axvline(dem_app.mean(), color=dem_color, linestyle='--', linewidth=1.5,
                label=f'Dem mean ({dem_app.mean():.0f}%)')
    ax2.set_xlabel('Presidential Approval Rating (%)')
    ax2.set_ylabel('Count')
    ax2.set_title('Chart 2 — Approval Rating by Winner')
    ax2.legend(fontsize=8)
    ax2.grid(alpha=0.3)

    # ---- Chart 3: Model Accuracy Comparison ----
    ax3 = axes[1, 0]
    model_names = list(results.keys())
    short_names = ['Logistic\nRegression', 'Decision\nTree', 'Random\nForest']
    cv_means    = [results[m]['cv_mean'] for m in model_names]
    cv_stds     = [results[m]['cv_std']  for m in model_names]
    bar_colors  = ['#1565c0', '#2e7d32', '#f57c00']
    bars = ax3.bar(short_names, cv_means, color=bar_colors, alpha=0.85,
                   width=0.5, zorder=2)
    ax3.errorbar(short_names, cv_means, yerr=cv_stds, fmt='none',
                 color='black', capsize=6, zorder=3)
    for bar, val in zip(bars, cv_means):
        ax3.text(bar.get_x() + bar.get_width() / 2.,
                 bar.get_height() + 0.03,
                 f'{val:.0%}', ha='center', va='bottom', fontweight='bold', fontsize=11)
    ax3.set_ylabel('Cross-Validation Accuracy')
    ax3.set_title('Chart 3 — Model Comparison')
    ax3.set_ylim(0, 1.15)
    ax3.grid(axis='y', alpha=0.3, zorder=1)

    # ---- Chart 4: Feature Importance ----
    ax4 = axes[1, 1]
    rf_model    = results['Random Forest']['model']
    importances = rf_model.feature_importances_
    indices     = np.argsort(importances)
    sorted_feats = [feature_cols[i] for i in indices]
    sorted_imp   = importances[indices]
    feat_colors  = ['#6a1b9a' if i > len(indices) - 3 else '#9c4dcc' for i in range(len(indices))]
    ax4.barh(sorted_feats, sorted_imp, color=feat_colors, alpha=0.85, edgecolor='white')
    for i, (feat, imp) in enumerate(zip(sorted_feats, sorted_imp)):
        ax4.text(imp + 0.005, i, f'{imp:.1%}', va='center', fontsize=9)
    ax4.set_xlabel('Importance Score')
    ax4.set_title('Chart 4 — Feature Importance (Random Forest)')
    ax4.grid(axis='x', alpha=0.3)

    plt.tight_layout(rect=[0, 0, 1, 0.96])
    plt.savefig('election_analysis.png', dpi=120, bbox_inches='tight')
    print("\n  ✅ Chart saved as 'election_analysis.png'")
    plt.show()


# ============================================================
# MAIN — Entry Point
# ============================================================

if __name__ == "__main__":

    banner = "🗳️ " * 25
    print(f"\n{banner}")
    print("   US ELECTION PREDICTOR — Built by KKR GenAI Innovations")
    print("   Website : https://kkrgenaiinnovations.com")
    print("   WhatsApp: +1 470-861-6312")
    print(f"{banner}\n")

    # ---- Step 1: Load data ----
    df = load_election_data('election_data.csv')

    # ---- Step 2: Explore ----
    explore_data(df)

    # ---- Step 3: Preprocess ----
    X, X_scaled, y, scaler, feature_cols = preprocess_data(df)

    # ---- Step 4: Train models ----
    results = train_models(X_scaled, y)

    # ---- Step 5: Feature importance ----
    show_feature_importance(results, feature_cols)

    # ---- Step 6: Predict new election ----
    best_model_name = max(results, key=lambda m: results[m]['cv_mean'])
    print(f"\n  🏆 Best model selected: {best_model_name}  "
          f"(CV accuracy: {results[best_model_name]['cv_mean']:.1%})")
    best_model = results[best_model_name]['model']
    predict_election(best_model, scaler, feature_cols)

    # ---- Step 7: Visualize ----
    visualize_results(df, results, feature_cols)

    print(f"\n{banner}")
    print("   All done! Charts saved to  election_analysis.png")
    print("   Learn more AI & ML at https://kkrgenaiinnovations.com")
    print(f"{banner}\n")
