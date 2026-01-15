import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import warnings
import os
warnings.filterwarnings('ignore')
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import xgboost as xgb
import matplotlib.pyplot as plt
import seaborn as sns


def load_uk_air_dataset(filepath):
    print(f"Loading dataset from: {filepath}")
    
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"Dataset file not found: {filepath}")
    
    with open(filepath, 'r', encoding='utf-8') as f:
        lines = f.readlines()
    
    header_row = None
    for i, line in enumerate(lines):
        if line.startswith('Date,Time') or (',' in line and 'Date' in line and 'Time' in line):
            header_row = i
            break
    
    if header_row is None:
        raise ValueError("Could not find header row with 'Date,Time'")
    
    print(f"Identified header row at line {header_row + 1}")
    
    df = pd.read_csv(filepath, skiprows=header_row, encoding='utf-8')
    print(f"Initial dataset shape: {df.shape}")
    
    return df

df_raw = load_uk_air_dataset('140283241.csv')

print("\nChecking for existing AQI column in dataset...")
aqi_columns = [col for col in df_raw.columns if 'AQI' in str(col).upper() or 'INDEX' in str(col).upper()]
if aqi_columns:
    print(f"WARNING: Found potential AQI columns: {aqi_columns}")
    print("These will be excluded. AQI will be constructed from pollutant concentrations.")
else:
    print("Confirmed: No AQI column found. AQI will be constructed from pollutant concentrations.")

print("\nParsing Date and Time columns...")

def parse_datetime(date_str, time_str):
    try:
        if time_str == '24:00:00' or time_str == '24:00':
            dt = pd.to_datetime(date_str, format='%Y-%m-%d') + timedelta(days=1)
            return dt.replace(hour=0, minute=0, second=0)
        else:
            return pd.to_datetime(f"{date_str} {time_str}", format='%Y-%m-%d %H:%M:%S')
    except:
        return pd.NaT

df_raw['datetime'] = df_raw.apply(lambda row: parse_datetime(row['Date'], row['Time']), axis=1)
df_raw = df_raw.dropna(subset=['datetime'])
print(f"After datetime parsing: {df_raw.shape[0]} rows")

print("\nFiltering to study period: January-June 2025...")
start_date = pd.Timestamp('2025-01-01')
end_date = pd.Timestamp('2025-06-30 23:59:59')
df_filtered = df_raw[(df_raw['datetime'] >= start_date) & (df_raw['datetime'] <= end_date)].copy()
print(f"After date filtering: {df_filtered.shape[0]} rows")

df_filtered = df_filtered.sort_values('datetime').reset_index(drop=True)
initial_rows = len(df_filtered)
df_filtered = df_filtered.drop_duplicates(subset=['datetime']).reset_index(drop=True)
print(f"Removed {initial_rows - len(df_filtered)} duplicate records")
print(f"Final dataset shape: {df_filtered.shape}")


print("\nSTEP 2: AQI Construction using UK DEFRA DAQI Methodology")

def calculate_daqi_subindex(pollutant, concentration):
    if pd.isna(concentration) or concentration < 0:
        return np.nan
    
    conc = float(concentration)
    
    
    if pollutant == 'NO2':
        if conc <= 200: return 1
        elif conc <= 267: return 2
        elif conc <= 400: return 3
        elif conc <= 534: return 4
        elif conc <= 600: return 5
        elif conc <= 800: return 6
        elif conc <= 1067: return 7
        elif conc <= 1200: return 8
        elif conc <= 1600: return 9
        else: return 10
    elif pollutant == 'PM10':
        if conc <= 50: return 1
        elif conc <= 58: return 2
        elif conc <= 67: return 3
        elif conc <= 75: return 4
        elif conc <= 83: return 5
        elif conc <= 92: return 6
        elif conc <= 100: return 7
        elif conc <= 117: return 8
        elif conc <= 134: return 9
        elif conc <= 150: return 10
        else: return 10  
    elif pollutant == 'PM2.5':
        if conc <= 35: return 1
        elif conc <= 41: return 2
        elif conc <= 47: return 3
        elif conc <= 53: return 4
        elif conc <= 58: return 5
        elif conc <= 64: return 6
        elif conc <= 70: return 7
        elif conc <= 76: return 8
        elif conc <= 88: return 9
        elif conc <= 100: return 10
        else: return 10  
    elif pollutant == 'O3':
        if conc <= 100: return 1
        elif conc <= 120: return 2
        elif conc <= 140: return 3
        elif conc <= 160: return 4
        elif conc <= 180: return 5
        elif conc <= 200: return 6
        elif conc <= 240: return 7
        elif conc <= 280: return 8
        elif conc <= 320: return 9
        else: return 10
    elif pollutant == 'SO2':
        if conc <= 266: return 1
        elif conc <= 354: return 2
        elif conc <= 443: return 3
        elif conc <= 532: return 4
        elif conc <= 620: return 5
        elif conc <= 709: return 6
        elif conc <= 798: return 7
        elif conc <= 886: return 8
        elif conc <= 975: return 9
        elif conc <= 1064: return 10
        else: return 10  
    elif pollutant == 'CO':
        if conc <= 7: return 1
        elif conc <= 7.5: return 2
        elif conc <= 8: return 3
        elif conc <= 8.5: return 4
        elif conc <= 9: return 5
        elif conc <= 9.5: return 6
        elif conc <= 10: return 7
        elif conc <= 11.5: return 8
        elif conc <= 13: return 9
        elif conc <= 15: return 10
        else: return 10  
    else:
        return np.nan

print("\nImplementing averaging periods...")

def extract_numeric_value(val):
    if pd.isna(val) or val == 'No data' or str(val).strip() == '':
        return np.nan
    try:
        num_str = str(val).split()[0] if ' ' in str(val) else str(val)
        num_val = float(num_str)
        if num_val < 0:
            return np.nan
        return num_val
    except:
        return np.nan

print("Identifying pollutant concentration columns...")
pollutant_patterns = {
    'NO2': ['Nitrogen dioxide'],
    'PM10': ['PM10 particulate matter'],
    'PM2.5': ['PM2.5 particulate matter'],
    'O3': ['Ozone'],
    'SO2': ['Sulphur dioxide'],
    'CO': ['Carbon monoxide']
}

pollutant_data = {}
for pollutant, patterns in pollutant_patterns.items():
    matching_cols = []
    for col in df_filtered.columns:
        if any(pattern.lower() in str(col).lower() for pattern in patterns):
            if 'Status' not in col and col not in ['Date', 'Time', 'datetime', 'AQI']:
                matching_cols.append(col)
    
    if matching_cols:
        pollutant_data[pollutant] = matching_cols
        print(f"  {pollutant}: Found {len(matching_cols)} columns")

print("\nExtracting and aggregating pollutant concentrations...")
pollutant_concentrations = {}

for pollutant, cols in pollutant_data.items():
    all_values = []
    for col in cols:
        col_values = df_filtered[col].apply(extract_numeric_value)
        all_values.append(col_values)
    
    if all_values:
        values_df = pd.DataFrame(all_values).T
        aggregated = values_df.mean(axis=1, skipna=True)
        pollutant_concentrations[pollutant] = aggregated
        valid_count = aggregated.notna().sum()
        print(f"  {pollutant}: {valid_count} valid values")

print("\nApplying averaging periods (where hourly data allows)...")
print("  Note: Hourly data used as proxy for 24-hour/8-hour means (limitation documented)")

for pollutant in ['PM10', 'PM2.5']:
    if pollutant in pollutant_concentrations:
        rolling_mean = pollutant_concentrations[pollutant].rolling(window=24, min_periods=1).mean()
        pollutant_concentrations[pollutant] = rolling_mean
        print(f"  {pollutant}: Applied 24-hour rolling mean (where sufficient data)")

if 'O3' in pollutant_concentrations:
    rolling_8h = pollutant_concentrations['O3'].rolling(window=8, min_periods=1).mean()
    o3_max_8h = rolling_8h.copy()
    for i in range(len(rolling_8h)):
        if i >= 7:
            window = rolling_8h.iloc[max(0, i-7):i+1]
            o3_max_8h.iloc[i] = window.max()
    pollutant_concentrations['O3'] = o3_max_8h
    print(f"  O3: Applied 8-hour rolling mean with maximum calculation (where sufficient data)")

if 'CO' in pollutant_concentrations:
    rolling_8h_co = pollutant_concentrations['CO'].rolling(window=8, min_periods=1).mean()
    pollutant_concentrations['CO'] = rolling_8h_co
    print(f"  CO: Applied 8-hour rolling mean (where sufficient data)")

print("  NO2: Using 1-hour values (correct averaging period)")
print("  SO2: Using hourly values as proxy for 15-minute mean (limitation)")

print("\nCalculating DAQI sub-indices (full 1-10 bands)...")
subindices = {}
for pollutant, concentrations in pollutant_concentrations.items():
    subindices[pollutant] = concentrations.apply(
        lambda x: calculate_daqi_subindex(pollutant, x)
    )
    valid_count = subindices[pollutant].notna().sum()
    unique_levels = subindices[pollutant].dropna().unique()
    print(f"  {pollutant}: {valid_count} valid sub-indices, levels used: {sorted(unique_levels)}")

print("\nCalculating AQI as maximum sub-index...")
subindex_df = pd.DataFrame(subindices)
aqi = subindex_df.max(axis=1)
df_filtered['AQI'] = aqi

print(f"AQI Summary: Range {aqi.min():.1f}-{aqi.max():.1f}, Mean {aqi.mean():.2f}")
print(f"AQI levels present: {sorted(aqi.dropna().unique())}")

print("\nCalculating pollutant contribution to AQI (CORRECTED METHOD)...")
print("  Method: Fractional credit for ties, only when AQI > 1")

pollutant_contribution = {}
total_timestamps_with_aqi_gt1 = (aqi > 1).sum()

for pollutant in subindices.keys():
    mask_aqi_gt1 = (aqi > 1)
    is_max = (subindex_df[pollutant] == aqi) & (subindex_df[pollutant].notna())
    is_max_and_aqi_gt1 = is_max & mask_aqi_gt1
    tie_counts = pd.Series(index=subindex_df.index, dtype=float)
    for idx in subindex_df.index:
        if mask_aqi_gt1.iloc[idx] and aqi.iloc[idx] == aqi.iloc[idx]:
            max_val = aqi.iloc[idx]
            pollutants_at_max = subindex_df.iloc[idx][subindex_df.iloc[idx] == max_val]
            tie_counts.iloc[idx] = len(pollutants_at_max)
        else:
            tie_counts.iloc[idx] = np.nan
    fractional_contrib = pd.Series(index=subindex_df.index, dtype=float)
    for idx in subindex_df.index:
        if is_max_and_aqi_gt1.iloc[idx]:
            fractional_contrib.iloc[idx] = 1.0 / tie_counts.iloc[idx]
        else:
            fractional_contrib.iloc[idx] = 0.0
    
    total_fractional_contrib = fractional_contrib.sum()
    percentage = (total_fractional_contrib / total_timestamps_with_aqi_gt1 * 100) if total_timestamps_with_aqi_gt1 > 0 else 0
    
    pollutant_contribution[pollutant] = {
        'fractional_count': total_fractional_contrib,
        'percentage': percentage,
        'timestamps_as_max': is_max_and_aqi_gt1.sum()
    }
    print(f"  {pollutant}: {total_fractional_contrib:.1f} fractional credits ({percentage:.1f}%)")
total_contrib_pct = sum(c['percentage'] for c in pollutant_contribution.values())
print(f"\n  Total contribution percentage: {total_contrib_pct:.1f}% (should be ~100%)")
print(f"  Timestamps with AQI > 1: {total_timestamps_with_aqi_gt1}")

ties_count = 0
for idx in subindex_df.index:
    if aqi.iloc[idx] > 1 and aqi.iloc[idx] == aqi.iloc[idx]:
        max_val = aqi.iloc[idx]
        pollutants_at_max = subindex_df.iloc[idx][subindex_df.iloc[idx] == max_val]
        if len(pollutants_at_max) > 1:
            ties_count += 1

if ties_count > 0:
    tie_pct = (ties_count / total_timestamps_with_aqi_gt1 * 100) if total_timestamps_with_aqi_gt1 > 0 else 0
    print(f"  Timestamps with ties (AQI > 1): {ties_count} ({tie_pct:.1f}%)")

print("\nSTEP 3: Feature Selection")

df_model = df_filtered[df_filtered['AQI'].notna()].copy().reset_index(drop=True)
print("Creating AQI lag features...")
lags = [1, 3, 6, 12, 24]
for lag in lags:
    df_model[f'AQI_lag_{lag}'] = df_model['AQI'].shift(lag)
print("Creating calendar features...")
df_model['hour'] = df_model['datetime'].dt.hour
df_model['day_of_week'] = df_model['datetime'].dt.dayofweek
df_model['hour_sin'] = np.sin(2 * np.pi * df_model['hour'] / 24)
df_model['hour_cos'] = np.cos(2 * np.pi * df_model['hour'] / 24)

feature_columns = (
    [f'AQI_lag_{lag}' for lag in lags] +
    ['hour', 'day_of_week', 'hour_sin', 'hour_cos']
)

initial_model_rows = len(df_model)
df_model = df_model.dropna(subset=feature_columns).reset_index(drop=True)
removed_rows = initial_model_rows - len(df_model)
print(f"Removed {removed_rows} rows due to missing lag features (first 24 hours of data)")
print(f"Final dataset: {df_model.shape[0]} rows, {len(feature_columns)} features")
print(f"Effective modeling period starts: {df_model['datetime'].min()}")


print("\nSTEP 4: Model Training and Evaluation")

X = df_model[feature_columns].copy()
y = df_model['AQI'].copy()

split_idx = int(len(X) * 0.8)
X_train = X.iloc[:split_idx].copy()
X_test = X.iloc[split_idx:].copy()
y_train = y.iloc[:split_idx].copy()
y_test = y.iloc[split_idx:].copy()

print(f"Train: {len(X_train)} samples, Test: {len(X_test)} samples")

scaler = StandardScaler()
X_train_scaled = pd.DataFrame(
    scaler.fit_transform(X_train),
    columns=X_train.columns,
    index=X_train.index
)
X_test_scaled = pd.DataFrame(
    scaler.transform(X_test),
    columns=X_test.columns,
    index=X_test.index
)

models = {
    'Linear Regression': LinearRegression(),
    'Random Forest': RandomForestRegressor(n_estimators=100, max_depth=10, random_state=42, n_jobs=-1),
    'XGBoost': xgb.XGBRegressor(n_estimators=100, max_depth=6, learning_rate=0.1, random_state=42, n_jobs=-1)
}

results = {}
predictions = {}
feature_importance = {}

print("\nTraining models...")
for name, model in models.items():
    print(f"  {name}...")
    
    if name == 'Linear Regression':
        X_tr = X_train_scaled
        X_te = X_test_scaled
    else:
        X_tr = X_train
        X_te = X_test
    
    model.fit(X_tr, y_train)
    y_pred_train = model.predict(X_tr)
    y_pred_test = model.predict(X_te)
    
    results[name] = {
        'train_rmse': np.sqrt(mean_squared_error(y_train, y_pred_train)),
        'test_rmse': np.sqrt(mean_squared_error(y_test, y_pred_test)),
        'train_mae': mean_absolute_error(y_train, y_pred_train),
        'test_mae': mean_absolute_error(y_test, y_pred_test),
        'train_r2': r2_score(y_train, y_pred_train),
        'test_r2': r2_score(y_test, y_pred_test)
    }
    
    predictions[name] = {'train': y_pred_train, 'test': y_pred_test}
    
    if hasattr(model, 'feature_importances_'):
        feature_importance[name] = pd.DataFrame({
            'Feature': feature_columns,
            'Importance': model.feature_importances_
        }).sort_values('Importance', ascending=False)

os.makedirs('figures_ch4', exist_ok=True)

print("\n" + "="*80)
print("GENERATING CHAPTER 4 VISUALIZATIONS")
print("Linear Regression - Test Set Only")
print("="*80)

y_pred_lr_test = predictions['Linear Regression']['test']
test_timestamps = df_model['datetime'].iloc[split_idx:].values

print(f"\nTest set size: {len(y_test)} samples")
print(f"Test period: {pd.Timestamp(test_timestamps[0])} to {pd.Timestamp(test_timestamps[-1])}")

print("\nGenerating Plot 1: Actual vs Predicted AQI...")

fig, ax = plt.subplots(figsize=(14, 6))
ax.plot(test_timestamps, y_test.values, label='Actual AQI', linewidth=1.5, alpha=0.8, color='#2E86AB')
ax.plot(test_timestamps, y_pred_lr_test, label='Predicted AQI (Linear Regression)', 
        linewidth=1.5, alpha=0.8, color='#A23B72', linestyle='--')

ax.set_xlabel('Time', fontsize=12, fontweight='bold')
ax.set_ylabel('AQI', fontsize=12, fontweight='bold')
ax.set_title('Actual vs Predicted AQI (Linear Regression) – Test Set', 
             fontsize=14, fontweight='bold', pad=15)
ax.legend(loc='best', fontsize=11, framealpha=0.9)
ax.grid(True, alpha=0.3, linestyle=':')

ax.xaxis.set_major_locator(plt.MaxNLocator(8))
plt.setp(ax.xaxis.get_majorticklabels(), rotation=45, ha='right')

plt.tight_layout()
fig_path = 'figures_ch4/fig_actual_vs_pred_lr_test.png'
plt.savefig(fig_path, dpi=300, bbox_inches='tight')
plt.close()

print(f"Saved: {fig_path}")


print("\nGenerating Plot 2: Residuals vs Time...")

residuals = y_test.values - y_pred_lr_test

fig, ax = plt.subplots(figsize=(14, 6))
ax.scatter(test_timestamps, residuals, alpha=0.5, s=10, color='#F18F01', edgecolors='none')
ax.axhline(y=0, color='black', linestyle='-', linewidth=1.5, label='Zero Residual Line')

ax.set_xlabel('Time', fontsize=12, fontweight='bold')
ax.set_ylabel('Residual (Actual - Predicted)', fontsize=12, fontweight='bold')
ax.set_title('Residuals vs Time (Linear Regression) – Test Set', 
             fontsize=14, fontweight='bold', pad=15)
ax.legend(loc='best', fontsize=11, framealpha=0.9)
ax.grid(True, alpha=0.3, linestyle=':')

ax.xaxis.set_major_locator(plt.MaxNLocator(8))
plt.setp(ax.xaxis.get_majorticklabels(), rotation=45, ha='right')

plt.tight_layout()
fig_path = 'figures_ch4/fig_residuals_vs_time_lr_test.png'
plt.savefig(fig_path, dpi=300, bbox_inches='tight')
plt.close()

print(f"Saved: {fig_path}")


print("\nGenerating Plot 3: Residual Distribution...")

fig, ax = plt.subplots(figsize=(10, 6))
n, bins, patches = ax.hist(residuals, bins=30, edgecolor='black', linewidth=0.5, 
                           color='#6A994E', alpha=0.7)
ax.axvline(x=0, color='black', linestyle='-', linewidth=2, label='Zero Residual')

mean_residual = np.mean(residuals)
std_residual = np.std(residuals)
textstr = f'Mean: {mean_residual:.3f}\nStd Dev: {std_residual:.3f}'
props = dict(boxstyle='round', facecolor='wheat', alpha=0.8)
ax.text(0.05, 0.95, textstr, transform=ax.transAxes, fontsize=11,
        verticalalignment='top', bbox=props)

ax.set_xlabel('Residual (Actual - Predicted)', fontsize=12, fontweight='bold')
ax.set_ylabel('Frequency', fontsize=12, fontweight='bold')
ax.set_title('Residual Distribution (Linear Regression) – Test Set', 
             fontsize=14, fontweight='bold', pad=15)
ax.legend(loc='best', fontsize=11, framealpha=0.9)
ax.grid(True, alpha=0.3, linestyle=':', axis='y')

plt.tight_layout()
fig_path = 'figures_ch4/fig_residual_hist_lr_test.png'
plt.savefig(fig_path, dpi=300, bbox_inches='tight')
plt.close()

print(f"Saved: {fig_path}")

print("\n" + "="*80)
print("ALL FIGURES GENERATED SUCCESSFULLY!")
print("="*80)
print(f"\nFiles saved in: figures_ch4/")
print(f"  • fig_actual_vs_pred_lr_test.png")
print(f"  • fig_residuals_vs_time_lr_test.png")
print(f"  • fig_residual_hist_lr_test.png")
print("\nAll figures saved at 300 DPI for high-resolution printing.")

results_df = pd.DataFrame({
    'Model': list(results.keys()),
    'Train RMSE': [results[m]['train_rmse'] for m in results.keys()],
    'Test RMSE': [results[m]['test_rmse'] for m in results.keys()],
    'Train MAE': [results[m]['train_mae'] for m in results.keys()],
    'Test MAE': [results[m]['test_mae'] for m in results.keys()],
    'Train R²': [results[m]['train_r2'] for m in results.keys()],
    'Test R²': [results[m]['test_r2'] for m in results.keys()]
})

print("\nModel Results:")
print(results_df.to_string(index=False))

try:
    results_df.to_csv('model_evaluation_results.csv', index=False)
    print("\nResults saved to: model_evaluation_results.csv")
except Exception as e:
    print(f"\nWarning: Could not save results CSV: {e}")

try:
    if 'Random Forest' in feature_importance:
        feature_importance['Random Forest'].to_csv('random_forest_feature_importance.csv', index=False)
        print("RF importance saved to: random_forest_feature_importance.csv")
    if 'XGBoost' in feature_importance:
        feature_importance['XGBoost'].to_csv('xgboost_feature_importance.csv', index=False)
        print("XGBoost importance saved to: xgboost_feature_importance.csv")
except Exception as e:
    print(f"Warning: Could not save feature importance CSVs: {e}")

print("\nAnalysis complete!")
print()


print("PART 1.5: Generating Visualizations...")
print("-" * 80)
plt.style.use('seaborn-v0_8-paper')
sns.set_palette("husl")

print("Generating Figure 1: Model Comparison...")
fig, axes = plt.subplots(1, 3, figsize=(15, 5))

metrics = ['Test RMSE', 'Test MAE', 'Test R²']
for idx, metric in enumerate(metrics):
    ax = axes[idx]
    results_df_sorted = results_df.sort_values(metric, ascending=(metric != 'Test R²'))
    bars = ax.bar(results_df_sorted['Model'], results_df_sorted[metric], 
                   color=['#3498db', '#2ecc71', '#e74c3c'])
    ax.set_ylabel(metric)
    ax.set_title(f'Model Comparison: {metric}')
    ax.tick_params(axis='x', rotation=45)
    
    for bar in bars:
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height,
                f'{height:.3f}',
                ha='center', va='bottom', fontsize=9)

plt.tight_layout()
plt.savefig('figure_1_model_comparison.png', dpi=300, bbox_inches='tight')
plt.close()
print("  Saved: figure_1_model_comparison.png")

print("Generating Figure 2: Feature Importance...")
if 'Random Forest' in feature_importance and 'XGBoost' in feature_importance:
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    
    # Random Forest
    ax1 = axes[0]
    rf_sorted = feature_importance['Random Forest'].sort_values('Importance', ascending=True)
    ax1.barh(rf_sorted['Feature'], rf_sorted['Importance'], color='#3498db')
    ax1.set_xlabel('Importance')
    ax1.set_title('Random Forest Feature Importance')
    ax1.grid(axis='x', alpha=0.3)
    
    # XGBoost
    ax2 = axes[1]
    xgb_sorted = feature_importance['XGBoost'].sort_values('Importance', ascending=True)
    ax2.barh(xgb_sorted['Feature'], xgb_sorted['Importance'], color='#2ecc71')
    ax2.set_xlabel('Importance')
    ax2.set_title('XGBoost Feature Importance')
    ax2.grid(axis='x', alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('figure_2_feature_importance.png', dpi=300, bbox_inches='tight')
    plt.close()
    print("  Saved: figure_2_feature_importance.png")

print("Generating Figure 3: Train vs Test Comparison...")
fig, ax = plt.subplots(figsize=(10, 6))

x = np.arange(len(results_df))
width = 0.35

train_r2 = results_df['Train R²'].values
test_r2 = results_df['Test R²'].values

bars1 = ax.bar(x - width/2, train_r2, width, label='Train R²', color='#3498db', alpha=0.8)
bars2 = ax.bar(x + width/2, test_r2, width, label='Test R²', color='#e74c3c', alpha=0.8)

ax.set_ylabel('R² Score')
ax.set_title('Model Performance: Train vs Test')
ax.set_xticks(x)
ax.set_xticklabels(results_df['Model'], rotation=45, ha='right')
ax.legend()
ax.grid(axis='y', alpha=0.3)
ax.set_ylim([0, 1])

for bars in [bars1, bars2]:
    for bar in bars:
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height,
                f'{height:.3f}',
                ha='center', va='bottom', fontsize=9)

plt.tight_layout()
plt.savefig('figure_3_train_test_comparison.png', dpi=300, bbox_inches='tight')
plt.close()
print("  Saved: figure_3_train_test_comparison.png")

print("Generating Figure 4: AQI Time Series...")
fig, ax = plt.subplots(figsize=(14, 6))

sample_indices = np.arange(0, len(df_model), 24)
sample_dates = df_model['datetime'].iloc[sample_indices]
sample_aqi = df_model['AQI'].iloc[sample_indices]

ax.plot(sample_dates, sample_aqi, linewidth=1.5, color='#3498db', alpha=0.7)
ax.set_xlabel('Date')
ax.set_ylabel('AQI')
ax.set_title('AQI Time Series (January - June 2025)')
ax.grid(True, alpha=0.3)
ax.set_ylim([0, 10])

fig.autofmt_xdate()

plt.tight_layout()
plt.savefig('figure_4_aqi_timeseries.png', dpi=300, bbox_inches='tight')
plt.close()
print("  Saved: figure_4_aqi_timeseries.png")

print("Generating Figure 5: AQI Distribution...")
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# Histogram
ax1 = axes[0]
ax1.hist(df_model['AQI'], bins=20, color='#3498db', alpha=0.7, edgecolor='black')
ax1.set_xlabel('AQI')
ax1.set_ylabel('Frequency')
ax1.set_title('AQI Distribution (Histogram)')
ax1.grid(axis='y', alpha=0.3)

# Box plot
ax2 = axes[1]
ax2.boxplot(df_model['AQI'], vert=True, patch_artist=True,
            boxprops=dict(facecolor='#2ecc71', alpha=0.7))
ax2.set_ylabel('AQI')
ax2.set_title('AQI Distribution (Box Plot)')
ax2.grid(axis='y', alpha=0.3)

plt.tight_layout()
plt.savefig('figure_5_aqi_distribution.png', dpi=300, bbox_inches='tight')
plt.close()
print("  Saved: figure_5_aqi_distribution.png")

print("Generating Figure 6: Combined Feature Importance...")
if 'Random Forest' in feature_importance and 'XGBoost' in feature_importance:
    fig, ax = plt.subplots(figsize=(10, 6))
    
    importance_combined = pd.merge(
        feature_importance['Random Forest'].rename(columns={'Importance': 'RF_Importance'}),
        feature_importance['XGBoost'].rename(columns={'Importance': 'XGB_Importance'}),
        on='Feature'
    )
    importance_combined['Mean_Importance'] = (
        importance_combined['RF_Importance'] + importance_combined['XGB_Importance']
    ) / 2
    importance_combined = importance_combined.sort_values('Mean_Importance', ascending=True)
    
    x = np.arange(len(importance_combined))
    width = 0.35
    
    bars1 = ax.barh(x - width/2, importance_combined['RF_Importance'], width, 
                    label='Random Forest', color='#3498db', alpha=0.8)
    bars2 = ax.barh(x + width/2, importance_combined['XGB_Importance'], width,
                    label='XGBoost', color='#2ecc71', alpha=0.8)
    
    ax.set_yticks(x)
    ax.set_yticklabels(importance_combined['Feature'])
    ax.set_xlabel('Importance')
    ax.set_title('Feature Importance: Random Forest vs XGBoost')
    ax.legend()
    ax.grid(axis='x', alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('figure_6_combined_feature_importance.png', dpi=300, bbox_inches='tight')
    plt.close()
    print("  Saved: figure_6_combined_feature_importance.png")

print("All visualizations generated successfully!")
print()