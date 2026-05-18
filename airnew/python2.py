"""
NO2 Downscaling Pipeline for Indore Location
Input : NO2.tif (coarse), NDVI.tif (fine 500m), POP.tif (fine 500m)
Output: indore_no2_downscaled_500m.tif + indore_results.png
"""

import os
import warnings
import numpy as np
import matplotlib.pyplot as plt
import rasterio
from rasterio.enums import Resampling
from scipy.ndimage import uniform_filter
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error

warnings.filterwarnings("ignore")

try:
    import xgboost as xgb
    XGB_AVAILABLE = True
except ImportError:
    XGB_AVAILABLE = False
    print("XGBoost not found. Using Random Forest only.")

# ── 1. Configuration & File Paths ─────────────────────────────────
# Assuming the script runs in the 'airnew' folder and data is in the parent folder.
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

NO2_FILE  = os.path.join(BASE_DIR, "NO2.tif")
NDVI_FILE = os.path.join(BASE_DIR, "NDVI.tif")
POP_FILE  = os.path.join(BASE_DIR, "POP.tif")

OUTPUT_DIR = os.path.join(BASE_DIR, "output")
os.makedirs(OUTPUT_DIR, exist_ok=True)

OUT_TIF_PATH = os.path.join(OUTPUT_DIR, "indore_no2_downscaled_500m.tif")
OUT_PLOT_PATH = os.path.join(OUTPUT_DIR, "indore_results.png")

print("=" * 60)
print("  INDORE NO2 DOWNSCALING PIPELINE")
print("=" * 60)

# ── 2. Data Loading Helper ────────────────────────────────────────
def load_raster(path, filter_valid=True):
    with rasterio.open(path) as src:
        data = src.read(1).astype(np.float32)
        meta = src.meta.copy()
        transform = src.transform
        
        if filter_valid:
            data[data <= -9999] = np.nan
            data[data < 0] = np.nan
            
        return data, meta, transform

print("Loading Indore dataset...")
no2_coarse, _, _ = load_raster(NO2_FILE)
ndvi, fine_meta, fine_t = load_raster(NDVI_FILE, filter_valid=False)
pop, _, _ = load_raster(POP_FILE)

# Clean specific NDVI values
ndvi[ndvi <= -9999] = np.nan
ndvi[(ndvi < -1) | (ndvi > 1)] = np.nan

fine_shape = ndvi.shape
print(f"  NO2 (Coarse): {no2_coarse.shape}")
print(f"  NDVI (Fine):  {ndvi.shape}")
print(f"  POP (Fine):   {pop.shape}")

# ── 3. Resample NO2 to Fine Grid ──────────────────────────────────
print("\nResampling NO2 to 500m grid...")
with rasterio.open(NO2_FILE) as src:
    no2_resampled = src.read(
        1, out_shape=fine_shape, resampling=Resampling.bilinear
    ).astype(np.float32)

no2_resampled[no2_resampled <= -9999] = np.nan
no2_resampled[no2_resampled < 0] = np.nan

# ── 4. Feature Engineering ────────────────────────────────────────
print("Building Spatial Features...")
H, W = fine_shape
r, c = np.meshgrid(np.arange(H), np.arange(W), indexing='ij')

# Latitude and Longitude grids
lat = (fine_t.f + r * fine_t.e).astype(np.float32)
lon = (fine_t.c + c * fine_t.a).astype(np.float32)

# Spatial lag (local neighborhood average of NO2)
no2_lag = uniform_filter(
    np.nan_to_num(no2_resampled, nan=np.nanmean(no2_resampled)), size=5
).astype(np.float32)

X_full = np.stack([no2_resampled, ndvi, pop, lat, lon, no2_lag], axis=-1)
feature_names = ['NO2_coarse', 'NDVI', 'POP', 'LAT', 'LON', 'NO2_lag']

# ── 5. Cloud/Gap Masking & Train/Test Split ───────────────────────
valid_mask = ~np.isnan(X_full).any(axis=-1)
X_valid = X_full[valid_mask]
y_valid = no2_resampled[valid_mask]

print(f"Valid pixels for ML: {valid_mask.sum():,} ({valid_mask.mean()*100:.1f}%)")

X_temp, X_test, y_temp, y_test = train_test_split(X_valid, y_valid, test_size=0.15, random_state=42)
X_train, X_val, y_train, y_val = train_test_split(X_temp, y_temp, test_size=0.176, random_state=42)

# ── 6. Machine Learning Model Training ────────────────────────────
models = {}

print("\nTraining Random Forest...")
rf = RandomForestRegressor(n_estimators=200, max_depth=15, min_samples_leaf=10, n_jobs=-1, random_state=42)
rf.fit(X_train, y_train)
p_rf = rf.predict(X_val)
models['RandomForest'] = (rf, r2_score(y_val, p_rf), np.sqrt(mean_squared_error(y_val, p_rf)))

if XGB_AVAILABLE:
    print("Training XGBoost...")
    xgb_model = xgb.XGBRegressor(n_estimators=300, max_depth=8, learning_rate=0.05, n_jobs=-1, random_state=42)
    xgb_model.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=False)
    p_xgb = xgb_model.predict(X_val)
    models['XGBoost'] = (xgb_model, r2_score(y_val, p_xgb), np.sqrt(mean_squared_error(y_val, p_xgb)))

# Select best model
best_name = max(models, key=lambda k: models[k][1])
best_model = models[best_name][0]
print(f"\nBest model selected: {best_name} (Val R² = {models[best_name][1]:.4f})")

# Unseen test validation
test_pred = best_model.predict(X_test)
test_r2 = r2_score(y_test, test_pred)
test_rmse = np.sqrt(mean_squared_error(y_test, test_pred))
print(f"Unseen Test Set ── R²: {test_r2:.4f} | RMSE: {test_rmse:.5f}")

# ── 7. Full Map Prediction ────────────────────────────────────────
print("\nPredicting full 500m map for Indore...")
flat = X_full.reshape(-1, 6)
nan_rows = np.isnan(flat).any(axis=1)
flat[nan_rows] = 0

pred = np.zeros(flat.shape[0], dtype=np.float32)
batch_size = 1_000_000

for i in range(0, len(flat), batch_size):
    pred[i:i+batch_size] = best_model.predict(flat[i:i+batch_size])

no2_out = pred.reshape(H, W).astype(np.float32)
no2_out[~valid_mask] = np.nan

# ── 8. Save Output GeoTIFF ────────────────────────────────────────
print(f"\nSaving Output GeoTIFF...")
out_meta = fine_meta.copy()
out_meta.update(dtype='float32', count=1, nodata=np.nan, compress='lzw')

with rasterio.open(OUT_TIF_PATH, 'w', **out_meta) as dst:
    dst.write(no2_out, 1)
print(f"Saved: {OUT_TIF_PATH}")

# ── 9. Generate Visualization Plot ────────────────────────────────
print("Generating Plots...")
fig, ax = plt.subplots(2, 3, figsize=(16, 10))
fig.suptitle(f"Indore NO2 Downscaling ({best_name}) | R²={test_r2:.3f} | RMSE={test_rmse:.4f}", fontsize=14, fontweight='bold')

p2, p98 = lambda x: np.nanpercentile(x, 2), lambda x: np.nanpercentile(x, 98)

# Original NO2
ax[0,0].imshow(no2_coarse, cmap='YlOrRd', aspect='auto', vmin=p2(no2_coarse), vmax=p98(no2_coarse))
ax[0,0].set_title('Original Coarse NO₂ (~7km)')

# Downscaled NO2
im = ax[0,1].imshow(no2_out, cmap='YlOrRd', aspect='auto', vmin=p2(no2_out), vmax=p98(no2_out))
ax[0,1].set_title(f'Downscaled NO₂ 500m')
plt.colorbar(im, ax=ax[0,1], fraction=0.046)

# NDVI
ax[0,2].imshow(ndvi, cmap='RdYlGn', aspect='auto', vmin=-0.2, vmax=0.8)
ax[0,2].set_title('NDVI (Vegetation Index)')

# Scatter plot
idx = np.random.choice(len(y_test), min(30000, len(y_test)), replace=False)
ax[1,0].scatter(y_test[idx], test_pred[idx], s=2, alpha=0.3, color='steelblue')
lm = [min(y_test.min(), test_pred.min()), max(y_test.max(), test_pred.max())]
ax[1,0].plot(lm, lm, 'r--', lw=1.5)
ax[1,0].set(title=f'Test Set Predicted vs Actual', xlabel='Actual NO₂', ylabel='Predicted NO₂')

# Residuals
residuals = test_pred[idx] - y_test[idx]
ax[1,1].hist(residuals, bins=50, color='steelblue', edgecolor='white', alpha=0.8)
ax[1,1].axvline(0, color='r', ls='--')
ax[1,1].set(title='Residuals Distribution', xlabel='Predicted − Actual')

# Feature Importance
imp = best_model.feature_importances_
si = np.argsort(imp)
ax[1,2].barh([feature_names[i] for i in si], imp[si], color='steelblue')
ax[1,2].set_title('Feature Importance')

plt.tight_layout()
plt.savefig(OUT_PLOT_PATH, dpi=150, bbox_inches='tight')
print(f"Saved plot: {OUT_PLOT_PATH}")
print("\nPIPELINE COMPLETE!")
