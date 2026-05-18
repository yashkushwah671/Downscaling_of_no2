"""
NO2 Downscaling Pipeline (Compact Version)
Input : NO2.tif, NDVI.tif, POP.tif
Output: output/no2_downscaled_500m.tif + results.png
"""
import numpy as np
import matplotlib.pyplot as plt
import rasterio
from rasterio.enums import Resampling
from scipy.ndimage import uniform_filter
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
import os, warnings
warnings.filterwarnings("ignore")

try:
    import xgboost as xgb; XGB = True
except: XGB = False

os.makedirs("output", exist_ok=True)
print("Pipeline starting...")

# ── Load files ────────────────────────────────────────────────────
def load(path):
    with rasterio.open(path) as s:
        d = s.read(1).astype(np.float32)
        d[d <= -9999] = np.nan
        d[d < 0]      = np.nan
        return d, s.meta.copy(), s.transform

no2_raw, _,        no2_t = load("NO2.tif")
ndvi,    fine_meta, fine_t = load("NDVI.tif")
pop,     _,        _      = load("POP.tif")
ndvi[(ndvi < -1) | (ndvi > 1)] = np.nan
fine_shape = ndvi.shape
print(f"Loaded — NO2:{no2_raw.shape} NDVI:{ndvi.shape} POP:{pop.shape}")

# ── Resample NO2 → 500m ───────────────────────────────────────────
with rasterio.open("NO2.tif") as s:
    no2 = s.read(1, out_shape=fine_shape,
                 resampling=Resampling.bilinear).astype(np.float32)
no2[no2 <= -9999] = np.nan
no2[no2 < 0]      = np.nan


# ── Features ──────────────────────────────────────────────────────
H, W = fine_shape
r, c = np.meshgrid(np.arange(H), np.arange(W), indexing='ij')
lat  = (fine_t.f + r * fine_t.e).astype(np.float32)
lon  = (fine_t.c + c * fine_t.a).astype(np.float32)
lag  = uniform_filter(np.nan_to_num(no2, nan=np.nanmean(no2)), 5).astype(np.float32)

X_full = np.stack([no2, ndvi, pop, lat, lon, lag], axis=-1)
fnames = ['NO2_coarse','NDVI','POP','LAT','LON','NO2_lag']

# ── Mask + flatten ────────────────────────────────────────────────
mask   = ~np.isnan(X_full).any(axis=-1)
X_v    = X_full[mask]
y_v    = no2[mask]
print(f"Valid pixels: {mask.sum():,} / {mask.size:,} ({mask.mean()*100:.1f}%)")

# ── Split 70/15/15 ────────────────────────────────────────────────
Xt, X_test, yt, y_test = train_test_split(X_v, y_v, test_size=0.15, random_state=42)
X_train, X_val, y_train, y_val = train_test_split(Xt, yt, test_size=0.176, random_state=42)
print(f"Split — Train:{len(X_train):,} Val:{len(X_val):,} Test:{len(X_test):,}")

# ── Train models ──────────────────────────────────────────────────
models = {}

print("Training Random Forest...")
rf = RandomForestRegressor(200, max_depth=15, min_samples_leaf=10,
                           n_jobs=-1, random_state=42)
rf.fit(X_train, y_train)
p = rf.predict(X_val)
models['RF'] = (rf, r2_score(y_val,p),
                np.sqrt(mean_squared_error(y_val,p)),
                mean_absolute_error(y_val,p))
print(f"  RF  → R²:{models['RF'][1]:.4f}  RMSE:{models['RF'][2]:.5f}")

if XGB:
    print("Training XGBoost...")
    xm = xgb.XGBRegressor(300, max_depth=8, learning_rate=0.05,
                           subsample=0.8, n_jobs=-1, random_state=42, verbosity=0)
    xm.fit(X_train, y_train, eval_set=[(X_val,y_val)], verbose=False)
    p = xm.predict(X_val)
    models['XGB'] = (xm, r2_score(y_val,p),
                     np.sqrt(mean_squared_error(y_val,p)),
                     mean_absolute_error(y_val,p))
    print(f"  XGB → R²:{models['XGB'][1]:.4f}  RMSE:{models['XGB'][2]:.5f}")

best_name = max(models, key=lambda k: models[k][1])
best      = models[best_name][0]
print(f"Best model: {best_name}")

# ── Test set (unseen) validation ──────────────────────────────────
tp   = best.predict(X_test)
r2   = r2_score(y_test, tp)
rmse = np.sqrt(mean_squared_error(y_test, tp))
mae  = mean_absolute_error(y_test, tp)
bias = np.mean(tp - y_test)
print(f"\n── UNSEEN TEST RESULTS ──")
print(f"R²:{r2:.4f}  RMSE:{rmse:.5f}  MAE:{mae:.5f}  Bias:{bias:.5f}")

# ── Full map prediction (batch) ───────────────────────────────────
print("\nPredicting full 500m map...")
flat   = X_full.reshape(-1, 6)
nan_r  = np.isnan(flat).any(axis=1)
flat[nan_r] = 0
pred   = np.zeros(flat.shape[0], dtype=np.float32)
bs     = 1_000_000
for i in range(0, len(flat), bs):
    pred[i:i+bs] = best.predict(flat[i:i+bs])
    print(f"  {min(i+bs,len(flat))/len(flat)*100:.0f}%", end='\r')

no2_out = pred.reshape(H, W).astype(np.float32)
no2_out[~mask] = np.nan
print(f"\nDone! Range: {np.nanmin(no2_out):.4f} – {np.nanmax(no2_out):.4f}")

# ── Save GeoTIFF ──────────────────────────────────────────────────
meta = fine_meta.copy()
meta.update(dtype='float32', count=1, nodata=np.nan, compress='lzw')
with rasterio.open("output/no2_downscaled_500m.tif", 'w', **meta) as dst:
    dst.write(no2_out, 1)
print("Saved: output/no2_downscaled_500m.tif")

# ── Plots ─────────────────────────────────────────────────────────
fig, ax = plt.subplots(2, 3, figsize=(16, 10))
fig.suptitle(f"NO2 Downscaling — {best_name}  |  R²={r2:.3f}  RMSE={rmse:.4f}", fontsize=13)

p2, p98 = lambda x: np.nanpercentile(x, 2), lambda x: np.nanpercentile(x, 98)

ax[0,0].imshow(no2_raw, cmap='YlOrRd', aspect='auto', vmin=p2(no2_raw), vmax=p98(no2_raw))
ax[0,0].set_title('Coarse NO₂ (~7km)')

im = ax[0,1].imshow(no2_out, cmap='YlOrRd', aspect='auto', vmin=p2(no2_out), vmax=p98(no2_out))
ax[0,1].set_title(f'Downscaled NO₂ 500m ({best_name})')
plt.colorbar(im, ax=ax[0,1], fraction=0.046)

ax[0,2].imshow(ndvi, cmap='RdYlGn', aspect='auto', vmin=-0.2, vmax=0.8)
ax[0,2].set_title('NDVI')

idx = np.random.choice(len(y_test), min(30000, len(y_test)), replace=False)
ax[1,0].scatter(y_test[idx], tp[idx], s=2, alpha=0.3, color='steelblue')
lm = [min(y_test.min(), tp.min()), max(y_test.max(), tp.max())]
ax[1,0].plot(lm, lm, 'r--', lw=1.5)
ax[1,0].set(title=f'Predicted vs Actual  R²={r2:.4f}',
            xlabel='Actual NO₂', ylabel='Predicted NO₂')

res = tp[idx] - y_test[idx]
ax[1,1].hist(res, bins=50, color='steelblue', edgecolor='white', alpha=0.8)
ax[1,1].axvline(0, color='r', ls='--'); ax[1,1].axvline(res.mean(), color='orange')
ax[1,1].set(title='Residuals', xlabel='Predicted − Actual')

imp = best.feature_importances_
si  = np.argsort(imp)
ax[1,2].barh([fnames[i] for i in si], imp[si], color='steelblue')
ax[1,2].set_title('Feature Importance')

plt.tight_layout()
plt.savefig("output/results.png", dpi=150, bbox_inches='tight')
plt.show()
print("Plot saved: output/results.png")
print("\nPIPELINE COMPLETE!")