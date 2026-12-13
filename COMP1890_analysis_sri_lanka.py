"""
The geography of household living-conditions deprivation in Sri Lanka:
a spatial analysis of the 2012 Census of Population and Housing at
Divisional Secretariat (DS) Division level (n = 331).

Usage: python COMP1890_analysis_sri_lanka.py <path-to-gig-data> <output-folder>
Run time: about 1 minute on a laptop (the exhaustive GWR bandwidth search runs ~180 fits, twice).
"""
import json, sys
from pathlib import Path
import numpy as np
import pandas as pd
import geopandas as gpd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
from shapely.geometry import Polygon, MultiPolygon, Point
from shapely.validation import make_valid
from scipy import stats
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
import libpysal
from libpysal.weights import Queen, KNN
from esda.moran import Moran, Moran_Local
import spreg
from mgwr.gwr import GWR
from mgwr.sel_bw import Sel_BW

GIG = Path(sys.argv[1])
OUT = Path(sys.argv[2]); OUT.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "figure.dpi": 300, "hatch.linewidth": 0.6})
R = {}
SEED = 42

# ------------------------------------------------------------------ 1. Boundaries
def depth(x):
    d = 0
    while isinstance(x, list):
        x = x[0]; d += 1
    return d

def to_geom(coords):
    """gig-data stores either a polygon (list of rings) or a multipolygon (list of polygons)."""
    polys = [coords] if depth(coords) == 3 else coords
    parts = []
    for p in polys:
        rings = [r for r in p if len(r) >= 4]
        if not rings:
            continue
        parts.append(Polygon(rings[0], rings[1:]))
    g = make_valid(MultiPolygon(parts) if len(parts) > 1 else parts[0])
    if g.geom_type == "GeometryCollection":
        g = MultiPolygon([q for q in g.geoms if q.geom_type == "Polygon"] +
                         [pp for q in g.geoms if q.geom_type == "MultiPolygon" for pp in q.geoms])
    return g

ents = pd.read_csv(GIG / "ents/dsd.tsv", sep="\t")
geoms = {f.stem: to_geom(json.loads(f.read_text())) for f in sorted((GIG / "geo/dsd").glob("*.json"))}
ents = ents[ents["id"].isin(geoms)]
gdf = gpd.GeoDataFrame(ents[["id", "name", "province_id", "district_id"]],
                       geometry=[geoms[i] for i in ents["id"]], crs="EPSG:4326")
gdf = gdf.to_crs("EPSG:5235")          # SLD99 / Sri Lanka Grid 1999 (metres)
R["n_dsd"] = len(gdf)
R["invalid_fixed"] = int(sum(not g.is_valid for g in gdf.geometry))

prov_names = {"LK-1": "Western", "LK-2": "Central", "LK-3": "Southern", "LK-4": "Northern",
              "LK-5": "Eastern", "LK-6": "North Western", "LK-7": "North Central",
              "LK-8": "Uva", "LK-9": "Sabaragamuwa"}
dist = pd.read_csv(GIG / "ents/district.tsv", sep="\t")[["id", "name"]].rename(columns={"id": "district_id", "name": "district"})
gdf = gdf.merge(dist, on="district_id", how="left")
gdf["province"] = gdf["province_id"].map(prov_names)

# ------------------------------------------------------------------ 2. Census tables
def tab(name):
    t = pd.read_csv(GIG / f"gig2/{name}.regions.2012.tsv", sep="\t")
    t = t[t["entity_id"].isin(gdf["id"])].drop(columns=[c for c in ["region_id"] if c in t]).set_index("entity_id")
    return t.astype(float)

light, toilet = tab("social-household-lighting"), tab("social-household-toilet_facilities")
water, cook = tab("social-household-source_of_drinking_water"), tab("social-household-cooking_fuel")
floor, wall, roof = tab("social-household-floor_type"), tab("social-household-wall_type"), tab("social-household-roof_type")
edu, econ = tab("education-educational-attainment"), tab("economy-economic-activity")
pop, age = tab("population-total"), tab("population-age_group")

pct = lambda num, den: 100 * num / den
ind = pd.DataFrame(index=gdf["id"])
ind["no_electricity"] = pct(light.total_households - light.electricity_national_electricity_network
                            - light.electricity_rural_hydro_electricity_projects, light.total_households)
ind["unimproved_toilet"] = pct(toilet.direct_pit + toilet.other + toilet.not_using_a_toilet, toilet.total_households)
ind["unsafe_water"] = pct(water.unprotected_well + water["river/tank/stream"] + water.other, water.total_households)
ind["firewood"] = pct(cook.fire_wood, cook.total_households)
ind["poor_floor"] = pct(floor.mud + floor.sand + floor.other, floor.total_housing_units)
ind["poor_wall"] = pct(wall.mud + wall["cadjan/palmyrah"] + wall["plank/metal_sheet"] + wall.other, wall.total_housing_units)
ind["poor_roof"] = pct(roof["cadjan/palmyrah/straw"] + roof.other, roof.total_housing_units)
IND = list(ind.columns)

edu_tot = edu.sum(axis=1)
ind["no_schooling"] = pct(edu.no_schooling, edu_tot)
ind["al_plus"] = pct(edu.gce_advanced_level + edu.degree_and_above, edu_tot)
ind["unemployment"] = pct(econ.unemployed, econ.employed + econ.unemployed)
ind["inactive"] = pct(econ.economically_not_active, econ.sum(axis=1))
ind["age60plus"] = pct(age[["60_~_69", "70_~_79", "80_~_89", "90_and_above"]].sum(axis=1), age.total_population)
ind["population"] = pop.total_population
gdf = gdf.merge(ind, left_on="id", right_index=True, how="left")
R["missing"] = {c: int(gdf[c].isna().sum()) for c in IND + ["no_schooling", "al_plus", "unemployment"]}

gdf["area_km2"] = gdf.area / 1e6
gdf["ln_density"] = np.log(gdf["population"] / gdf["area_km2"])
colombo = gpd.GeoSeries([Point(79.8612, 6.9271)], crs=4326).to_crs(5235).iloc[0]
gdf["dist_colombo_km"] = gdf.centroid.distance(colombo) / 1000
gdf["north_east"] = gdf["province_id"].isin(["LK-4", "LK-5"]).astype(int)   # former conflict-affected provinces

# ------------------------------------------------------------------ 3. Composite index (PCA)
X = StandardScaler().fit_transform(gdf[IND])
pca = PCA(random_state=SEED).fit(X)
pc1 = pca.transform(X)[:, 0]
load = pd.Series(pca.components_[0], index=IND)
if load.mean() < 0:                     # orient so that higher = more deprived
    pc1, load = -pc1, -load
gdf["ldi"] = (pc1 - pc1.mean()) / pc1.std()
R["pca_var_explained"] = [round(float(v) * 100, 1) for v in pca.explained_variance_ratio_[:3]]
R["pca_loadings"] = load.round(3).to_dict()
# standardised Cronbach's alpha from the mean inter-item correlation
k_ = len(IND); C = np.corrcoef(gdf[IND].values.T); rbar = (C.sum() - k_) / (k_ * (k_ - 1))
alpha_std = k_ * rbar / (1 + (k_ - 1) * rbar)
R["cronbach_alpha_std"] = round(float(alpha_std), 3)

desc = gdf[IND + ["no_schooling", "al_plus", "unemployment", "age60plus", "ln_density", "dist_colombo_km"]].describe().T
desc.to_csv(OUT / "descriptives.csv"); R["desc"] = desc.round(2).to_dict(orient="index")
pv = gdf.groupby("province")["ldi"].mean().sort_values(ascending=False).round(2)
R["ldi_by_province"] = pv.to_dict()
R["top10"] = gdf.nlargest(10, "ldi")[["name", "district", "ldi"]].round(2).values.tolist()
R["bottom5"] = gdf.nsmallest(5, "ldi")[["name", "district", "ldi"]].round(2).values.tolist()
kw = stats.kruskal(*[g["ldi"].values for _, g in gdf.groupby("province")])
R["kruskal_province"] = (round(float(kw.statistic), 1), float(kw.pvalue))

# ------------------------------------------------------------------ 4. Spatial weights
wq = Queen.from_dataframe(gdf, use_index=False, silence_warnings=True)
R["queen_components"] = int(wq.n_components)          # boundaries digitised separately -> slivers/gaps
wf = libpysal.weights.fuzzy_contiguity(gdf, buffering=True, buffer=100, silence_warnings=True)
R["fuzzy_components"] = int(wf.n_components); R["fuzzy_islands"] = [gdf.loc[i, "name"] for i in wf.islands]
wk1 = KNN.from_dataframe(gdf, k=1)
w = libpysal.weights.w_union(wf, wk1, silence_warnings=True)   # every DSD gets >= 1 neighbour
nbrs = {k: set(v) for k, v in w.neighbors.items()}
cent_xy = np.column_stack([gdf.centroid.x, gdf.centroid.y])
W0 = libpysal.weights.W({k: list(v) for k, v in nbrs.items()}, silence_warnings=True)
while W0.n_components > 1:                      # connect stray components (Delft-Karainagar) to the mainland
    lab_ = W0.component_labels; main = np.bincount(lab_).argmax()
    small = np.where(lab_ != main)[0]; big = np.where(lab_ == main)[0]
    d_ = np.linalg.norm(cent_xy[small][:, None, :] - cent_xy[big][None, :, :], axis=2)
    a_, b_ = np.unravel_index(d_.argmin(), d_.shape); a_, b_ = int(small[a_]), int(big[b_])
    nbrs[a_].add(b_); nbrs[b_].add(a_)
    R.setdefault("manual_links", []).append([gdf.loc[a_, "name"], gdf.loc[b_, "name"]])
    W0 = libpysal.weights.W({k: list(v) for k, v in nbrs.items()}, silence_warnings=True)
w = W0
R["final_components"] = int(w.n_components)
w.transform = "r"
R["w_mean_neigh"] = round(float(w.mean_neighbors), 2)
R["w_min_neigh"] = int(w.min_neighbors); R["w_max_neigh"] = int(w.max_neighbors)

# --- spatial imputation of 5 DSDs missing from the source education/economic tables
miss_cols = ["no_schooling", "al_plus", "unemployment", "inactive"]
gdf["imputed"] = gdf[miss_cols].isna().any(axis=1)
R["imputed_dsd"] = gdf.loc[gdf.imputed, ["name", "district"]].values.tolist()
for c in miss_cols:
    for i in gdf.index[gdf[c].isna()]:
        nb = [j for j in w.neighbors[i] if not np.isnan(gdf.at[j, c])]
        gdf.at[i, c] = gdf.loc[nb, c].mean()
wk6 = KNN.from_dataframe(gdf, k=6); wk6.transform = "r"

# ------------------------------------------------------------------ 5. Global / local autocorrelation
np.random.seed(SEED)
for v in ["ldi"] + IND:
    m = Moran(gdf[v], w, permutations=999)
    R[f"moran_{v}"] = (round(float(m.I), 3), float(m.p_sim), round(float(m.z_sim), 2))
mk = Moran(gdf["ldi"], wk6, permutations=999)
R["moran_ldi_knn6"] = (round(float(mk.I), 3), float(mk.p_sim))

lisa = Moran_Local(gdf["ldi"], w, permutations=999, seed=SEED)
lab = {1: "High-High (hotspot)", 2: "Low-High", 3: "Low-Low (coldspot)", 4: "High-Low"}
gdf["lisa"] = np.where(lisa.p_sim < 0.05, pd.Series(lisa.q).map(lab), "Not significant")
R["lisa_counts"] = gdf["lisa"].value_counts().to_dict()
hot = gdf[gdf.lisa == "High-High (hotspot)"]
R["hot_by_district"] = hot["district"].value_counts().to_dict()
R["hot_by_province"] = hot["province"].value_counts().to_dict()
cold = gdf[gdf.lisa == "Low-Low (coldspot)"]
R["cold_by_district"] = cold["district"].value_counts().to_dict()
# Robustness: hotspots significant at the stricter p < 0.01 level
R["lisa_hot_p01"] = int(((lisa.p_sim < 0.01) & (lisa.q == 1)).sum())

# ------------------------------------------------------------------ 6. Regression
xv = ["no_schooling", "unemployment", "age60plus", "ln_density", "north_east"]
y = gdf[["ldi"]].values; Xr = gdf[xv].values
corr = gdf[xv[:-1] + ["al_plus"]].corr().round(2); corr.to_csv(OUT / "corr.csv")
ols = spreg.OLS(y, Xr, w=w, spat_diag=True, moran=True, white_test=True, name_y="LDI", name_x=xv, name_w="queen+")
lag = spreg.ML_Lag(y, Xr, w=w, name_y="LDI", name_x=xv, name_w="queen+")
err = spreg.ML_Error(y, Xr, w=w, name_y="LDI", name_x=xv, name_w="queen+")
for n, m in [("ols", ols), ("ml_lag", lag), ("ml_error", err)]:
    (OUT / f"{n}.txt").write_text(m.summary)

def tbl(m):
    z = m.z_stat if hasattr(m, "z_stat") else m.t_stat
    names = list(m.name_x)
    while len(names) < m.betas.shape[0]:
        names.append("lambda")
    return {n: (round(float(m.betas[i][0]), 3), round(float(z[i][0]), 2), float(z[i][1]))
            for i, n in enumerate(names) if i < len(z)}

# VIFs (auxiliary regressions)
vif = {c: round(float(1 / (1 - spreg.OLS(gdf[[c]].values, gdf[[k for k in xv if k != c]].values).r2)), 2) for c in xv}
R["vif"] = vif
R["ols"] = {"coef": tbl(ols), "r2": round(float(ols.r2), 3), "adj_r2": round(float(ols.ar2), 3),
            "aic": round(float(ols.aic), 1), "jb_p": float(ols.jarque_bera["pvalue"]),
            "bp_p": float(ols.breusch_pagan["pvalue"]),
            "moran_res": (round(float(ols.moran_res[0]), 3), float(ols.moran_res[2])),
            "lm_lag": (round(float(ols.lm_lag[0]), 2), float(ols.lm_lag[1])),
            "lm_err": (round(float(ols.lm_error[0]), 2), float(ols.lm_error[1])),
            "rlm_lag": (round(float(ols.rlm_lag[0]), 2), float(ols.rlm_lag[1])),
            "rlm_err": (round(float(ols.rlm_error[0]), 2), float(ols.rlm_error[1]))}
R["ml_lag"] = {"coef": tbl(lag), "pr2": round(float(lag.pr2), 3), "aic": round(float(lag.aic), 1)}
R["ml_err"] = {"coef": tbl(err), "pr2": round(float(err.pr2), 3), "aic": round(float(err.aic), 1)}
gdf["ols_resid"] = ols.u.flatten()
keep = ~gdf["imputed"].values
w_sub = libpysal.weights.w_subset(w, [i for i in w.id_order if keep[i]], silence_warnings=True); w_sub.transform = "r"
err_sub = spreg.ML_Error(y[keep], Xr[keep], w=w_sub, name_y="LDI", name_x=xv)
R["ml_err_excl_imputed"] = tbl(err_sub)
m_lag_res = Moran(lag.u.flatten(), w, permutations=999)
R["moran_lag_resid"] = (round(float(m_lag_res.I), 3), float(m_lag_res.p_sim))
m_err_res = Moran(err.e_filtered.flatten(), w, permutations=999)
R["moran_err_resid"] = (round(float(m_err_res.I), 3), float(m_err_res.p_sim))
# lag model impacts (total = direct+indirect approx via 1/(1-rho))
rho = float(lag.rho); R["lag_rho"] = round(rho, 3); R["lag_multiplier"] = round(1 / (1 - rho), 2)

# ------------------------------------------------------------------ 7. GWR (local relationships)
coords = np.column_stack([gdf.centroid.x, gdf.centroid.y])
xg = ["no_schooling", "unemployment", "age60plus", "ln_density"]   # NE dummy dropped: region captured locally
Xg = gdf[xg].values; Xg = (Xg - Xg.mean(0)) / Xg.std(0)
yg = (y - y.mean()) / y.std()
# exhaustive search: golden-section search stopped at a local AICc minimum (bw = 52) on these data
BW_SEARCH = dict(criterion="AICc", search_method="interval", interval=1, bw_min=20, bw_max=200)
bw = Sel_BW(coords, yg, Xg, kernel="bisquare", fixed=False).search(**BW_SEARCH)
gwr = GWR(coords, yg, Xg, bw, kernel="bisquare", fixed=False).fit()
R["gwr_bw"] = int(bw)
R["gwr_aicc"] = round(float(gwr.aicc), 1); R["gwr_r2"] = round(float(gwr.R2), 3); R["gwr_adj_r2"] = round(float(gwr.adj_R2), 3)
# global OLS AICc on the same standardised data, using the same formula as mgwr
n = len(gdf); Xc = np.column_stack([np.ones(n), Xg])
beta = np.linalg.lstsq(Xc, yg, rcond=None)[0]; rss = float(((yg - Xc @ beta) ** 2).sum()); trS = Xc.shape[1]
R["ols_std_aicc"] = round(n * np.log(rss / n) + n * np.log(2 * np.pi) + n * (n + trS) / (n - 2 - trS), 1)
tvals = gwr.filter_tvals()
for j, nm in enumerate(["const"] + xg):
    gdf[f"gwr_b_{nm}"] = gwr.params[:, j]
    gdf[f"gwr_t_{nm}"] = tvals[:, j]
    R[f"gwr_{nm}"] = {"min": round(float(gwr.params[:, j].min()), 3), "median": round(float(np.median(gwr.params[:, j])), 3),
                     "max": round(float(gwr.params[:, j].max()), 3), "pct_sig": round(float((tvals[:, j] != 0).mean() * 100), 1)}
gdf["gwr_localR2"] = gwr.localR2.flatten()
lc = gwr.local_collinearity()
cn = lc[2] if isinstance(lc, tuple) else lc
cn = np.asarray(cn).flatten()
gdf["gwr_local_cn"] = cn
R["gwr_local_cn_max"] = round(float(cn.max()), 1); R["gwr_pct_cn_over30"] = round(float((cn > 30).mean() * 100), 1)
R["gwr_mc_note"] = gdf.loc[cn > 30, "district"].value_counts().head(5).to_dict()
R["gwr_edu_strongest_districts"] = gdf.nlargest(30, "gwr_b_no_schooling")["district"].value_counts().head(4).to_dict()
R["gwr_edu_weakest_districts"] = gdf.nsmallest(30, "gwr_b_no_schooling")["district"].value_counts().head(4).to_dict()
R["gwr_local_r2_range"] = (round(float(gwr.localR2.min()), 2), round(float(gwr.localR2.max()), 2))
# robustness: GWR re-fitted without the 5 imputed DSDs
keep_g = ~gdf["imputed"].values
yk = gdf.loc[keep_g, ["ldi"]].values; yk = (yk - yk.mean()) / yk.std()
Xk = gdf.loc[keep_g, xg].values; Xk = (Xk - Xk.mean(0)) / Xk.std(0)
bw_k = Sel_BW(coords[keep_g], yk, Xk, kernel="bisquare", fixed=False).search(**BW_SEARCH)
gwr_k = GWR(coords[keep_g], yk, Xk, bw_k, kernel="bisquare", fixed=False).fit()
north_k = gdf.loc[keep_g, "province_id"].eq("LK-4").values
tk = gwr_k.filter_tvals()[:, 1]
R["gwr_excl_imputed"] = {"n": int(keep_g.sum()), "bw": int(bw_k),
    "north_mean_b_edu": round(float(gwr_k.params[north_k, 1].mean()), 2),
    "rest_mean_b_edu": round(float(gwr_k.params[~north_k, 1].mean()), 2),
    "north_sig_negative": int(((tk < 0) & north_k).sum()), "north_n": int(north_k.sum())}
north_all = gdf["province_id"].eq("LK-4").values
R["gwr_full_north_mean_b_edu"] = round(float(gwr.params[north_all, 1].mean()), 2)
R["gwr_full_north_sig_negative"] = int(((tvals[:, 1] < 0) & north_all).sum())
sig_pos = gdf[gdf["gwr_t_no_schooling"] > 0]
R["gwr_edu_sig_positive_n"] = int(len(sig_pos)); R["gwr_edu_sig_negative_n"] = int((gdf["gwr_t_no_schooling"] < 0).sum())
R["gwr_edu_sig_positive_by_province"] = sig_pos["province"].value_counts().to_dict()
R["gwr_edu_sig_positive_by_district"] = sig_pos["district"].value_counts().to_dict()
R["local_r2_lowest_districts"] = gdf.groupby("district")["gwr_localR2"].mean().nsmallest(4).round(2).to_dict()
R["local_r2_highest_districts"] = gdf.groupby("district")["gwr_localR2"].mean().nlargest(4).round(2).to_dict()
# bandwidth sensitivity: re-fit GWR at 0.75x and 1.5x the AICc bandwidth
R["gwr_bw_sensitivity"] = {}
for bw_s in sorted({int(round(bw * 0.75)), int(bw), int(round(bw * 1.5)), 52}):
    g_s = GWR(coords, yg, Xg, bw_s, kernel="bisquare", fixed=False).fit()
    t_s = g_s.filter_tvals()[:, 1]
    R["gwr_bw_sensitivity"][bw_s] = {
        "aicc": round(float(g_s.aicc), 1),
        "north_mean_b_edu": round(float(g_s.params[north_all, 1].mean()), 2),
        "north_sig_negative": int(((t_s < 0) & north_all).sum()), "north_n": int(north_all.sum()),
        "sig_positive_n": int((t_s > 0).sum()),
        "sig_positive_eastern": int(((t_s > 0) & gdf["province_id"].eq("LK-5").values).sum())}
# Monte Carlo spatial variability test is slow; use std of local params instead
R["gwr_param_sd"] = {nm: round(float(gwr.params[:, j].std()), 3) for j, nm in enumerate(["const"] + xg)}

# ------------------------------------------------------------------ 8. Figures
# Figures are drawn at their printed size (6.4 in wide) so that 7-8 pt text stays legible.
plt.rcParams.update({"font.size": 7.5, "axes.titlesize": 8, "legend.fontsize": 7, "legend.title_fontsize": 7})
districts = gdf.dissolve("district_id")
provinces = gdf.dissolve("province_id")
def frame(ax, title):
    districts.boundary.plot(ax=ax, color="white", lw=0.25)
    provinces.boundary.plot(ax=ax, color="#333333", lw=0.5)
    ax.set_title(title, loc="left"); ax.set_axis_off()
LEG = {"loc": "center left", "bbox_to_anchor": (1.04, 0.35), "frameon": False}
def minus(ax):  # proper minus signs in class-break legends
    lg = ax.get_legend()
    if lg:
        for t in lg.get_texts(): t.set_text(t.get_text().replace("-", "\u2212"))

# Fig 3: indicator maps (2 x 2)
# (Fig 1 = workflow diagram, Graphviz; Fig 2 = QGIS check, qgis_check.py)
fig, axs = plt.subplots(2, 2, figsize=(6.4, 7.6))
for ax, (v, t) in zip(axs.flat, [("no_electricity", "(a) No electricity for lighting"), ("unimproved_toilet", "(b) Unimproved or no toilet"),
                                 ("unsafe_water", "(c) Unsafe drinking water"), ("poor_wall", "(d) Non-durable walls")]):
    gdf.plot(v, ax=ax, cmap="YlOrRd", scheme="quantiles", k=5, lw=0, legend=True,
             legend_kwds={**LEG, "title": "% households", "fmt": "{:.1f}"})
    frame(ax, t); minus(ax)
plt.subplots_adjust(wspace=0.55, hspace=0.12, left=0.0, right=0.82)
plt.savefig(OUT / "fig3_indicators.png", bbox_inches="tight"); plt.close()

# Fig 4: LDI map + loadings + province bars
fig = plt.figure(figsize=(6.4, 4.4))
ax1 = fig.add_axes([0.0, 0.0, 0.33, 0.93])
gdf.plot("ldi", ax=ax1, cmap="RdPu", scheme="quantiles", k=5, lw=0, legend=True,
         legend_kwds={**LEG, "bbox_to_anchor": (0.95, 0.2), "title": "LDI (z-score)", "fmt": "{:.2f}"})
frame(ax1, "(a) Deprivation index (LDI)"); minus(ax1)
ax2 = fig.add_axes([0.66, 0.56, 0.33, 0.37])
lo = load.sort_values()
pretty = {"no_electricity": "No electricity", "unimproved_toilet": "Unimproved toilet", "unsafe_water": "Unsafe water",
          "firewood": "Firewood cooking", "poor_floor": "Earth/sand floor", "poor_wall": "Non-durable walls", "poor_roof": "Thatched roof"}
ax2.barh([pretty[i] for i in lo.index], lo.values, color="#8c3b74")
ax2.set_title(f"(b) PC1 loadings ({R['pca_var_explained'][0]}% of variance)", loc="left"); ax2.spines[["top", "right"]].set_visible(False)
ax3 = fig.add_axes([0.66, 0.07, 0.33, 0.36])
pv2 = gdf.groupby("province")["ldi"].mean().sort_values()
ax3.barh(pv2.index, pv2.values, color=["#8c3b74" if v > 0 else "#9bb7d4" for v in pv2.values])
ax3.axvline(0, color="grey", lw=0.6); ax3.set_title("(c) Mean LDI by province", loc="left"); ax3.spines[["top", "right"]].set_visible(False)
ax3.set_xlabel("Mean LDI (z-score)")
plt.savefig(OUT / "fig4_ldi.png", bbox_inches="tight"); plt.close()

# Fig 5: Moran scatter + LISA
fig, axs = plt.subplots(1, 2, figsize=(6.4, 3.9), gridspec_kw={"width_ratios": [1, 1.05]})
z = gdf["ldi"].values; lz = libpysal.weights.lag_spatial(w, z)
cols = {"High-High (hotspot)": "#c51b7d", "Low-Low (coldspot)": "#2c7bb6", "Low-High": "#abd9e9", "High-Low": "#fdae61", "Not significant": "#bdbdbd"}
axs[0].scatter(z, lz, s=7, c=gdf["lisa"].map(cols), alpha=0.85, edgecolor="none")
b = np.polyfit(z, lz, 1); xx = np.linspace(z.min(), z.max(), 10); axs[0].plot(xx, b[0] * xx + b[1], color="black", lw=0.8)
axs[0].axhline(0, color="grey", lw=0.4); axs[0].axvline(0, color="grey", lw=0.4)
axs[0].set_xlabel("LDI (z-score)"); axs[0].set_ylabel("Spatial lag of LDI"); axs[0].spines[["top", "right"]].set_visible(False)
axs[0].set_title(f"(a) Moran scatterplot, I = {R['moran_ldi'][0]:.3f}", loc="left")
for k, c in cols.items():
    sub = gdf[gdf.lisa == k]
    if len(sub): sub.plot(ax=axs[1], color=c, lw=0)
frame(axs[1], "(b) LISA clusters (p < 0.05)")
axs[1].legend([plt.Rectangle((0, 0), 1, 1, color=c) for c in cols.values()],
              [f"{k} ({(gdf.lisa == k).sum()})" for k in cols], **{**LEG, "bbox_to_anchor": (0.97, 0.18)})
plt.subplots_adjust(wspace=0.25)
plt.savefig(OUT / "fig5_lisa.png", bbox_inches="tight"); plt.close()

# Fig 6: OLS residuals + GWR maps, each with a horizontal colour bar
fig, axs = plt.subplots(1, 3, figsize=(6.4, 4.1))
CB = {"orientation": "horizontal", "shrink": 0.8, "pad": 0.02, "aspect": 18}
r_lim = float(np.nanpercentile(np.abs(gdf["ols_resid"]), 98))
gdf.plot("ols_resid", ax=axs[0], cmap="RdBu_r", norm=TwoSlopeNorm(0, -r_lim, r_lim), lw=0, legend=True,
         legend_kwds={**CB, "label": "OLS residual (LDI units)", "extend": "both"})
frame(axs[0], f"(a) OLS residuals\n(Moran's I = {R['ols']['moran_res'][0]:.2f})")
vmax = np.abs(gdf.gwr_b_no_schooling).max()
gdf.plot("gwr_b_no_schooling", ax=axs[1], cmap="PuOr_r", vmin=-vmax, vmax=vmax, lw=0, legend=True,
         legend_kwds={**CB, "label": "Local coefficient (std.)"})
gdf[gdf.gwr_t_no_schooling == 0].plot(ax=axs[1], facecolor="none", edgecolor="#444444", hatch="////", lw=0)
frame(axs[1], "(b) GWR: % no schooling\n(hatched = not significant)")
gdf.plot("gwr_localR2", ax=axs[2], cmap="viridis", lw=0, legend=True, legend_kwds={**CB, "label": "Local R²"})
frame(axs[2], "(c) GWR local R²\n ")
plt.subplots_adjust(wspace=0.08)
plt.savefig(OUT / "fig6_regression.png", bbox_inches="tight"); plt.close()

gdf.drop(columns="geometry").to_csv(OUT / "dsd_analysis_table.csv", index=False)
gdf.to_file(OUT / "dsd_deprivation_2012.gpkg", driver="GPKG")
(OUT / "results.json").write_text(json.dumps(R, indent=1, default=str))
print(json.dumps(R, indent=1, default=str))
