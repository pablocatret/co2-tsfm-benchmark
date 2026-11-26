"""Offline scientific review of frozen forecasts; no hosted requests or refitting.

Produces independently traceable secondary analyses without changing the
registered protocol or original forecast/metric artifacts.
"""
from __future__ import annotations

import hashlib
import importlib.metadata
import json
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr

from co2_tsfm.causal import prepare_context

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/revision_20261016"
KEY = ["experiment", "series_id", "station_id", "cutoff_date"]
SEED = 20261016


def save(df: pd.DataFrame, name: str) -> None:
    df.to_csv(OUT / f"{name}.csv", index=False)
    df.to_parquet(OUT / f"{name}.parquet", index=False)


def rho_ci(x, y, rng):
    x, y = np.asarray(x, float), np.asarray(y, float)
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    ix = rng.integers(len(x), size=(5000, len(x)))
    a, b = rankdata(x[ix], axis=1), rankdata(y[ix], axis=1)
    a -= a.mean(axis=1, keepdims=True)
    b -= b.mean(axis=1, keepdims=True)
    den = np.sqrt((a*a).sum(axis=1)*(b*b).sum(axis=1))
    vals = np.divide((a*b).sum(axis=1), den, out=np.full(len(ix), np.nan), where=den>0)
    lo, hi = np.nanquantile(vals, [.025, .975])
    return len(x), float(spearmanr(x, y).statistic), float(lo), float(hi)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)
    pred = pd.read_parquet(ROOT / "results/predictions/tsfm_ai_benchmark.parquet")
    pred.cutoff_date = pred.cutoff_date.astype(str)
    index = {tuple(k): g.sort_values("lead") for k, g in pred.groupby(KEY + ["model_key"])}
    raw_rows = []
    for path in sorted((ROOT / "results/raw_api/cache").glob("*.json")):
        d = json.loads(path.read_text(encoding="utf-8"))
        if d.get("model_key") not in {"chronos_2", "timesfm_2_5", "sundial"}:
            continue
        exp, series, cutoff = d["case_key"].split("|")
        g = index.get((exp, series, series.split()[0], cutoff, d["model_key"]))
        if g is None:
            continue
        r = d["response"]
        o = r["outputs"][0]
        raw_mean = np.asarray(o["mean"], float).reshape(-1)
        q = {float(q["level"]): np.asarray(q["values"], float).reshape(-1)
             for q in o["quantile_predictions"]}
        errors = [float(np.max(np.abs(q[level]-g[f"q{level:g}"].to_numpy(float))))
                  for level in sorted(q)]
        raw_rows.append({**dict(zip(KEY, (exp, series, series.split()[0], cutoff))),
            "model_key": d["model_key"], "response_id": r["id"],
            "captured_utc": d["captured_utc"], "raw_path": path.relative_to(ROOT).as_posix(),
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "requested_payload_sha256": d["payload_sha256"],
            "input_points": r.get("input_points"), "truncated_from": r.get("truncated_from"),
            "prediction_length": len(raw_mean),
            "max_point_extraction_difference": float(np.max(np.abs(raw_mean-g.prediction_mean.to_numpy(float)))),
            "max_quantile_extraction_difference": max(errors),
            "q10_gt_q25": int((q[.1]>q[.25]).sum()),
            "q05_eq_q10_exact": int((q[.05]==q[.1]).sum()),
            "q90_eq_q95_exact": int((q[.9]==q[.95]).sum()),
            "point_equals_q50": bool(np.array_equal(raw_mean, q[.5])),
        })
    raw = pd.DataFrame(raw_rows)
    assert len(raw) == 567 and not raw.duplicated(KEY+["model_key"]).any()
    assert raw.max_point_extraction_difference.max() == 0
    assert raw.max_quantile_extraction_difference.max() == 0
    save(raw, "raw_response_verification")

    # Audit the MASE definition against every frozen window/method/horizon.
    daily = pd.read_parquet(ROOT / "data/derived/daily_series.parquet")
    daily.date = pd.to_datetime(daily.date)
    series = {s: g.set_index("date").co2_umol_mol for s,g in daily.groupby("series_id")}
    scales=[]
    windows = pred[KEY].drop_duplicates()
    for w in windows.itertuples(index=False):
        dates=pd.date_range(pd.Timestamp(w.cutoff_date)-pd.Timedelta(days=729), periods=730)
        y=np.asarray(prepare_context(series[w.series_id].reindex(dates).tolist(),
                                    max_gap=7, filter_iqr_outliers=True).values,float)
        scales.append({**dict(zip(KEY,w)), "daily_scale": np.abs(np.diff(y)).mean(),
                       "annual_scale": np.abs(y[365:]-y[:-365]).mean()})
    scales=pd.DataFrame(scales)
    save(scales,"history_mase_scales")
    baseline=pd.read_parquet(ROOT/"results/metrics/causal_baseline_metrics.parquet").rename(columns={"model":"method"})
    hosted=pd.read_parquet(ROOT/"results/metrics/tsfm_ai_benchmark.parquet").rename(columns={"model_key":"method"})
    fields=KEY+["horizon_days","method","mae","rmse","mase","smape"]
    metrics=pd.concat([baseline[fields],hosted[fields]],ignore_index=True)
    metrics.cutoff_date=metrics.cutoff_date.astype(str)
    metrics=metrics.merge(scales,on=KEY,validate="many_to_one")
    discrepancy=float(np.max(np.abs(metrics.mase-metrics.mae/metrics.daily_scale)))
    assert discrepancy < 1e-10
    metrics["mase_365"]=metrics.mae/metrics.annual_scale
    metrics["smape_percent"]=100*metrics.smape
    save(metrics,"verified_point_metrics")

    # Complete S4: all horizons, original station means/CIs, explicit units.
    summary=pd.read_parquet(ROOT/"results/statistics/paper_station_level_summary.parquet")
    seasonal_station=(metrics.groupby(["experiment","horizon_days","station_id","method"])
                      .mase_365.mean().groupby(["experiment","horizon_days","method"]).mean())
    summary=summary.merge(seasonal_station.rename("mean_station_mase_365").reset_index(),
                          on=["experiment","horizon_days","method"],validate="one_to_one")
    summary["mean_station_smape_percent"]=100*summary.mean_station_smape
    for (exp,h),ix in summary.groupby(["experiment","horizon_days"]).groups.items():
        g=summary.loc[ix]
        for method,col in [("Seasonal Naive","skill_vs_seasonal_naive"),("Seasonal + Drift","skill_vs_seasonal_drift")]:
            ref=g.loc[g.method.eq(method),"mean_station_mae"].iloc[0]
            summary.loc[ix,col]=1-summary.loc[ix,"mean_station_mae"]/ref
    save(summary,"all_horizon_summary")

    # Forecastability associations after normalizing the response at window level.
    normal=metrics[metrics.horizon_days.eq(365)&metrics.method.eq("chronos_2")]
    normal=normal.groupby(["experiment","station_id"],as_index=False)[["mase","mase_365"]].mean()
    env=pd.read_parquet(ROOT/"results/metrics/environmental_skill/station_environmental_skill.parquet")
    env=env.merge(normal,on=["experiment","station_id"],validate="one_to_one")
    env["skill_vs_prophet"]=1-env["Chronos-2"]/env.Prophet
    env["skill_vs_seasonal_naive"]=1-env["Chronos-2"]/env["Seasonal Naive"]
    env["mae_over_residual_sd"]=env["Chronos-2"]/env.context_residual_sd
    assoc=[]
    for exp,g in env.groupby("experiment"):
        for outcome in ["Chronos-2","mase","mase_365","mae_over_residual_sd","skill_vs_prophet","skill_vs_seasonal_naive"]:
            for desc in ["context_harmonic_r2","context_residual_sd","latitude","elevation_m"]:
                n,r,lo,hi=rho_ci(g[desc],g[outcome],rng)
                assoc.append({"experiment":exp,"outcome":outcome,"descriptor":desc,
                              "n_stations":n,"spearman_rho":r,"bootstrap_ci95_lower":lo,
                              "bootstrap_ci95_upper":hi})
    save(env,"normalized_station_outcomes")
    save(pd.DataFrame(assoc),"normalized_forecastability_associations")

    # Chronos/Prophet comparison separately at each shared rolling origin.
    origin=metrics[(metrics.experiment.eq("seasonal_rolling"))&metrics.horizon_days.eq(365)]
    origin=origin.groupby(["cutoff_date","station_id","method"],as_index=False).mae.mean()
    save(origin,"rolling_station_origin_scores")
    rows=[]
    for cutoff,g in origin.groupby("cutoff_date"):
        wide=g.pivot(index="station_id",columns="method",values="mae")
        for method in ["chronos_2","timesfm_2_5","sundial","Prophet","Seasonal Naive"]:
            for comp in ["Prophet","Seasonal Naive"]:
                diff=(wide[method]-wide[comp]).to_numpy()
                ix=rng.integers(len(diff),size=(10000,len(diff)))
                lo,hi=np.quantile(diff[ix].mean(axis=1),[.025,.975])
                rows.append({"cutoff_date":cutoff,"method":method,"comparator":comp,
                             "n_stations":len(diff),"mae":wide[method].mean(),
                             "paired_delta_mae":diff.mean(),"ci95_lower":lo,"ci95_upper":hi,
                             "better_station_fraction":np.mean(diff<0)})
    save(pd.DataFrame(rows),"rolling_origin_stability")

    # Phase stability: the within-experiment lower-amplitude quartile is fixed
    # from observed target amplitudes, without choosing a threshold by model rank.
    annual=pd.read_parquet(ROOT/"results/metrics/annual_cycle_sensitivity/annual_cycle_sensitivity_cases.parquet")
    annual=annual[annual.eligible_coverage_90_temporal].copy()
    phase=[]
    for exp,g in annual.groupby("experiment"):
        obs=g.drop_duplicates(KEY).target_amplitude_observed_only
        threshold=float(obs.quantile(.25))
        for subset,part in [("all",g),("lower_amplitude_quartile",g[g.target_amplitude_observed_only<=threshold]),
                            ("remaining_three_quartiles",g[g.target_amplitude_observed_only>threshold])]:
            for model,m in part.groupby("model_key"):
                station=m.groupby("station_id").phase_abs_error_observed_only_days.mean()
                phase.append({"experiment":exp,"subset":subset,"model_key":model,
                              "amplitude_q25":threshold,"n_windows":len(m),"n_stations":len(station),
                              "mean_station_phase_abs_error_days":station.mean()})
    save(pd.DataFrame(phase),"phase_amplitude_sensitivity")

    # Coverage and interval width by non-overlapping forecast-lead blocks.
    prob=[]
    for key,g in pred[pred.model_key.isin(["chronos_2","sundial"])].groupby(KEY+["model_key"]):
        for start,end in [(1,7),(8,30),(31,90),(91,180),(181,365)]:
            a=g[g.lead.between(start,end)&g.target_observed]
            y=a.target.to_numpy(float);lo=a["q0.05"].to_numpy(float);hi=a["q0.95"].to_numpy(float)
            prob.append({**dict(zip(KEY+["model_key"],key)),"lead_start":start,"lead_end":end,
                         "n_observed":len(a),"coverage_90":np.mean((y>=lo)&(y<=hi)) if len(a) else np.nan,
                         "mean_width_90":np.mean(hi-lo) if len(a) else np.nan})
    blocks=pd.DataFrame(prob)
    save(blocks,"interval_lead_blocks")
    stat=blocks.groupby(["experiment","model_key","station_id","lead_start","lead_end"],as_index=False)[["coverage_90","mean_width_90"]].mean()
    save(stat,"interval_lead_blocks_station")
    summary_blocks=stat.groupby(["experiment","model_key","lead_start","lead_end"],as_index=False).agg(
        n_stations=("station_id","nunique"),coverage_90=("coverage_90","mean"),mean_width_90=("mean_width_90","mean"))
    save(summary_blocks,"interval_lead_blocks_summary")

    # Publish a manifest of immutable inputs used by this secondary analysis.
    inputs=[ROOT/"configs/protocol_v1.1.yaml",ROOT/"results/predictions/tsfm_ai_benchmark.parquet",
            ROOT/"results/predictions/causal_baselines.parquet",ROOT/"results/statistics/paper_paired_contrasts.parquet"]
    meta={"created_utc":datetime.now(UTC).isoformat(),"new_provider_requests":0,
          "mase_implementation":"nonseasonal; mean absolute daily first difference in 730-day causal context",
          "mase_max_reconstruction_discrepancy":discrepancy,
          "smape_stored_unit":"proportion","smape_publication_unit":"percent",
          "raw_response_count":len(raw),"max_quantile_extraction_difference":raw.max_quantile_extraction_difference.max(),
          "captured_utc_min":raw.captured_utc.min(),"captured_utc_max":raw.captured_utc.max(),
          "packages":{p:importlib.metadata.version(p) for p in ["prophet","statsmodels","numpy","pandas","scipy"]},
          "frozen_inputs":{p.relative_to(ROOT).as_posix():hashlib.sha256(p.read_bytes()).hexdigest() for p in inputs}}
    (OUT/"analysis_metadata.json").write_text(json.dumps(meta,indent=2)+"\n",encoding="utf-8")
    print(json.dumps(meta,indent=2))


if __name__ == "__main__":
    main()
