"""Exercise the archived model and screening functions on synthetic inputs."""
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent


def site_frame(site, rng):
    count = 192
    energy = rng.uniform(60, 650, count)
    baseline = 0.22 * energy + rng.normal(0, 5, count)
    observed = baseline + 0.08 * energy + rng.normal(0, 4 + energy / 65)
    return pd.DataFrame({
        "site_id": site,
        "TIMESTAMP_START": pd.date_range("2020-04-01", periods=count, freq="h").strftime("%Y%m%d%H%M"),
        "H_PMOST_iterative": baseline, "H_F_MDS": observed,
        "residual_iterative": observed - baseline,
        "SW_IN_F": energy + 30, "available_energy": energy,
        "HEIGHTC_m": rng.uniform(0.2, 1.5, count),
        "T_rad_minus_TA": energy / 85,
        "USTAR": rng.uniform(0.15, 0.85, count),
    })


def main():
    rng = np.random.default_rng(4106)
    sys.path.insert(0, str(ROOT / "src"))
    with TemporaryDirectory() as temp:
        os.environ.update(PMOST_DATA_DIR=temp, PMOST_OUTPUT_DIR=temp)
        import run_measured_h_qc0_strict_reanalysis as qc

        # Keep the published workflow and use fewer trees only in the smoke test.
        for module, attribute in [(qc.moe, "model_params"), (qc.matched, "risk_params")]:
            original = getattr(module, attribute)
            def small(seed, original=original):
                return dict(original(seed), n_estimators=12, min_child_samples=12, n_jobs=1)
            setattr(module, attribute, small)

        features = ["H_PMOST_iterative", "SW_IN_F", "HEIGHTC_m", "USTAR"]
        train = pd.concat([site_frame(s, rng) for s in qc.SITES], ignore_index=True)
        tests = {s: site_frame(s, rng).rename(columns={"TIMESTAMP_START": "timestamp"}) for s in qc.EXTERNAL_SITES}
        cro, external, _, _ = qc.fit_h_predictions(train, tests, features, "SYNTHETIC")
        qc.OUT_DIR.mkdir()
        _, screened, _ = qc.run_strict_reliability(train, cro, external, features)
        trials, _ = qc.downstream.external_random_retention_control(
            screened.reset_index(drop=True), repeats=12
        )
        keep = screened[qc.FLAG].eq(1)
        score = screened["cro6_percentile_ensemble_risk_score"]
        assert score.between(0, 1).all()
        assert len(trials) == 12 * len(qc.EXTERNAL_SITES)
        assert 0 < keep.sum() < len(screened)
        rmse = np.sqrt(np.mean((screened.loc[keep, "H_fusion_unweighted"] - screened.loc[keep, "H_F_MDS"]) ** 2))
        assert np.isfinite(rmse) and np.isfinite(trials["RMSE"]).all()
        print(json.dumps({"status": "PASS", "synthetic_test_rows": len(screened),
                          "retained": int(keep.sum()), "screened_rmse": float(rmse),
                          "mean_random_rmse": float(trials["RMSE"].mean())}))


if __name__ == "__main__":
    main()



