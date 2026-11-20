# run_experiments.py
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy import stats
from statsmodels.stats.multitest import multipletests
import sys

# Insert your directory at the very beginning (index 0)
sys.path.insert(0, '/mydata/users/NOV2026/src')


import scclone2dr
from scclone2dr.pipeline import scClone2DRPipeline
from scclone2dr.trainer import Trainer, GuideType

# ----------------------------------------------------------------------------
# Configuration
# ----------------------------------------------------------------------------
COHORT = "melanoma"
OUT = Path("/data/users/NOV2026/bootstrap_experiments")
N_SPLITS = 100
N_STEPS = 2000
TRAIN_FRAC = 0.6
N_PRED_DRAWS = 200         # posterior-predictive draws averaged per held-out well
SEED = 0
OBS_KEY = "frac_r"         # ASSUMPTION: key of the observed tumour fractions in data_test
                           # (same shape as the predicted one: replicates x drugs x samples)

# Fill in (gene_set_collection, clonemode) for each input configuration
CONFIGS = {
    "integrated_pathway": dict(gene_set_collection="hallmarks", clonemode="scatrex"),
    "scrna_pathway":      dict(gene_set_collection="hallmarks", clonemode="phenograph"),
    "integrated_gene":    dict(gene_set_collection="geneOncoKB", clonemode="scatrex"),
    "integrated_vae":     dict(gene_set_collection="VAE", clonemode="scatrex"),
}
# (A, B): A is the vertical axis in the figure. delta = error_B - error_A > 0 means A is better.
COMPARISONS = [
    ("integrated_pathway", "scrna_pathway"),   # panel a
    ("integrated_pathway", "integrated_gene"), # panel b
    ("integrated_vae", "integrated_pathway"),  # panel c
]


# ----------------------------------------------------------------------------
# Data loading (once per configuration)
# ----------------------------------------------------------------------------
def load_cohort(cohort, gene_set_collection, clonemode):
    if gene_set_collection == "VAE":
            mode_features = "metacells_geneOncoKB_scatrex_rawcounts_scvi"
    else:
        mode_features = f"metacells_{gene_set_collection}_{clonemode}"
    if cohort == "melanoma":
        path_rna = f"/data/users/04_share_reanalysis_results/melanoma_2025/02_atypical_removed_preprocessing/{mode_features}/"
        path_fastdrug = "/data/users/04_share_reanalysis_results/melanoma_2025/MEL_CNN_abundances_no_plate_effect_correction.csv"
        conc_dmso, conc_drug = "100", "5"
    elif cohort == "aml":
        path_rna = f"/data/users/04_share_reanalysis_results/aml_2025/02_atypical_removed_preprocessing/{mode_features}/"
        path_fastdrug = "/data/users/04_share_reanalysis_results/01_aml/AML_PCY_cell_numbers_no_plate_effect_correction.csv"
        conc_dmso, conc_drug = "200", "10"
    else:
        raise ValueError(cohort)
    datamodule = scclone2dr.data.RealData(path_fastdrug=path_fastdrug, path_rna=path_rna)
    data_ref = datamodule.get_real_data(concentration_DMSO=conc_dmso, concentration_drug=conc_drug)
    return mode_features, datamodule, data_ref


def to_np(x):
    return x.detach().cpu().numpy() if torch.is_tensor(x) else np.asarray(x)


# ----------------------------------------------------------------------------
# One fit + held-out prediction
# ----------------------------------------------------------------------------
def fit_and_predict(mode_features, datamodule, data_ref, idxs_train, idxs_test, seed,
                    penalty_l1=1.0, penalty_l2=1.0, tmp_dir=None, n_steps=N_STEPS):
    
    if "gene" in mode_features:
        penalty_l1 = 3.2
        penalty_l2 = 3.2
    try:  # Pyro keeps parameters in a global store: reset between fits
        import pyro
        pyro.clear_param_store()
        pyro.set_rng_seed(seed)
    except ImportError:
        pass
    torch.manual_seed(seed)
    np.random.seed(seed)

    data_train, data_test, _, names_test = datamodule.get_real_data_split(idxs_train, idxs_test)

    pipeline = scClone2DRPipeline(
        data_source=datamodule,
        trainer=Trainer(guide_type=GuideType.LOWRANK_MVN, rank=10),
        mode_nu="noise_correction",
        mode_theta="not shared decoupled",
    )
    pipeline.model.configure(datamodule)
    pipeline.fit(data=data_train, penalty_l1=penalty_l1, penalty_l2=penalty_l2,
                 lr=0.01, n_steps=n_steps)

    
    idxs_sample_eval = [i for i in range(len(idxs_train), data_ref['N'])]
    posterior_results = pipeline.sample_posterior(
        data=data_test, idxs_sample_eval=idxs_sample_eval, nb_ites=200,
        dir_save=tmp_dir, sample_names=names_test, model_name=mode_features,
    )

    obs_all = to_np(data_test[OBS_KEY]).astype(float)
    pred_rep = to_np(posterior_results["data"]["frac_r"]).astype(float)

    mask = ~to_np(data_test['masks']['R']).astype(bool)   # True = no replicate (check polarity, shape below)
    assert mask.shape == obs_all.shape == pred_rep.shape, (mask.shape, obs_all.shape, pred_rep.shape)
    obs_all[mask] = np.nan
    pred_rep[mask] = np.nan

    obs = np.nanmean(obs_all, axis=0)
    pred = np.nanmean(pred_rep, axis=0)
    
    print("mask True frac:", mask.mean(), " isnan(obs) frac:", np.isnan(to_np(data_test[OBS_KEY])).mean())
    print("mask == isnan(obs_raw):", (mask == np.isnan(to_np(data_test[OBS_KEY]))).all())
    print("pred NaN where mask False:", np.isnan(pred_rep[~mask]).sum())
    

    drug_ids = np.arange(pred.shape[0])  # replace with drug names if available in datamodule
    df = pd.DataFrame({
        "patient": np.tile(np.asarray(names_test), len(drug_ids)),
        "drug": np.repeat(drug_ids, len(names_test)),
        "obs": obs.reshape(-1),
        "pred": pred.reshape(-1),
    }).dropna()
    
    print(df.head())
    return df


# ----------------------------------------------------------------------------
# Run all splits x configurations (resumable)
# ----------------------------------------------------------------------------
def run_all():
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "tmp").mkdir(exist_ok=True)

    loaded = {name: load_cohort(COHORT, **cfg) for name, cfg in CONFIGS.items()}

    # Splits must refer to the same patients in every configuration
    n_patients = {int(d[2]["N"]) for d in loaded.values()}
    assert len(n_patients) == 1, "configurations have different numbers of patients"
    N = n_patients.pop()

    rng = np.random.default_rng(SEED)
    n_train = int(round(TRAIN_FRAC * N))
    splits = []
    for _ in range(N_SPLITS):
        perm = rng.permutation(N)
        splits.append((sorted(perm[:n_train].tolist()), sorted(perm[n_train:].tolist())))
    json.dump(splits, open(OUT / "splits.json", "w"))

    # Number of times each patient is held out
    counts = np.bincount(np.concatenate([s[1] for s in splits]), minlength=N)
    print(f"Held-out count per patient: min={counts.min()}, median={np.median(counts)}, max={counts.max()}")

    for name, (mode_features, datamodule, data_ref) in loaded.items():
        (OUT / "preds" / name).mkdir(parents=True, exist_ok=True)
        for k, (idx_tr, idx_te) in enumerate(splits):
            f = OUT / "preds" / name / f"split_{k:03d}.csv"
            if f.exists():
                continue
            fitted = False
            n_steps = 2000
            while not(fitted):
                try:
                    df = fit_and_predict(mode_features, datamodule, data_ref, idx_tr, idx_te,
                                     seed=SEED + k, tmp_dir=OUT / "tmp", n_steps=n_steps)
                    fitted = True
                except:
                    n_steps = max(10, int(n_steps//4))
            df.to_csv(f, index=False)
            print(f"[{name}] split {k + 1}/{N_SPLITS} done")


# ----------------------------------------------------------------------------
# Statistics: patient is the unit of inference
# ----------------------------------------------------------------------------
def load_predictions():
    frames = []
    for name in CONFIGS:
        for f in sorted((OUT / "preds" / name).glob("split_*.csv")):
            d = pd.read_csv(f)
            d["split"] = int(f.stem.split("_")[1])
            d["config"] = name
            frames.append(d)
    return pd.concat(frames, ignore_index=True)


def corr(x, y):
    m = ~(np.isnan(x) | np.isnan(y))
    return np.corrcoef(x[m], y[m])[0, 1] if m.sum() > 2 else np.nan


def sign_flip_test(delta, n_perm=200_000, rng=None):
    """Two-sided paired sign-flip permutation test on the mean difference (exact if n <= 16)."""
    rng = rng or np.random.default_rng(0)
    n, obs = len(delta), abs(delta.mean())
    if n <= 16:
        signs = (((np.arange(2 ** n)[:, None] >> np.arange(n)) & 1) * 2 - 1)
    else:
        signs = rng.choice([-1, 1], size=(n_perm, n))
    null = np.abs((signs * delta).mean(axis=1))
    return (np.sum(null >= obs - 1e-15) + (0 if n <= 16 else 1)) / (len(null) + (0 if n <= 16 else 1))

def harmonise(preds, tol=1e-6):
    """Keep only (split, patient, drug) cells present in ALL configs with identical obs."""
    key = ["split", "patient", "drug"]
    obs = preds.pivot_table(index=key, columns="config", values="obs", aggfunc="first")
    complete = obs.notna().all(axis=1)
    spread = (obs.max(axis=1) - obs.min(axis=1))
    agree = complete & (spread <= tol)

    # diagnostics
    print(f"cells total: {len(obs)}, present in all configs: {int(complete.sum())}, "
          f"obs agree (tol={tol}): {int(agree.sum())} ({agree.mean():.1%})")
    print("max obs spread among complete cells:", spread[complete].max())
    bad = obs[complete & ~agree]
    if len(bad):
        print("patients with disagreeing cells:\n",
              bad.reset_index().groupby("patient").size().sort_values(ascending=False).head(10))

    keep = obs.index[agree].to_frame(index=False)
    out = preds.merge(keep, on=key, how="inner")
    print("patients kept:", out.patient.nunique(), "of", preds.patient.nunique())
    return out

def compare(preds, A, B, n_boot=5000, seed=0):
    
    print('Comparing', A, B)
    rng = np.random.default_rng(seed)
    key = ["split", "patient", "drug"]

    # --- sanity checks: fail early with a readable message
    for name in (A, B):
        sub = preds[preds.config == name]
        assert len(sub) > 0, f"no predictions found for config '{name}'"
        assert sub[key].notna().all().all(), f"NaN in {key} for config '{name}'"

    m = preds[preds.config == A].merge(preds[preds.config == B], on=key, suffixes=("_A", "_B"))
    assert len(m) > 0, f"merge of '{A}' and '{B}' is empty: patient/drug labels differ between configs"
    assert np.allclose(m.obs_A, m.obs_B), "observed values differ between configurations"
    m["ae_A"] = (m.obs_A - m.pred_A).abs()
    m["ae_B"] = (m.obs_A - m.pred_B).abs()

    # ---- (1) Patient-level prediction error: drugs -> splits -> patient
    per_pat = (m.groupby(["patient", "split"])[["ae_A", "ae_B"]].mean()
                 .groupby("patient").mean())
    delta = (per_pat.ae_B - per_pat.ae_A).to_numpy()          # > 0: A better
    n_pat = len(delta)
    boot_mean = np.array([delta[rng.integers(0, n_pat, n_pat)].mean() for _ in range(n_boot)])

    # ---- (2) Pooled correlation on out-of-fold predictions averaged over splits
    oof = (m.groupby(["patient", "drug"])[["obs_A", "pred_A", "pred_B"]].mean().reset_index())
    assert len(oof) > 0, "out-of-fold table is empty"
    codes, pats = pd.factorize(oof.patient)
    idx_by_pat = [np.flatnonzero(codes == i) for i in range(len(pats))]
    obs, pa, pb = oof.obs_A.to_numpy(), oof.pred_A.to_numpy(), oof.pred_B.to_numpy()

    def pooled_delta(sel):
        idx = np.concatenate([idx_by_pat[i] for i in sel])
        return corr(obs[idx], pa[idx]) - corr(obs[idx], pb[idx])

    r_delta = pooled_delta(np.arange(len(pats)))
    boot_r = np.array([pooled_delta(rng.integers(0, len(pats), len(pats)))
                       for _ in range(n_boot)])

    # ---- (3) Descriptive split-level summary (NO p-value: splits are not independent)
    rows = []
    for s, g in m.groupby("split"):
        rows.append((s, corr(g.obs_A.to_numpy(), g.pred_A.to_numpy()),
                        corr(g.obs_A.to_numpy(), g.pred_B.to_numpy())))
    sc = pd.DataFrame(rows, columns=["split", "rA", "rB"]).set_index("split")
    split_diff = sc.rA - sc.rB

    return {
        "A": A, "B": B, "n_patients": n_pat,
        "n_patients_A_better": int((delta > 0).sum()),
        "mean_err_A": per_pat.ae_A.mean(), "mean_err_B": per_pat.ae_B.mean(),
        "mean_err_diff(B-A)": delta.mean(),
        "err_diff_CI95": tuple(np.percentile(boot_mean, [2.5, 97.5])),
        "p_wilcoxon_patients": stats.wilcoxon(delta).pvalue,
        "p_signflip_patients": sign_flip_test(delta),
        "pooled_corr_diff(A-B)": r_delta,
        "corr_diff_CI95": tuple(np.nanpercentile(boot_r, [2.5, 97.5])),
        "splits_A_better_frac": float((split_diff > 0).mean()),
        "splits_median_corr_diff": float(split_diff.median()),
        "median_split_corr_A": float(sc.rA.median()), "median_split_corr_B": float(sc.rB.median()),
    }


def analyse():
    preds = load_predictions()
    #preds = harmonise(preds)

    present = set(preds.config.unique())
    wanted = {c for pair in COMPARISONS for c in pair}
    print("configs in preds :", sorted(map(repr, present)))
    print("configs requested:", sorted(map(repr, wanted)))
    print("requested but missing:", wanted - present)
    print("rows per config:", preds.config.value_counts().to_dict())
    res = pd.DataFrame([compare(preds, A, B) for A, B in COMPARISONS])
    # Holm correction across the three pre-specified comparisons
    for col in ["p_wilcoxon_patients", "p_signflip_patients"]:
        res[col + "_holm"] = multipletests(res[col], method="holm")[1]
    res.to_csv(OUT / "patient_level_results.csv", index=False)
    pd.set_option("display.width", 200, "display.max_columns", None)
    print(res.T)
    return res


if __name__ == "__main__":
    #run_all()
    analyse()