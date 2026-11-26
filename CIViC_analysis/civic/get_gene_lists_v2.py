"""
Extended version of get_gene_lists.py (A. Bertolini).

Instead of collapsing CIViC to one gene list per drug, this writes a LONG table
with one row per (evidence item, therapy, gene) and keeps the metadata needed
for the reviewer-requested sensitivity analyses:
  disease, doid, evidence_type, evidence_direction, significance,
  evidence_level, rating, evidence_status

Gene sets (all diseases / melanoma only / solid tumours only /
sensitivity-only / resistance-only) are then built downstream in R.

Usage (same input folder as the original script):
    python get_gene_lists_v2.py data/civic/2025-04-01/ > 01--2025_civic_drug_gene_long.tsv
"""
import argparse
import glob
import os
import sys

import pandas as pd

META_COLS = ["evidence_id", "disease", "doid", "evidence_type", "evidence_direction",
             "significance", "evidence_level", "rating", "evidence_status"]


def find_file_with_suffix(directory, suffix):
    matches = glob.glob(os.path.join(directory, f"*{suffix}"))
    if len(matches) != 1:
        raise FileNotFoundError(f"Expected one file ending with '{suffix}', found: {matches}")
    return matches[0]


def build_long_table(evidence, variants, profiles):
    variant_to_gene = variants.set_index("variant_id")["gene"].to_dict()
    profile_to_variants = profiles.set_index("molecular_profile_id")["variant_ids"].dropna().to_dict()
    meta_cols = [c for c in META_COLS if c in evidence.columns]
    missing = sorted(set(META_COLS) - set(meta_cols))
    if missing:
        print(f"[warning] columns not found in evidence file: {missing}", file=sys.stderr)

    rows = []
    for _, row in evidence.iterrows():
        if pd.isna(row.get("therapies")):
            continue
        pid = row.get("molecular_profile_id")
        if pid not in profile_to_variants:
            continue
        vids = [int(v.strip()) for v in str(profile_to_variants[pid]).split(",") if v.strip()]
        genes = {variant_to_gene.get(v) for v in vids}
        genes = sorted(g for g in genes if isinstance(g, str))
        meta = {c: row[c] for c in meta_cols}
        for drug in str(row["therapies"]).split(","):
            drug = drug.strip()
            if not drug:
                continue
            for g in genes:
                rows.append({"drug": drug, "gene": g, **meta})
    return pd.DataFrame(rows).drop_duplicates()


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("resource_path", help="Folder with the CIViC *Summaries.tsv files")
    args = ap.parse_args()

    ev = pd.read_csv(find_file_with_suffix(args.resource_path, "ClinicalEvidenceSummaries.tsv"), sep="\t")
    va = pd.read_csv(find_file_with_suffix(args.resource_path, "VariantSummaries.tsv"), sep="\t")
    mp = pd.read_csv(find_file_with_suffix(args.resource_path, "MolecularProfileSummaries.tsv"), sep="\t")

    long = build_long_table(ev, va, mp)
    long.to_csv(sys.stdout, sep="\t", index=False)
