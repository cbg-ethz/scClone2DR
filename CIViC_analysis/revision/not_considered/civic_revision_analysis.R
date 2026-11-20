#!/usr/bin/env Rscript
# =============================================================================
# CIViC-based evaluation — revision analyses (reviewers 2, 3, 4)
#
# Re-uses the inputs of A. Bertolini's pipeline
#   (2025-12-01_gsea_..._publication_model_delta_LOR_clusters.qmd,
#    2026-02-12_gsea_..._dual_bulk_delta_LOR_clusters.qmd,
#    2026-02-12_compare_gsea_..._selective_dual_bulk.qmd)
# and adds:
#   A. exact reproduction of the published Figure 4 test (sanity check)
#   B. selection-free comparison: every drug, patient-level aggregation,
#      paired Wilcoxon signed-rank + linear mixed model
#   C. drug-specificity test: matched vs. mismatched CIViC gene sets
#   D. "best drug per clone" (Fig. 4) with patient-level test and a
#      gene-permutation null for the max-over-drugs selection
#   E. (optional) best drug chosen by the MODEL's predicted response
#   F. direction test: sensitivity- vs. resistance-annotated CIViC genes
# for several CIViC gene-set variants (all diseases / melanoma / solid tumours)
# and two rankings (signed ΔLOR, |ΔLOR|).
#
# Usage:  Rscript civic_revision_analysis.R <input_dir> <output_dir> [n_cores]
# =============================================================================

suppressPackageStartupMessages({
  library(rhdf5); library(fgsea); library(dplyr); library(tidyr)
  library(tibble); library(purrr); library(stringr); library(ggplot2)
  library(parallel)
})

args <- commandArgs(trailingOnly = TRUE)
cfg <- list(
  input   = if (length(args) >= 1) args[1] else "input/",
  output  = if (length(args) >= 2) args[2] else "output_revision/",
  n_cores = if (length(args) >= 3) as.integer(args[3]) else 4L,


  lor_files  = c(scClone2DR = "geneOncoKB_scatrex/_LOR.h5",
                 dual_bulk  = "geneOncoKB_scatrex/bimodal__LOR.h5"),
  gene_info  = "Homo_sapiens.GRCh38.111.gene_info.csv",
  drug_table = "2024-06_drscs_drug_categories.txt",
  civic_long = "01-Nov-2026_civic_drug_gene_long.tsv",   # from get_gene_lists_v2.py

  # OPTIONAL: model-predicted best drug. CSV with columns
  #   model (scClone2DR|dual_bulk), clone (e.g. MACEGEJ_3), drug
  # NULL = skip analysis E.
  predicted_best = if (nzchar(Sys.getenv("CIVIC_PRED_BEST"))) Sys.getenv("CIVIC_PRED_BEST") else NULL,

  min_size = 5,                 # same threshold as in the paper
  n_perm_null = as.integer(Sys.getenv("CIVIC_NPERM", "100")),  # permutations for D (0 = skip)
  null_variants = c("all", "melanoma"),
  # Sign convention (paper, Methods): ΔLOR = LOR(non-malignant) − LOR(clone k);
  # ΔLOR > 0  <=> feature reduces survival of tumour clone more than of
  # non-malignant cells (tumour-specific sensitivity). Hence, with the signed
  # ranking, NES > 0 = CIViC genes concentrated among sensitivity features.
  positive_dlor_means = "sensitivity",
  seed = 2026L
)
dir.create(cfg$output, showWarnings = FALSE, recursive = TRUE)
inp <- function(f) file.path(cfg$input, f)

# -----------------------------------------------------------------------------
# 1. CIViC gene-set variants
# -----------------------------------------------------------------------------
heme_regex <- paste(c("leukemia", "leukaemia", "lymphoma", "myeloma", "myelodysplastic",
                      "myeloproliferative", "mastocytosis", "hematologic", "haematologic",
                      "polycythemia", "thrombocythemia", "myelofibrosis", "histiocytosis",
                      "waldenstrom", "macroglobulinemia"), collapse = "|")

set_variants <- list(
  all         = function(d) d,                                            # = paper
  melanoma    = function(d) filter(d, str_detect(str_to_lower(disease), "melanoma")),
  solid       = function(d) filter(d, !str_detect(str_to_lower(disease), heme_regex)),
  sensitivity = function(d) filter(d, evidence_type == "Predictive",
                                   evidence_direction == "Supports",
                                   significance %in% c("Sensitivity/Response", "Sensitivity")),
  resistance  = function(d) filter(d, evidence_type == "Predictive",
                                   evidence_direction == "Supports",
                                   significance %in% c("Resistance", "Reduced Sensitivity"))
)

# -----------------------------------------------------------------------------
# 2. ΔLOR (identical definition to the colleague's code, vectorised)
# -----------------------------------------------------------------------------
read_lor <- function(file, gene_info) {
  attrs <- h5readAttributes(file, "LOR_posterior_mean")
  h5f <- H5Fopen(file); data <- aperm(h5f$LOR_posterior_mean); h5closeAll()
    message("Checking sum...")
  print(sum(is.na(gene_info$gene_name[match(attrs$dim4_dimensions, gene_info$gene_id)])))
  sym <- gene_info$gene_name[match(attrs$dim4_dimensions, gene_info$gene_id)]
  genes <- ifelse(!is.na(sym) & nzchar(sym), sym, attrs$dim4_dimensions)
  list(data = data, drugs = as.character(attrs$dim1_drugs),
       samples = as.character(attrs$dim3_samples), genes = genes)
}

# returns tibble: drug, sample, clone, dlor (named numeric vector, finite only)
delta_lor_long <- function(lor) {
  n_sub <- dim(lor$data)[2]
  out <- list()
  for (i_d in seq_along(lor$drugs)) for (k in seq_len(n_sub - 1)) for (i_s in seq_along(lor$samples)) {
    v <- lor$data[i_d, 1, i_s, ] - lor$data[i_d, k + 1, i_s, ]
    if (!any(is.finite(v))) next                  # absent clone / all-NaN (as before)
    names(v) <- lor$genes
    v <- v[is.finite(v)]
    v <- v[!duplicated(names(v))]
    out[[length(out) + 1]] <- tibble(drug = lor$drugs[i_d], sample = lor$samples[i_s],
                                     clone = paste0(lor$samples[i_s], "_", k), dlor = list(v))
  }
  bind_rows(out)
}

# -----------------------------------------------------------------------------
# 3. GSEA: one fgsea call per (model, clone, ΔLOR-drug, ranking) evaluating ALL
#    drug gene sets of ALL variants (+ permuted copies for the null)
# -----------------------------------------------------------------------------
seed_of <- function(...) {                       # deterministic per-call seed
  s <- utf8ToInt(paste(..., sep = "|"))
  as.integer((sum(s * seq_along(s)) + cfg$seed) %% .Machine$integer.max)
}

run_one <- function(dlor, drug, model, clone, sets, perms, ranking) {
  stats <- if (ranking == "signed") dlor else abs(dlor)
  score <- if (ranking == "signed") "std" else "pos"
  pw <- sets
  # permuted null: same gene permutation for every drug of this clone, applied to
  # the set of THIS drug only (so cross-drug structure is preserved)
  if (!is.null(perms)) for (v in cfg$null_variants) {
    key <- paste0(v, "::", drug)
    if (!key %in% names(sets)) next
    idx <- match(sets[[key]], perms$universe)
    for (b in seq_len(ncol(perms$P)))
      pw[[paste0("NULL", b, "::", key)]] <- perms$universe[perms$P[idx, b]]
  }
  set.seed(seed_of(model, clone, drug, ranking))
  r <- suppressWarnings(fgsea(pw, stats, minSize = cfg$min_size, maxSize = 5000,
                              scoreType = score))
  as_tibble(r[, c("pathway", "NES", "size")])
}

# -----------------------------------------------------------------------------
# 4. Load everything
# -----------------------------------------------------------------------------
message("Reading inputs ...")
gene_info <- read.delim(inp(cfg$gene_info), sep = ",")
drug_tab <- read.delim(inp(cfg$drug_table), sep = "\t") |> rename(drug = orig.name)
drugs_ok <- drug_tab$drug[!grepl("\\|", drug_tab$drug)]
civic <- read.delim(inp(cfg$civic_long), sep = "\t", quote = "") |>
  filter(drug %in% drugs_ok)

lors <- lapply(cfg$lor_files, function(f) read_lor(inp(f), gene_info))
dl <- bind_rows(lapply(names(lors), function(m) mutate(delta_lor_long(lors[[m]]), model = m)))
universe <- Reduce(intersect, lapply(lors, `[[`, "genes"))
civic <- filter(civic, drug %in% Reduce(intersect, lapply(lors, `[[`, "drugs")))

gene_sets <- list()
for (v in names(set_variants)) {
  s <- set_variants[[v]](civic) |> distinct(drug, gene) |> filter(gene %in% universe)
  s <- split(s$gene, s$drug)
  s <- s[lengths(s) >= cfg$min_size]
  names(s) <- paste0(v, "::", names(s))
  gene_sets <- c(gene_sets, s)
}
set_overview <- tibble(key = names(gene_sets), size = lengths(gene_sets)) |>
  separate(key, c("variant", "drug"), sep = "::") |>
  pivot_wider(names_from = variant, values_from = size)
write.table(set_overview, file.path(cfg$output, "gene_set_sizes_per_variant.tsv"),
            sep = "\t", quote = FALSE, row.names = FALSE)
print(set_overview, n = Inf)

set_drugs <- unique(sub("^.*::", "", names(gene_sets)))
dl <- filter(dl, drug %in% set_drugs)
message(sprintf("%d ΔLOR vectors (%s)", nrow(dl),
                paste(names(table(dl$model)), table(dl$model), collapse = ", ")))

# -----------------------------------------------------------------------------
# 5. Run GSEA (cached)
# -----------------------------------------------------------------------------
cache <- file.path(cfg$output, "gsea_all_long.rds")
if (file.exists(cache)) {
  res <- readRDS(cache)
} else {
  perm_for <- function(model, clone) {
    if (cfg$n_perm_null <= 0) return(NULL)
    set.seed(seed_of("perm", model, clone))
    list(universe = universe,
         P = replicate(cfg$n_perm_null, sample(length(universe))))
  }
  jobs <- tidyr::expand_grid(i = seq_len(nrow(dl)), ranking = c("signed", "magnitude"))
  message(sprintf("Running %d fgsea calls on %d cores ...", nrow(jobs), cfg$n_cores))
  t0 <- Sys.time()
  out <- mclapply(seq_len(nrow(jobs)), function(j) {
    row <- dl[jobs$i[j], ]; rk <- jobs$ranking[j]
    perms <- if (rk == "signed") perm_for(row$model, row$clone) else NULL
    r <- run_one(row$dlor[[1]], row$drug, row$model, row$clone, gene_sets, perms, rk)
    mutate(r, model = row$model, sample = row$sample, clone = row$clone,
           dlor_drug = row$drug, ranking = rk)
  }, mc.cores = cfg$n_cores)
  bad <- vapply(out, inherits, logical(1), "try-error")
  if (any(bad)) stop("fgsea failed: ", out[[which(bad)[1]]])
  res <- bind_rows(out) |>
    mutate(perm = if_else(str_starts(pathway, "NULL"),
                          as.integer(str_extract(pathway, "(?<=^NULL)\\d+")), NA_integer_),
           key = sub("^NULL\\d+::", "", pathway)) |>
    separate(key, c("variant", "set_drug"), sep = "::") |>
    select(-pathway)
  saveRDS(res, cache)
  message("done in ", format(round(Sys.time() - t0, 1)))
}

obs  <- filter(res, is.na(perm))
matched <- filter(obs, set_drug == dlor_drug)

# -----------------------------------------------------------------------------
# helpers for tests
# -----------------------------------------------------------------------------
paired_test <- function(df, value) {     # df: sample, model, value -> paired signed-rank
  w <- df |> select(sample, model, v = all_of(value)) |>
    pivot_wider(names_from = model, values_from = v) |>
    filter(!is.na(scClone2DR), !is.na(dual_bulk))
  if (nrow(w) < 5) return(tibble(n_patients = nrow(w), estimate = NA_real_, p = NA_real_))
  d <- w$scClone2DR - w$dual_bulk
  tibble(n_patients = nrow(w), estimate = median(d),
         p = wilcox.test(w$scClone2DR, w$dual_bulk, paired = TRUE, exact = FALSE)$p.value)
}
one_sample_test <- function(x) {
  x <- x[is.finite(x)]
  if (length(x) < 5) return(tibble(n_patients = length(x), estimate = NA_real_, p = NA_real_))
  tibble(n_patients = length(x), estimate = median(x),
         p = wilcox.test(x, mu = 0, exact = FALSE)$p.value)
}
summary_rows <- list()
add_row_ <- function(analysis, variant, ranking, comparison, t)
  summary_rows[[length(summary_rows) + 1]] <<-
    bind_cols(tibble(analysis, variant, ranking, comparison), t)

# -----------------------------------------------------------------------------
# A. Reproduce paper: variant all, signed (what fgsea actually did), best drug
#    per clone by NES, unpaired rank-sum on clone-level values
# -----------------------------------------------------------------------------
opt4 <- matched |> group_by(model, sample, clone, variant, ranking) |>
  slice_max(NES, n = 1, with_ties = FALSE) |> ungroup()
a <- filter(opt4, variant == "all", ranking == "signed")
pA <- wilcox.test(NES ~ model, data = a, exact = FALSE)$p.value
add_row_("A_reproduce_paper_ranksum_clone_level", "all", "signed", "scClone2DR vs dual_bulk",
         tibble(n_patients = n_distinct(a$sample),
                estimate = median(a$NES[a$model == "scClone2DR"]) - median(a$NES[a$model == "dual_bulk"]),
                p = pA))
message(sprintf("A. reproduction: rank-sum p = %.4g (paper: 0.0016)", pA))

# -----------------------------------------------------------------------------
# B. Selection-free: every drug; clones averaged within patient×drug,
#    then drugs averaged within patient; paired signed-rank over patients.
#    + LMM on clone-level data with patient and drug random effects.
# -----------------------------------------------------------------------------
B_patient <- matched |>
  group_by(model, sample, dlor_drug, variant, ranking) |> summarise(NES = mean(NES), .groups = "drop") |>
  group_by(model, sample, variant, ranking) |> summarise(NES = mean(NES), n_drugs = n(), .groups = "drop")
for (g in split(B_patient, list(B_patient$variant, B_patient$ranking), drop = TRUE))
  add_row_("B_all_drugs_patient_level_signedrank", g$variant[1], g$ranking[1],
           "scClone2DR - dual_bulk", paired_test(g, "NES"))

# per-drug breakdown (no selection): paired over patients, BH across drugs
B_drug <- matched |>
  group_by(model, sample, dlor_drug, variant, ranking) |> summarise(NES = mean(NES), .groups = "drop") |>
  group_by(dlor_drug, variant, ranking) |>
  group_modify(~ paired_test(.x, "NES")) |> ungroup() |>
  group_by(variant, ranking) |> mutate(p_BH = p.adjust(p, "BH")) |> ungroup()
write.table(B_drug, file.path(cfg$output, "B_per_drug_paired_tests.tsv"), sep = "\t", quote = FALSE, row.names = FALSE)

have_lmer <- requireNamespace("lmerTest", quietly = TRUE)
if (have_lmer) for (g in split(matched, list(matched$variant, matched$ranking), drop = TRUE)) {
  fit <- try(suppressMessages(lmerTest::lmer(
    NES ~ model + (1 | sample) + (1 | dlor_drug) + (1 | sample:dlor_drug),
    data = mutate(g, model = factor(model, c("dual_bulk", "scClone2DR"))))), silent = TRUE)
  if (inherits(fit, "try-error")) next
  co <- summary(fit)$coefficients["modelscClone2DR", ]
  add_row_("B_all_drugs_LMM_clone_level", g$variant[1], g$ranking[1],
           "scClone2DR - dual_bulk (fixed effect)",
           tibble(n_patients = n_distinct(g$sample), estimate = co[["Estimate"]], p = co[["Pr(>|t|)"]]))
}

# -----------------------------------------------------------------------------
# C. Specificity: NES(ΔLOR_d, S_d) − mean_{d'≠d} NES(ΔLOR_d, S_d')
# -----------------------------------------------------------------------------
C_clone <- obs |>
  group_by(model, sample, clone, dlor_drug, variant, ranking) |>
  summarise(matched = NES[set_drug == dlor_drug][1],
            mismatched = mean(NES[set_drug != dlor_drug]), .groups = "drop") |>
  filter(is.finite(matched), is.finite(mismatched)) |>
  mutate(specificity = matched - mismatched)
C_patient <- C_clone |> group_by(model, sample, variant, ranking) |>
  summarise(specificity = mean(specificity), .groups = "drop")
for (g in split(C_patient, list(C_patient$variant, C_patient$ranking), drop = TRUE)) {
  for (m in unique(g$model))
    add_row_("C_specificity_vs_0", g$variant[1], g$ranking[1], m,
             one_sample_test(g$specificity[g$model == m]))
  add_row_("C_specificity_between_models", g$variant[1], g$ranking[1],
           "scClone2DR - dual_bulk", paired_test(g, "specificity"))
}

# -----------------------------------------------------------------------------
# D. Best drug per clone (Fig. 4) — patient-level test + selection-corrected
#    excess over the permutation null of max-over-drugs NES
# -----------------------------------------------------------------------------
D_patient <- opt4 |> group_by(model, sample, variant, ranking) |>
  summarise(NES = mean(NES), .groups = "drop")
for (g in split(D_patient, list(D_patient$variant, D_patient$ranking), drop = TRUE))
  add_row_("D_bestdrug_patient_level_signedrank", g$variant[1], g$ranking[1],
           "scClone2DR - dual_bulk", paired_test(g, "NES"))

if (cfg$n_perm_null > 0) {
  null_max <- res |> filter(!is.na(perm), set_drug == dlor_drug) |>
    group_by(model, sample, clone, variant, perm) |> summarise(maxNES = max(NES), .groups = "drop")
  D_clone <- opt4 |> filter(ranking == "signed", variant %in% cfg$null_variants) |>
    select(model, sample, clone, variant, obs = NES, best_drug = dlor_drug) |>
    inner_join(null_max, by = c("model", "sample", "clone", "variant")) |>
    group_by(model, sample, clone, variant, best_drug, obs) |>
    summarise(null_mean = mean(maxNES), null_q95 = quantile(maxNES, .95),
              p_emp = (1 + sum(maxNES >= obs[1])) / (n() + 1), .groups = "drop") |>
    mutate(excess = obs - null_mean)
  write.table(D_clone, file.path(cfg$output, "D_bestdrug_vs_permutation_null_clone_level.tsv"),
              sep = "\t", quote = FALSE, row.names = FALSE)
  D_ex <- D_clone |> group_by(model, sample, variant) |>
    summarise(excess = mean(excess), frac_sig = mean(p_emp < 0.05), .groups = "drop")
  for (g in split(D_ex, D_ex$variant)) {
    for (m in unique(g$model))
      add_row_("D_bestdrug_excess_over_null_vs_0", g$variant[1], "signed", m,
               one_sample_test(g$excess[g$model == m]))
    add_row_("D_bestdrug_excess_between_models", g$variant[1], "signed",
             "scClone2DR - dual_bulk", paired_test(g, "excess"))
  }
}

# -----------------------------------------------------------------------------
# E. Best drug = model-predicted (optional)
# -----------------------------------------------------------------------------
if (!is.null(cfg$predicted_best)) {
  pb <- read.csv(cfg$predicted_best) |> select(model, clone, dlor_drug = drug)
  E_clone <- inner_join(matched, pb, by = c("model", "clone", "dlor_drug"))
  E_patient <- E_clone |> group_by(model, sample, variant, ranking) |>
    summarise(NES = mean(NES), .groups = "drop")
  for (g in split(E_patient, list(E_patient$variant, E_patient$ranking), drop = TRUE))
    add_row_("E_model_predicted_bestdrug_signedrank", g$variant[1], g$ranking[1],
             "scClone2DR - dual_bulk", paired_test(g, "NES"))
}

# -----------------------------------------------------------------------------
# F. Direction: NES(sensitivity genes) − NES(resistance genes), signed ranking
# -----------------------------------------------------------------------------
F_clone <- matched |> filter(ranking == "signed", variant %in% c("sensitivity", "resistance")) |>
  select(model, sample, clone, dlor_drug, variant, NES) |>
  pivot_wider(names_from = variant, values_from = NES) |>
  filter(!is.na(sensitivity), !is.na(resistance)) |>
  mutate(sens_minus_res = sensitivity - resistance)
if (nrow(F_clone)) {
  F_patient <- F_clone |> group_by(model, sample) |>
    summarise(sens_minus_res = mean(sens_minus_res), .groups = "drop")
  for (m in unique(F_patient$model))
    add_row_("F_direction_sens_minus_res_vs_0", "sens/res", "signed",
             paste0(m, " (expected sign: ", ifelse(cfg$positive_dlor_means == "sensitivity", "+", "-"), ")"),
             one_sample_test(F_patient$sens_minus_res[F_patient$model == m]))
  add_row_("F_direction_between_models", "sens/res", "signed", "scClone2DR - dual_bulk",
           paired_test(F_patient, "sens_minus_res"))
  message("F uses drugs: ", paste(sort(unique(F_clone$dlor_drug)), collapse = ", "))
}

# -----------------------------------------------------------------------------
# 6. Write results
# -----------------------------------------------------------------------------
summary_tab <- bind_rows(summary_rows) |> mutate(across(c(estimate, p), ~ signif(.x, 3)))
write.table(summary_tab, file.path(cfg$output, "SUMMARY_tests.tsv"), sep = "\t", quote = FALSE, row.names = FALSE)
write.table(select(opt4, -size), file.path(cfg$output, "bestdrug_per_clone_all_variants.tsv"),
            sep = "\t", quote = FALSE, row.names = FALSE)
write.table(B_patient, file.path(cfg$output, "B_patient_level_NES.tsv"), sep = "\t", quote = FALSE, row.names = FALSE)
write.table(C_patient, file.path(cfg$output, "C_patient_level_specificity.tsv"), sep = "\t", quote = FALSE, row.names = FALSE)
options(width = 200); print(as.data.frame(summary_tab))

# Figure: patient-level paired comparison (B) and specificity (C), signed ranking
cols <- c(dual_bulk = "#D55E00", scClone2DR = "#009E73")
pl <- bind_rows(
  mutate(filter(B_patient, ranking == "signed", variant %in% c("all", "melanoma", "solid")),
         panel = "B: matched NES, all drugs", y = NES),
  mutate(filter(C_patient, ranking == "signed", variant %in% c("all", "melanoma", "solid")),
         panel = "C: specificity (matched − mismatched)", y = specificity)) |>
  mutate(model = factor(model, c("dual_bulk", "scClone2DR")))
p <- ggplot(pl, aes(model, y)) +
  geom_hline(yintercept = 0, linetype = "dashed", colour = "grey50") +
  geom_line(aes(group = sample), colour = "grey70", linewidth = .3) +
  geom_point(aes(colour = model), size = 1.2) +
  geom_boxplot(aes(fill = model), alpha = .3, outlier.shape = NA, width = .4) +
  scale_colour_manual(values = cols) + scale_fill_manual(values = cols) +
  facet_grid(panel ~ variant, scales = "free_y") +
  labs(x = NULL, y = "patient-level value", title = "CIViC evaluation, one point per patient") +
  theme_bw() + theme(legend.position = "none")
ggsave(file.path(cfg$output, "FIG_patient_level_B_C.pdf"), p, width = 9, height = 6)

if (cfg$n_perm_null > 0) {
  p2 <- ggplot(mutate(D_clone, model = factor(model, c("dual_bulk", "scClone2DR"))),
               aes(model, obs, fill = model)) +
    geom_violin(alpha = .35) + geom_point(position = position_jitter(width = .08), size = .5) +
    geom_violin(aes(y = null_mean), fill = NA, colour = "black", linetype = "dashed") +
    scale_fill_manual(values = cols) + facet_wrap(~variant) +
    labs(x = NULL, y = "best-drug NES\n(dashed: permutation null of max)",
         title = "Figure 4 with selection null") + theme_bw() + theme(legend.position = "none")
  ggsave(file.path(cfg$output, "FIG_bestdrug_vs_null.pdf"), p2, width = 7, height = 4)
}
message("All outputs in ", cfg$output)
