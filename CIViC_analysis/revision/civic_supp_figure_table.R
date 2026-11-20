#!/usr/bin/env Rscript
# =============================================================================
# Supplementary figure + table for the CIViC analysis
#   (1) signed vs |ΔLOR| ranking (same best-drug-per-clone analysis as Fig. 4)
#   (2) clone level (unpaired rank-sum, as in the paper) vs patient level
#       (NES averaged over the clones of each patient, paired signed-rank)
#
# Input : output_v2/gsea_all_long.rds   (produced by civic_revision_v2.R)
# Output: output_v2/FIG_supp_civic_signed_patient.pdf / .png
#         output_v2/TABLE_supp_civic_signed_patient.tsv / .tex
# Usage : Rscript civic_supp_figure_table.R [output_dir]
# =============================================================================
suppressPackageStartupMessages({library(dplyr); library(tidyr); library(ggplot2); library(patchwork)})
out <- if (length(commandArgs(TRUE))) commandArgs(TRUE)[1] else "output_v2"
res <- readRDS(file.path(out, "gsea_all_long.rds"))

# matched NES (drug's own CIViC gene set, all evidence) and best drug per clone (by NES), as in Fig. 4
best <- res |> filter(is.na(perm), variant == "all", set_drug == dlor_drug) |>
  group_by(model, ranking, sample, clone) |> slice_max(NES, n = 1, with_ties = FALSE) |> ungroup() |>
  mutate(model = factor(model, c("dual_bulk", "scClone2DR")))
patient <- best |> group_by(model, ranking, sample) |> summarise(NES = mean(NES), .groups = "drop")

fmt_p <- function(p) ifelse(p < 1e-3, formatC(p, format = "e", digits = 1),
                     ifelse(p < 0.01, formatC(p, format = "f", digits = 4), formatC(p, format = "f", digits = 3)))

# ---- table ---------------------------------------------------------------
tab <- bind_rows(lapply(c("signed", "magnitude"), function(rk) {
  b <- filter(best, ranking == rk); p <- filter(patient, ranking == rk)
  w <- p |> pivot_wider(names_from = model, values_from = NES) |> filter(is.finite(dual_bulk), is.finite(scClone2DR))
  bind_rows(
    tibble(ranking = rk, level = "clone (unpaired rank-sum)",
           n = sprintf("%d vs %d clones", sum(b$model == "dual_bulk"), sum(b$model == "scClone2DR")),
           median_dual_bulk = median(b$NES[b$model == "dual_bulk"]), median_scClone2DR = median(b$NES[b$model == "scClone2DR"]),
           difference = median(b$NES[b$model == "scClone2DR"]) - median(b$NES[b$model == "dual_bulk"]),
           p = wilcox.test(NES ~ model, data = b, exact = FALSE)$p.value),
    tibble(ranking = rk, level = "patient (paired signed-rank)", n = sprintf("%d patients", nrow(w)),
           median_dual_bulk = median(w$dual_bulk), median_scClone2DR = median(w$scClone2DR),
           difference = median(w$scClone2DR - w$dual_bulk),
           p = wilcox.test(w$scClone2DR, w$dual_bulk, paired = TRUE, exact = FALSE)$p.value))
})) |> mutate(ranking = recode(ranking, signed = "signed ΔLOR", magnitude = "|ΔLOR|"))
write.table(mutate(tab, across(where(is.numeric), ~ signif(.x, 3))), file.path(out, "TABLE_supp_civic_signed_patient.tsv"),
            sep = "\t", quote = FALSE, row.names = FALSE)
print(as.data.frame(tab), digits = 3)

tex <- c("\\begin{table}[!ht]", "\\centering", "\\small",
  paste0("\\caption{CIViC enrichment of the best-scoring drug per clone (all CIViC evidence), ranking genes by signed $\\Delta$LOR ",
         "(the analysis of Fig.~\\ref{fig:civic-eval}) or by $|\\Delta$LOR$|$. Clone level: two-sided Wilcoxon rank-sum test, as in the Methods. ",
         "Patient level: NES averaged over the clones of each patient, two-sided paired Wilcoxon signed-rank test. ",
         "Differences are scClone2DR minus dual bulk (difference of medians at clone level, median of paired differences at patient level).}"),
  "\\label{stab:civic-signed-patient}",
  "\\begin{tabular}{llcccc}", "\\hline",
  "Ranking & Level & $n$ & Median NES (dual bulk / \\toolname) & Difference & $p$ \\\\", "\\hline",
  apply(tab, 1, function(r) sprintf("%s & %s & %s & %.2f / %.2f & %.2f & %s \\\\", ifelse(grepl("signed", r[["ranking"]]), "signed $\\Delta$LOR", "$|\\Delta$LOR$|$"),
        r[["level"]], r[["n"]], as.numeric(r[["median_dual_bulk"]]), as.numeric(r[["median_scClone2DR"]]),
        as.numeric(r[["difference"]]), fmt_p(as.numeric(r[["p"]])))),
  "\\hline", "\\end{tabular}", "\\end{table}")
writeLines(tex, file.path(out, "TABLE_supp_civic_signed_patient.tex"))

# ---- figure --------------------------------------------------------------
cols <- c(dual_bulk = "#E0B896", scClone2DR = "#98D0C0")
s_clone <- filter(best, ranking == "signed"); s_pat <- filter(patient, ranking == "signed")
p_clone <- tab$p[tab$ranking == "signed ΔLOR" & grepl("clone", tab$level)]
p_pat   <- tab$p[tab$ranking == "signed ΔLOR" & grepl("patient", tab$level)]

pa <- ggplot(s_clone, aes(model, NES, fill = model)) +
  geom_violin(alpha = .9, colour = "grey20") +
  geom_jitter(width = .12, size = .8, alpha = .8) +
  scale_fill_manual(values = cols) +
  annotate("text", x = 1.5, y = max(s_clone$NES) * 1.08, size = 3.3,
           label = sprintf("rank-sum p = %s", fmt_p(p_clone))) +
  labs(x = NULL, y = expression(paste("NES (signed ", Delta, "LOR ranking)")), title = "Clone level") +
  theme_bw() + theme(legend.position = "none")

pb <- ggplot(s_pat, aes(model, NES)) +
  geom_line(aes(group = sample), colour = "grey70", linewidth = .35) +
  geom_boxplot(aes(fill = model), alpha = .8, width = .4, outlier.shape = NA, colour = "grey20") +
  geom_point(size = 1) +
  scale_fill_manual(values = cols) +
  annotate("text", x = 1.5, y = max(s_pat$NES) * 1.08, size = 3.3,
           label = sprintf("paired signed-rank p = %s", fmt_p(p_pat))) +
  labs(x = NULL, y = "NES averaged over clones of a patient", title = "Patient level (n = 48)") +
  theme_bw() + theme(legend.position = "none")

fig <- (pa | pb) + plot_annotation(tag_levels = "a")
ggsave(file.path(out, "FIG_supp_civic_signed_patient.pdf"), fig, width = 8, height = 4)
ggsave(file.path(out, "FIG_supp_civic_signed_patient.png"), fig, width = 8, height = 4, dpi = 200)
message("Wrote figure and table to ", out)
