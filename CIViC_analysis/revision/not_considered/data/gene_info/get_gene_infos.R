library(rtracklayer)
gtf <- rtracklayer::import("Homo_sapiens.GRCh38.111.gtf.gz")
genes <- as.data.frame(gtf[gtf$type == "gene"])
gene_info <- genes[, c("gene_id", "gene_name", "gene_biotype")]
gene_info$gene_name[is.na(gene_info$gene_name)] <- ""   # misc.R expects empty string, not NA
write.csv(gene_info, "Homo_sapiens.GRCh38.111.gene_info.csv", row.names = FALSE)
