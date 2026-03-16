library(stringr)
library(dplyr)
library(clusterProfiler)
library(DOSE)
library(enrichplot)
library(psych)
library(ggplot2)

cox_result <- read.csv('18.Cox_M2_all.csv')

genes <- cox_result[cox_result$p_val_bfi < 0.05, ]$Pro_code

module_name <- 'model2'

#### GOBP
gmt_bp <- read.gmt("c5.go.bp.v2024.1.Hs.symbols.gmt")

ego_bp <- enricher(
  gene = genes,
  TERM2GENE = gmt_bp,
  pAdjustMethod = "fdr",
  pvalueCutoff = 0.05
)

filtered_GO <- ego_bp

filtered_GO@result <- ego_bp@result %>% filter(p.adjust < 0.05)

csv_file <- paste0("30.GO_enrich_results_BP_", module_name, ".csv")

GO_df <- as.data.frame(filtered_GO)

write.csv(GO_df, file = csv_file, row.names = FALSE)

message("Finished module: ", module_name)

####GOMF
gmt_mf <- read.gmt("c5.go.mf.v2024.1.Hs.symbols.gmt")

ego_mf <- enricher(
  gene = genes,
  TERM2GENE = gmt_mf,
  pAdjustMethod = "fdr",
  pvalueCutoff = 0.05
)

filtered_GO <- ego_mf

filtered_GO@result <- ego_mf@result %>% filter(p.adjust < 0.05)

csv_file <- paste0("30.GO_enrich_results_MF_", module_name, ".csv")

GO_df <- as.data.frame(filtered_GO)

write.csv(GO_df, file = csv_file, row.names = FALSE)

message("Finished module: ", module_name)

#### GOCC
gmt_cc <- read.gmt("c5.go.cc.v2024.1.Hs.symbols.gmt")

ego_cc <- enricher(
  gene = genes,
  TERM2GENE = gmt_cc,
  pAdjustMethod = "fdr",
  pvalueCutoff = 0.05
)

filtered_GO <- ego_cc

filtered_GO@result <- ego_cc@result %>% filter(p.adjust < 0.05)

csv_file <- paste0("30.GO_enrich_results_CC_", module_name, ".csv")

GO_df <- as.data.frame(filtered_GO)

write.csv(GO_df, file = csv_file, row.names = FALSE)

message("Finished module: ", module_name)

#### KEGG
gmt_kegg <- read.gmt("c2.cp.kegg_medicus.v2024.1.Hs.symbols.gmt")

ego_kegg <- enricher(
  gene = genes,
  TERM2GENE = gmt_kegg,
  pAdjustMethod = "fdr",
  pvalueCutoff = 0.05
)

filtered_GO <- ego_kegg
filtered_GO@result <- ego_kegg@result %>% filter(p.adjust < 0.05)

csv_file <- paste0("30.GO_enrich_results_KEGG_", module_name, ".csv")

GO_df <- as.data.frame(filtered_GO)

write.csv(GO_df, file = csv_file, row.names = FALSE)

message("Finished module: ", module_name)

#### reactome
gmt_reac <- read.gmt("c2.cp.reactome.v2024.1.Hs.symbols.gmt")

ego_reac <- enricher(
  gene = genes,
  TERM2GENE = gmt_reac,
  pAdjustMethod = "fdr",
  pvalueCutoff = 0.05
)

filtered_GO <- ego_reac

filtered_GO@result <- ego_reac@result %>% filter(p.adjust < 0.05)

csv_file <- paste0("30.GO_enrich_results_REAC_", module_name, ".csv")

GO_df <- as.data.frame(filtered_GO)

write.csv(GO_df, file = csv_file, row.names = FALSE)

message("Finished module: ", module_name)

#### WP
gmt_wp <- read.gmt("c2.cp.wikipathways.v2024.1.Hs.symbols.gmt")

ego_wp <- enricher(
  gene = genes,
  TERM2GENE = gmt_wp,
  pAdjustMethod = "fdr",
  pvalueCutoff = 0.05
)

filtered_GO <- ego_wp

filtered_GO@result <- ego_wp@result %>% filter(p.adjust < 0.05)

csv_file <- paste0("30.GO_enrich_results_WP_", module_name, ".csv")

GO_df <- as.data.frame(filtered_GO)

write.csv(GO_df, file = csv_file, row.names = FALSE)

message("Finished module: ", module_name)
