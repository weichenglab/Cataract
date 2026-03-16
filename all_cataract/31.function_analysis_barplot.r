library(ggplot2)
library(tidyverse)

files <- list.files(path = "/home/wulab/wangrui/03.project/03.all_cataract/",
                    pattern = "", full.names = TRUE)

read_and_top5 <- function(file) {
  df <- read.csv(file, stringsAsFactors = FALSE, header = F, col.names = c("ID","Description","GeneRatio","BgRatio","pvalue","p.adjust","qvalue","geneID","Count"))
  
  db_name <- str_extract(basename(file), "BP|CC|MF|KEGG|REAC|WP")
  
  df <- df %>%
    mutate(Database = db_name) %>%
    arrange(p.adjust) %>%
    slice(1:10) %>%
    select(Term = ID, p.adjust, Database, Count)
  
  return(df)
}

all_df <- map_df(files, read_and_top5)

all_df$Term <- tolower(
  gsub("_", " ",
       gsub("^(GOBP_|GOCC_|GOMF_|KEGG_|REACTOME_|WP_)", "", all_df$Term)
  )
)

all_df$Term <- make.unique(all_df$Term)

all_df <- all_df %>%
  mutate(Term = factor(Term, levels = unique(Term)))

p <- ggplot(all_df, aes(x = Term, y = -log10(p.adjust), fill = Database)) +
    geom_bar(stat = "identity") +
    #coord_flip() +
    labs(x = "", y = "-log10(FDR)", title = "") +
    theme_minimal(base_size = 14) +
    scale_fill_brewer(palette = "Set2") +
    theme(
      axis.text.x = element_text(angle = 90, vjust = 0.5, hjust = 1)
    )

ggsave("07.GO_enrichment_barplot.pdf", plot = p, width = 20, height = 10)
