library(ggplot2)
library(dplyr)
library(readr)
library(ggrepel)
library(stats)

plot_volcano <- function(df, outfile){

  df <- df %>% mutate(`-log10(pval)` = -log10(HR_p_val))
  
  top10_proteins <- df %>%
    filter(p_val_bfi < 0.05) %>%
    arrange(p_val_bfi) %>%
    slice_head(n = 10) %>%
    pull(Pro_code)

  df <- df %>%
    mutate(sig = case_when(
      HR_p_val < 0.05 & HR > 1 ~ "Up",
      HR_p_val < 0.05 & HR < 1 ~ "Down",
      TRUE ~ "NS"
    ))

  p <- ggplot(df, aes(x = HR, y = `-log10(pval)`, color = sig)) +
    geom_point(size=1.5, alpha=1) +
    scale_color_manual(values = c("NS"="#a7aaac", "Up"="#db5143", "Down"="#3b6fb6")) +
    geom_hline(yintercept = -log10(0.05), linetype="dashed", color="black") +
    geom_vline(xintercept = 1, linetype="dashed", color="black") +
    geom_text_repel(data = subset(df, Pro_code %in% top10_proteins),
                    aes(label = Pro_code),
                    size = 2.5, color="black", max.overlaps = Inf) +
    theme_classic() +
    theme(legend.title = element_blank(),
          legend.position = "right",
          axis.text = element_text(size=10),
          axis.title = element_text(size=11)) +
    labs(x="Hazard Ratio (HR)", y="-log10(p-value)")
  
  ggsave(outfile, p, width=6, height=4, dpi=300)
}

# model1
model1 <- read_csv("17.Cox_M1_all.csv")
plot_volcano(model1, "19.model1_volcano.pdf")

# model2
model2 <- read_csv("18.Cox_M2_all.csv")
plot_volcano(model2, "19.model2_volcano.pdf")
