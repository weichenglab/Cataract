library(dplyr)
library(ggplot2)

data <- read.csv('04.cataract_cov_protemics.csv')

Proimportance <- read.csv('20.ProImportance.csv')

protein <- Proimportance$Protein[1:6]

dir.create('33.event_rate_for_percentile/', recursive = TRUE)

for (protein_name in protein) {
  data <- data %>%
    mutate(percentile = percent_rank(!!sym(protein_name)) * 100)

  data$percentile_group <- cut(
    data$percentile,
    breaks = seq(0, 100, by = 1),
    include.lowest = TRUE
  )

  incidence_df <- data %>%
    group_by(percentile_group) %>%
    summarise(
      mean_percentile = mean(percentile, na.rm = TRUE),
      incidence = mean(senile_cataract == 1, na.rm = TRUE)
    )

  p <- ggplot(incidence_df, aes(x = mean_percentile, y = incidence, color = mean_percentile)) +
    
    geom_point(alpha = 0.9, size = 2.5, shape = 16) +
    geom_smooth(method = "loess", se = TRUE, color = "#c2c2c2", fill = "#c2c2c2", alpha = 0.3) +
    scale_color_gradient(low = "#eda2c7", high = "#ea075e") +
    scale_y_continuous(labels = scales::percent_format(accuracy = 1)) +
    labs(
      x = "Expression Percentile",
      y = "Observed Cataract Event Rate [%]",
      color = "Percentile",
      title = paste0("Cataract Event Rate for ", protein_name)
    ) +
    theme_classic()

  ggsave(
    filename = paste0("33.event_rate_for_percentile/incidence_vs_", protein_name, ".pdf"),
    plot = p,
    width = 6, height = 4, dpi = 300
  )
  
  ggsave(
    filename = paste0("33.event_rate_for_percentile/incidence_vs_", protein_name, ".png"),
    plot = p,
    width = 6, height = 4, dpi = 300
  )

}
