library(survival)
library(survminer)
library(ggplot2)

disease <- "senile_cataract"

data <- read.csv('04.cataract_cov_protemics.csv')

data <- data[data$senile_cataract == 1,]

p <- ggplot(data, aes(x = senile_cataract_y_time)) +
  geom_histogram(aes(y = ..density..),
                 binwidth = 0.5, 
		 fill = "#9CB0C3", 
		 color = "#9CB0C3", 
		 linewidth = 1, 
		 alpha = 0.9) +
  labs(title = "", 
       subtitle = "", 
       x = "Follow-up Diagnosis time (years)", 
       y = "Density") +
  scale_x_continuous(expand = expansion(mult = c(0, 0.02)), limits = c(0, NA)) +
  scale_y_continuous(expand = expansion(mult = c(0, 0.02)), limits = c(0, NA)) +
  theme(
    panel.background = element_blank(),
    panel.grid = element_blank(),
    axis.line.x = element_line(color = "black"),
    axis.line.y = element_line(color = "black"),
    
    axis.text.x = element_text(color = "black"),
    axis.text.y = element_text(color = "black"),
    
    axis.title.x = element_text(color = "black"),
    axis.title.y = element_text(color = "black"),
    
    axis.ticks = element_line(color = "black"),

    plot.title = element_text(size = 14, face = "bold")
  )

ggsave(paste0('05.Distribution_of_followup_time_incident_', disease, '.pdf'), p, 
       width = 8,
       height = 6)

data$years <- data$Age_at_recruitment + data$senile_cataract_y_time

p <- ggplot(data, aes(x = years)) +
  geom_histogram(aes(y = ..density..),
                 binwidth = 0.5,
		 fill = "#7c9d97",
		 color = "#7c9d97",
		 linewidth = 1,
		 alpha = 0.9) +
  labs(title = "",
       subtitle = "",
       x = paste("Age at first reported", disease, "(years)"),
       y = "Density") +
  scale_y_continuous(expand = expansion(mult = c(0, 0.02)), limits = c(0, NA)) +
  theme(
    panel.background = element_blank(),
    panel.grid = element_blank(),
    axis.line.x = element_line(color = "black"),
    axis.line.y = element_line(color = "black"),

    axis.text.x = element_text(color = "black"),
    axis.text.y = element_text(color = "black"),

    axis.title.x = element_text(color = "black"),
    axis.title.y = element_text(color = "black"),

    axis.ticks = element_line(color = "black"),

    plot.title = element_text(size = 14, face = "bold")
  )

ggsave(paste0("05.Distribution_of_age_at_first_", disease, "_cases.pdf"), p,
       width = 8,
       height = 6)
