library(VennDiagram)

cataract_result <- read.csv('20.ProImportance.csv')

other_cataract_result <- read.csv('../03.other_cataract/20.ProImportance.csv')

senile_cataract_result <- read.csv('../03.senile_cataract/20.ProImportance.csv')

set1 <- cataract_result$Protein

set2 <- other_cataract_result$Protein

set3 <- senile_cataract_result$Protein

pdf("36.cataract_o_s_Venn_diagram.pdf", width =10, height = 10)

venn.plot <-venn.diagram(
  x = list(cataract_result = set1, other_cataract = set2, senile_cataract= set3),
  filename = NULL, 
  fill = c("#c3c1df", "#bcdbb3", "#f4c498"),
  alpha = 0.5,
  col = "white",
  cex = 1.5,
  cat.cex = 1.5,
  category.names = c("All cataract", "Other cataract", "Senile cataract")
)

grid.draw(venn.plot)

dev.off()
