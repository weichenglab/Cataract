library(VennDiagram)

other_cataract_result <- read.csv('/home/wulab/wangrui/03.project/03.other_cataract/20.ProImportance.csv')

other_cataract_only_result <- read.csv('/home/wulab/wangrui/03.project/03.other_cataract/30.Sensitivity/20.ProImportance.csv')

senile_cataract_result <- read.csv('/home/wulab/wangrui/03.project/03.senile_cataract/20.ProImportance.csv')

senile_cataract_only_result <- read.csv('/home/wulab/wangrui/03.project/03.senile_cataract/30.Sensitivity/20.ProImportance.csv')

set1 <- other_cataract_result$Protein

set2 <- other_cataract_only_result$Protein

set3 <- senile_cataract_result$Protein

set4 <- senile_cataract_only_result$Protein

pdf("37.o_s_Venn_diagram.pdf", width =15, height = 10)

venn.plot <-venn.diagram(
  x = list(other_cataract_result = set1, other_cataract_only = set2, senile_cataract= set3, senile_cataract_only=set4),
  filename = NULL, 
  fill = c("#c3c1df", "#bcdbb3", "#f4c498", "#abc6e4"),
  alpha = 0.5,
  col = "white",
  cex = 1.5,
  cat.cex = 1.5,
  category.names = c("Other cataract", "Other cataract only", "Senile cataract", "Senile cataract only")
)

grid.draw(venn.plot)

dev.off()

common_proteins <- Reduce(intersect, list(set1, set2, set3, set4))

# "CRYBB2" "GDF15"
