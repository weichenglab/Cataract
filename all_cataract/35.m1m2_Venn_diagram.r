library(VennDiagram)

M1_result <- read.csv('17.Cox_M1_all.csv')

M1_res_bfi <- M1_result[M1_result$p_val_bfi < 0.05, ]

M2_result <- read.csv('18.Cox_M2_all.csv')

M2_res_bfi <- M2_result[M2_result$p_val_bfi < 0.05, ]

set1 <- M1_res_bfi$Pro_code

set2 <- M2_res_bfi$Pro_code

pdf("35.m1m2_vennDiagram.pdf", width =10, height = 10)

venn.plot <-venn.diagram(
  x = list(Model1 = set1, Model2 = set2),
  filename = NULL, 
  fill = c("#badcb2", "#c8b6d9"),
  alpha = 0.5,
  col = "white",
  cex = 1.5,
  cat.cex = 1.5,
  category.names = c("Model 1", "Model 2")
)

grid.draw(venn.plot)

dev.off()
