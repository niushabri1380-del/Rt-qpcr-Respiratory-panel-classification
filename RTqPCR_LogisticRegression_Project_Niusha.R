# Molecular Diagnostics Mini-Project (Respiratory RT-qPCR, 2024)
# Niusha Bagheri — Logistic Regression + ROC
# -------------------------------------------------------------
# This script builds a logistic regression model to predict
# gold-standard infection status from Ct values (and optional covariates).
# Dataset is learning-focused / simulated-style but structured like public reporting.

# 1) Packages
suppressPackageStartupMessages({
  library(tidyverse)
  library(pROC)
  library(broom)
})

# 2) Load data (place the CSV in the same folder as this script)
df <- read_csv("rtqpcr_respiratory_2024_dataset.csv")

# 3) Basic cleaning
df <- df %>%
  mutate(
    y = if_else(Gold_Standard_Status == "Positive", 1, 0),
    Ct_filled = if_else(is.na(Ct_Value), 40, Ct_Value),
    Detected = if_else(is.na(Ct_Value), 0, 1),
    Sample_Type = factor(Sample_Type),
    Assay = factor(Assay)
  )

# 4) Quick summary
cat("\n--- Dataset Summary ---\n")
print(df %>% count(Gold_Standard_Status))
cat("\nCt (detected only):\n")
print(df %>% filter(Detected==1) %>% summarise(mean_Ct=mean(Ct_filled), sd_Ct=sd(Ct_filled)))

# 5) Logistic regression models
# Model A: Ct only
m_ct <- glm(y ~ Ct_filled, data=df, family=binomial)

# Model B: Ct + sample type + assay
m_full <- glm(y ~ Ct_filled + Sample_Type + Assay, data=df, family=binomial)

cat("\n--- Logistic Regression (Ct only) ---\n")
print(summary(m_ct))

cat("\n--- Logistic Regression (Ct + covariates) ---\n")
print(summary(m_full))

# 6) Odds ratios
or_tbl <- tidy(m_full, exponentiate = TRUE, conf.int = TRUE) %>%
  select(term, estimate, conf.low, conf.high, p.value) %>%
  arrange(p.value)

cat("\n--- Odds Ratios (Model B) ---\n")
print(or_tbl)

# 7) ROC + AUC
df$prob <- predict(m_full, type="response")
roc_obj <- roc(df$y, df$prob)

cat("\n--- ROC / AUC ---\n")
print(auc(roc_obj))

# 8) Choose best probability threshold (Youden’s J)
best <- coords(roc_obj, "best",
               ret=c("threshold","sensitivity","specificity","ppv","npv"),
               best.method="youden")
cat("\n--- Best threshold (Youden) ---\n")
print(best)

# 9) Confusion matrix at best threshold
thr <- as.numeric(best["threshold"])
df$pred <- if_else(df$prob >= thr, 1, 0)

cm <- table(Predicted=df$pred, Actual=df$y)
cat("\n--- Confusion Matrix (Best threshold) ---\n")
print(cm)

TP <- cm["1","1"]; TN <- cm["0","0"]; FP <- cm["1","0"]; FN <- cm["0","1"]
sens <- TP/(TP+FN); spec <- TN/(TN+FP); acc <- (TP+TN)/sum(cm)

cat("\n--- Metrics ---\n")
cat(sprintf("Sensitivity: %.2f | Specificity: %.2f | Accuracy: %.2f\n", sens, spec, acc))

# 10) Save plots
ggplot(df, aes(x=Ct_filled, fill=Gold_Standard_Status)) +
  geom_histogram(bins=25, alpha=0.7, position="identity") +
  labs(title="Ct Distribution by Gold Standard Status", x="Ct (undetected = 40)", y="Count") +
  theme_minimal()

ggsave("ct_distribution.png", width=8, height=5)

png("roc_curve.png", width=800, height=600)
plot(roc_obj, main="ROC Curve — Logistic Regression (Ct + covariates)")
dev.off()

cat("\nSaved plots: ct_distribution.png, roc_curve.png\n")
