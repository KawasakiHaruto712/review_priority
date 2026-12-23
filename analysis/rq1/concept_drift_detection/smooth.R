# 精度表をならす（design.md §17.6。2026-12-23 改めた）：
#   値 = b0 + f(x, d) + b(評価日) + 残り
#   f はテンソル積の滑らかな面 te(x, d)、b は評価日ごとのばらつき（変量効果）。重みは付けない。ならす強さは fREML（bam）。
# 使い方：Rscript smooth.R <入力 csv> <出力 csv> <メタ json> <k_day> <k_shift>
#   入力の列 x（周期の始まりからの日数）・d（ずれの日数）・value。value が空の行は当てはめに使わず、面の高さだけを出す。
#   出力の列 fit（b0 + f）・se（その標準誤差）・day_effect（b。値のない評価日は空）。
suppressPackageStartupMessages(library(mgcv))
a <- commandArgs(trailingOnly = TRUE)
dat <- read.csv(a[1])
fit_dat <- dat[!is.na(dat$value), ]
kx <- min(as.integer(a[4]), length(unique(fit_dat$x)))
kd <- min(as.integer(a[5]), length(unique(fit_dat$d)))
days <- sort(unique(fit_dat$x))
fit_dat$day <- factor(fit_dat$x, levels = days)
t0 <- proc.time()[["elapsed"]]
b <- bam(value ~ te(x, d, k = c(kx, kd)) + s(day, bs = "re"), data = fit_dat, method = "fREML", discrete = TRUE)
sec <- proc.time()[["elapsed"]] - t0
# 面だけの高さ：評価日の項を外して予測する（外す項の水準は結果に効かないので、どの行にも 1 つ目を入れておく）
new <- data.frame(x = dat$x, d = dat$d, day = factor(days[1], levels = days))
p <- predict(b, newdata = new, exclude = "s(day)", se.fit = TRUE, discrete = FALSE)
eff <- coef(b)[grep("^s\\(day\\)", names(coef(b)))]
write.csv(data.frame(x = dat$x, d = dat$d, fit = as.numeric(p$fit), se = as.numeric(p$se.fit),
                     day_effect = as.numeric(eff[match(dat$x, days)])), a[2], row.names = FALSE, na = "")
set.seed(42)
# discrete = TRUE では面の項の名前が te(d,x) の順になることがあるので、名前の頭で引く
kc <- k.check(b)
kc <- kc[grep("^te", rownames(kc)), ]
num <- function(v) paste0("[", paste(format(v, digits = 8, trim = TRUE), collapse = ", "), "]")
labels <- sapply(b$smooth, function(s) s$label)
edf <- sapply(b$smooth, function(s) sum(b$edf[s$first.para:s$last.para]))
writeLines(paste0("{\"mgcv\": \"", as.character(packageVersion("mgcv")), "\", \"formula\": \"te(x, d) + s(day, bs = re)\", \"method\": \"fREML\"",
  ", \"k\": ", num(c(kx, kd)), ", \"n_used\": ", nrow(fit_dat), ", \"n_predicted\": ", nrow(dat),
  ", \"sp\": ", num(b$sp), ", \"edf\": ", num(edf[grepl("^te", labels)]), ", \"edf_day\": ", num(edf[labels == "s(day)"]),
  ", \"residual_sd\": ", num(sqrt(b$sig2)), ", \"day_effect_sd\": ", num(sd(eff)),
  ", \"k_check\": {\"k_prime\": ", num(kc[[1]]), ", \"edf\": ", num(kc[[2]]), ", \"k_index\": ", num(kc[[3]]),
  ", \"p_value\": ", num(kc[[4]]), "}, \"elapsed_sec\": ", num(sec), "}"), a[3])
