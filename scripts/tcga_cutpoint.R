# Secondary analysis only. stdin contains TCGA out-of-fold scores and TCGA OS.
# Export every cell type, irrespective of its statistic.
args <- commandArgs(trailingOnly = TRUE)
d <- read.csv(file("stdin"), check.names = FALSE)
cells <- setdiff(names(d), c("time_days", "event"))
stopifnot(length(cells) == 8, complete.cases(d))
model <- survminer::surv_cutpoint(
    d, time = "time_days", event = "event", variables = cells,
    minprop = 0.20, progressbar = FALSE
)
cuts <- vapply(cells, function(k) unname(model[[k]]$estimate), numeric(1))
stats <- vapply(cells, function(k) unname(model[[k]]$statistic), numeric(1))
low <- vapply(cells, function(k) sum(d[[k]] <= cuts[k]), integer(1))
# Retain boundary ties when the observed TCGA value is read back in Python.
output <- data.frame(cell = cells, cutpoint = sprintf("%.17g", cuts), statistic = stats,
                     n_low = low, n = nrow(d), events = sum(d$event))
write.csv(output, args[1], row.names = FALSE)
