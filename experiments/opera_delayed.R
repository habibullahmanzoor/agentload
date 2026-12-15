args <- commandArgs(trailingOnly = TRUE)
events <- read.csv(args[1], check.names = FALSE)
experts <- as.matrix(events[, -1, drop = FALSE])
# Each row is a label-arrival event. The extra row exposes the final weights.
fit <- opera::mixture(
  Y = c(events[[1]], 0),
  experts = rbind(experts, rep(0, ncol(experts))),
  model = "EWA", loss.type = "absolute", loss.gradient = FALSE,
  parameters = list(eta = 1), quiet = TRUE
)
stopifnot(nrow(fit$weights) == nrow(events) + 1L)
write.table(fit$weights, args[2], sep = ",", row.names = FALSE, col.names = FALSE)
