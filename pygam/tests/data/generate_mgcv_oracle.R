# mgcv oracle fixture generator for the X1 p-value work (#163).
#
# This script is the only user-side dependency of the mgcv oracle:
# it generates the fixture data with a frozen seed, fits the reference
# models with mgcv, and writes
#   - mgcv_oracle_fixture.json  (the committed oracle: p-values + edf)
#   - factor_fixture.csv / spline_fixture.csv  (the exact data used)
# into its own directory (or the directory given as the first argument).
#
# Run once from the repository root:
#   Rscript pygam/tests/data/generate_mgcv_oracle.R
#
# Nothing from mgcv's source is read; mgcv is used strictly as a
# numerical black box (license discipline, X1 design brief).
#
# Provenance note: the seeded data draws are platform-reproducible
# (default Mersenne-Twister/Inversion); the fitted p-values can drift
# in trailing digits with R/mgcv/BLAS versions, which the JSON records.
# The committed JSON is the oracle the tests compare against.

suppressPackageStartupMessages(library(mgcv))

out_dir <- {
  args <- commandArgs(trailingOnly = TRUE)
  if (length(args) >= 1) {
    args[1]
  } else {
    file_arg <- grep("^--file=", commandArgs(FALSE), value = TRUE)
    if (length(file_arg)) dirname(sub("^--file=", "", file_arg)) else getwd()
  }
}

## Fixture A: linear + 3-level factor, the #163 case --------------------
## pyGAM side: LinearGAM(l(0) + f(1), lam=0); mgcv side: a purely
## parametric gam, whose factor row in anova()$pTerms.table is the
## term-level partial F on the treatment (drop-first) contrasts - the
## exact-OLS oracle. p.table is the coefficient-level table and has no
## factor row; pTerms.table is the term-level one (df, F, p-value).
set.seed(163)
n_a <- 300
x_a <- runif(n_a)
cat_a <- sample(0:2, n_a, replace = TRUE)
y_a <- 2 * x_a + 0.1 * cat_a + rnorm(n_a, 0, 1)

df_a <- data.frame(y = y_a, x = x_a, cat = factor(cat_a))
g_a <- mgcv::gam(y ~ x + cat, data = df_a, method = "GCV.Cp")

ptT <- anova(g_a)$pTerms.table
p_factor <- ptT["cat", "p-value"]

## Fixture B: spline terms, band oracle ---------------------------------
## pyGAM (B-spline basis, gridsearch-GCV lam) and mgcv (tp basis, GCV
## sp) use different bases, so the committed comparison is behavioral,
## not numerical: a true null must not be rejected by either; a strong
## signal must be rejected by both. edf is recorded to inform the
## Wood (2013) reference-df question for spline terms.
set.seed(164)
n_b <- 300
x_b <- runif(n_b)
y_null <- rnorm(n_b, 0, 1)
y_signal <- sin(2 * pi * x_b) + rnorm(n_b, 0, 0.3)

g_b0 <- mgcv::gam(y_null ~ s(x_b), method = "GCV.Cp")
g_b1 <- mgcv::gam(y_signal ~ s(x_b), method = "GCV.Cp")

s0 <- summary(g_b0)$s.table
s1 <- summary(g_b1)$s.table
p_null <- s0[1, "p-value"]
p_signal <- s1[1, "p-value"]
edf_null <- s0[1, "edf"]
edf_signal <- s1[1, "edf"]

## Fixture C: weak signal, fixed-sp sweep for the matched-edof oracle ----
## A weak effect (p-values land in the informative 0.01-0.5 range) with
## the smoothing FIXED per fit, so each (edf, p) point is a controlled
## reference: pyGAM pairs by effective dof at test time. k=25 so mgcv
## can reach the edf range pyGAM's 25-basis blocks occupy.
set.seed(2026)
n_c <- 300
x_c <- runif(n_c)
y_c <- 0.35 * sin(2 * pi * x_c) + rnorm(n_c, 0, 1)
d_c <- data.frame(y = y_c, x = x_c)
sweep_sp <- c(1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1)
sweep <- lapply(sweep_sp, function(sp) {
  g <- mgcv::gam(y ~ s(x, k = 25), data = d_c, sp = sp, method = "GCV.Cp")
  st <- summary(g)$s.table
  list(sp = sp, edf = st[1, "edf"], p_value = st[1, "p-value"])
})

# the committed tests assert bands against these values; a draw that
# violates them would fail CI permanently, so reject it here - before
# any fixture file is written
stopifnot(
  !is.na(p_factor), !is.na(p_null), !is.na(p_signal),
  p_null > 0.01, p_signal < 0.05,
  all(!is.na(vapply(sweep, function(pt) pt$p_value, numeric(1))))
)

write.csv(
  data.frame(x = x_c, y = y_c),
  file.path(out_dir, "weak_spline_fixture.csv"),
  row.names = FALSE
)

write.csv(
  data.frame(y = y_a, x = x_a, cat = cat_a),
  file.path(out_dir, "factor_fixture.csv"),
  row.names = FALSE
)
write.csv(
  data.frame(x = x_b, y_null = y_null, y_signal = y_signal),
  file.path(out_dir, "spline_fixture.csv"),
  row.names = FALSE
)

json <- c(
  "{",
  sprintf('  "r_version": "%s",', paste(R.version$major, R.version$minor, sep = ".")),
  sprintf('  "mgcv_version": "%s",', as.character(packageVersion("mgcv"))),
  sprintf(
    '  "factor_fixture": {"n": %d, "p_value": %.10g},',
    n_a, p_factor
  ),
  sprintf(
    '  "spline_null": {"n": %d, "edf": %.6g, "p_value": %.10g},',
    n_b, edf_null, p_null
  ),
  sprintf(
    '  "spline_signal": {"n": %d, "edf": %.6g, "p_value": %.10g},',
    n_b, edf_signal, p_signal
  ),
  sprintf('  "spline_matched": {"n": %d, "points": [', n_c),
  paste0(
    vapply(sweep, function(pt) {
      sprintf(
        '    {"sp": %.6g, "edf": %.6g, "p_value": %.10g}',
        pt$sp, pt$edf, pt$p_value
      )
    }, character(1)),
    collapse = ",\n"
  ),
  "  ]}",
  "}"
)
writeLines(json, file.path(out_dir, "mgcv_oracle_fixture.json"))

cat("mgcv oracle fixture written to", out_dir, "\n")
cat("  factor p-value:", format(p_factor), "\n")
cat("  spline null p-value:", format(p_null), " edf:", format(edf_null), "\n")
cat("  spline signal p-value:", format(p_signal), " edf:", format(edf_signal), "\n")
cat("  matched sweep points:", length(sweep), "\n")
