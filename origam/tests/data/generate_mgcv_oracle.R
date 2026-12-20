# mgcv oracle fixture generator for the X1 p-value work (#163).
#
# This script is the only user-side dependency of the mgcv oracle:
# it generates the fixture data with a frozen seed, fits the reference
# models with mgcv, and writes
#   - mgcv_oracle_fixture.json  (the committed oracle: p-values + edf)
#   - factor_fixture.csv / spline_fixture.csv / weak_spline_fixture.csv
#     / two_penalty_fixture.csv  (the exact data used)
# into its own directory (or the directory given as the first argument).
#
# Run once from the repository root:
#   Rscript origam/tests/data/generate_mgcv_oracle.R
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

## Fixture D/E: REML oracle (X3, #70/#192) --------------------------------
## method="REML" - mgcv's likelihood-based smoothing selection, the
## black-box arbiter for the pyGAM REML statistic. Fixture D re-uses
## the weak-spline draw above (set.seed(2026)); fixture E is two
## smoothers with distinct true roughness so per-penalty selection is
## observable: a wiggly truth on x1, a smooth one on x2.
set.seed(2027)
n_e <- 300
x1_e <- runif(n_e)
x2_e <- runif(n_e)
y_e <- sin(6 * pi * x1_e) + 0.3 * sin(2 * pi * x2_e) + rnorm(n_e, 0, 0.4)
d_e <- data.frame(y = y_e, x1 = x1_e, x2 = x2_e)

g_d <- mgcv::gam(y ~ s(x, k = 25), data = d_c, method = "REML")
st_d <- summary(g_d)$s.table
reml_edf_weak <- st_d[1, "edf"]
reml_sp_weak <- g_d$sp[1]

g_e <- mgcv::gam(y ~ s(x1, k = 25) + s(x2, k = 25), data = d_e, method = "REML")
st_e <- summary(g_e)$s.table
reml_edf_wiggly <- st_e[1, "edf"]
reml_sp_wiggly <- g_e$sp[1]
reml_edf_smooth <- st_e[2, "edf"]
reml_sp_smooth <- g_e$sp[2]

stopifnot(
  !is.na(reml_edf_weak), !is.na(reml_sp_weak),
  !is.na(reml_edf_wiggly), !is.na(reml_edf_smooth),
  reml_edf_wiggly > reml_edf_smooth
)

write.csv(
  data.frame(x1 = x1_e, x2 = x2_e, y = y_e),
  file.path(out_dir, "two_penalty_fixture.csv"),
  row.names = FALSE
)

## Fixture F: factor-by oracle (X4, #305/#289/#238) -----------------------
## one smooth per factor level with level-dependent truth: level 0
## gentle, level 1 wiggly. method="REML". Per-level edf recorded in
## factor-level order.
set.seed(2028)
n_f <- 400
x_f <- runif(n_f)
fac_f <- sample(0:1, n_f, replace = TRUE)
y_f <- ifelse(fac_f == 0,
              1.2 * sin(2 * pi * x_f),
              2.5 * sin(6 * pi * x_f)) + rnorm(n_f, 0, 0.3)
d_f <- data.frame(y = y_f, x = x_f, fac = factor(fac_f))
g_f <- mgcv::gam(y ~ fac + s(x, by = fac), data = d_f, method = "REML")
st_f <- summary(g_f)$s.table
by_edf <- as.numeric(st_f[, "edf"])
stopifnot(all(is.finite(by_edf)), by_edf[2] > by_edf[1])
write.csv(
  data.frame(x = x_f, fac = fac_f, y = y_f),
  file.path(out_dir, "factor_by_fixture.csv"),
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
  "  ]},",
  sprintf(
    '  "reml_weak_spline": {"edf": %.6g, "sp": %.6g},',
    reml_edf_weak, reml_sp_weak
  ),
  sprintf(
    '  "reml_two_penalty": {"edf_wiggly": %.6g, "sp_wiggly": %.6g, "edf_smooth": %.6g, "sp_smooth": %.6g},',
    reml_edf_wiggly, reml_sp_wiggly, reml_edf_smooth, reml_sp_smooth
  ),
  sprintf(
    '  "factor_by": {"edf_level0": %.6g, "edf_level1": %.6g}',
    by_edf[1], by_edf[2]
  ),
  "}"
)
writeLines(json, file.path(out_dir, "mgcv_oracle_fixture.json"))

cat("mgcv oracle fixture written to", out_dir, "\n")
cat("  factor p-value:", format(p_factor), "\n")
cat("  spline null p-value:", format(p_null), " edf:", format(edf_null), "\n")
cat("  spline signal p-value:", format(p_signal), " edf:", format(edf_signal), "\n")
cat("  matched sweep points:", length(sweep), "\n")
