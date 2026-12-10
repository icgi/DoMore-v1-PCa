#!/usr/bin/env Rscript

SCORE_COLUMNS <- c("DoMore-v1-PCa_10x_score", "DoMore-v1-PCa_40x_score")
GROUP_COLUMN <- "DoMore-v1-PCa_combined_class"
BINARY_MARKERS <- c("surgical_margins", "lni", "svi", "epe")
CLINICAL_TERMS <- c("age_10", "psa_preop_log2", "gleason_grade_group", "epe", "svi",
                    "surgical_margins", "lni")
UNIVARIATE_TERMS <- c(CLINICAL_TERMS, "capra_s_cat", "domore_cat", "domore_cont")
MODELS <- c(setNames(as.list(UNIVARIATE_TERMS), paste0("univariate_", UNIVARIATE_TERMS)),
            list(multivariable = c(CLINICAL_TERMS, "domore_cat")))
WALD_MODELS <- c("multivariable", "univariate_gleason_grade_group", "univariate_domore_cat",
                 "univariate_capra_s_cat")

validate_values <- function(values, valid, name, expected) {
  errors <- !is.na(values) & !valid
  if (any(errors)) {
    stop(sprintf("Column '%s' must contain %s (%d invalid value(s)).",
                 name, expected, sum(errors)), call. = FALSE)
  }
}

as_number <- function(values, name, lower = -Inf, upper = Inf) {
  numbers <- suppressWarnings(as.numeric(values))
  expected <- if (lower == 0 && upper == 1) "scores in [0, 1]" else if (lower == 0) {
    "finite, nonnegative values"
  } else "finite numeric values"
  validate_values(values, is.finite(numbers) & numbers >= lower & numbers <= upper, name, expected)
  numbers
}

as_binary <- function(values, name) {
  codes <- c("0" = 0L, "false" = 0L, "1" = 1L, "true" = 1L)
  numbers <- unname(codes[tolower(values)])
  validate_values(values, !is.na(numbers), name, "0/1 or False/True")
  numbers
}

as_category <- function(values, levels, name, aliases = NULL) {
  keys <- tolower(values)
  labels <- c(setNames(levels, tolower(levels)), aliases)
  mapped <- unname(labels[keys])
  validate_values(values, !is.na(mapped), name, paste(names(labels), collapse = "/"))
  factor(mapped, levels = levels)
}

read_cohort <- function(path) {
  data <- read.csv(path, check.names = FALSE, colClasses = "character", row.names = NULL,
                   na.strings = c("", "NA"), fileEncoding = "UTF-8-BOM", fill = FALSE)
  required <- c("patient_id", "time_to_event", "event", SCORE_COLUMNS, GROUP_COLUMN,
                CLINICAL_TERMS, "capra_s_cat")
  headers <- tolower(names(data))
  occurrences <- vapply(tolower(required), function(name) sum(headers == name), integer(1))
  if (any(occurrences != 1L)) {
    stop("Expected exactly one of each required column: ",
         paste(required[occurrences != 1L], collapse = ", "), call. = FALSE)
  }
  data <- data[, match(tolower(required), headers), drop = FALSE]
  names(data) <- required
  if (nrow(data) == 0L) stop("Input CSV contains no patients.", call. = FALSE)
  ids <- trimws(data$patient_id)
  if (anyNA(ids) || any(!nzchar(ids)) || anyDuplicated(ids)) {
    stop("patient_id must be nonblank and unique, with one row per patient.", call. = FALSE)
  }
  for (name in setdiff(required, "patient_id")) {
    data[[name]] <- trimws(data[[name]])
    data[[name]][data[[name]] %in% c("", "NA")] <- NA_character_
  }
  data$time_to_event <- as_number(data$time_to_event, "time_to_event", lower = 0)
  data$event <- as_binary(data$event, "event")
  for (name in c("age_10", "psa_preop_log2", SCORE_COLUMNS)) {
    data[[name]] <- if (name %in% SCORE_COLUMNS) as_number(data[[name]], name, 0, 1) else {
      as_number(data[[name]], name)
    }
  }
  for (name in BINARY_MARKERS) {
    data[[name]] <- factor(as_binary(data[[name]], name), levels = c(0, 1), labels = c("False", "True"))
  }
  data$gleason_grade_group <- as_category(data$gleason_grade_group, c("2", "1", "3", "4", "5"),
                                         "gleason_grade_group")
  data$capra_s_cat <- as_category(data$capra_s_cat, c("low", "intermediate", "high"), "capra_s_cat")
  data$domore_cat <- as_category(data[[GROUP_COLUMN]], c("Good", "Uncertain", "Poor"), GROUP_COLUMN,
                                 c(agree_good = "Good", disagree = "Uncertain", agree_poor = "Poor"))
  data$domore_cont <- rowMeans(data[, SCORE_COLUMNS, drop = FALSE])
  data
}

fit_model <- function(cohort, terms) {
  formula <- reformulate(terms, response = "survival::Surv(time_to_event, event)")
  columns <- c("time_to_event", "event", terms)
  data <- cohort[complete.cases(cohort[, columns]), columns, drop = FALSE]
  result <- list(formula = formula, n = nrow(data), excluded = nrow(cohort) - nrow(data),
                 events = sum(data$event), status = "ok")
  if (result$events == 0L) {
    result$status <- "No observed events in complete cases"
    return(result)
  }
  for (term in terms) {
    values <- data[[term]]
    if (is.factor(values) && !levels(values)[1L] %in% values) {
      result$status <- paste("Reference level absent in complete cases:", term, levels(values)[1L])
      return(result)
    }
    if (length(unique(values)) < 2L) {
      result$status <- paste("Predictor has no variation in complete cases:", term)
      return(result)
    }
    if (is.factor(values)) {
      data[[term]] <- droplevels(values)
      contrasts(data[[term]]) <- contr.treatment(levels(data[[term]]))
    }
  }
  fit_warnings <- character()
  fit <- tryCatch(withCallingHandlers(
    survival::coxph(formula, data = data, ties = "efron", singular.ok = FALSE, na.action = na.fail),
    warning = function(condition) {
      fit_warnings <<- c(fit_warnings, conditionMessage(condition))
      invokeRestart("muffleWarning")
    }
  ), error = identity)
  if (inherits(fit, "error")) {
    result$status <- paste("Cox fit failed:", conditionMessage(fit))
  } else if (length(fit_warnings)) {
    result$status <- paste("Cox fit warning:", paste(unique(fit_warnings), collapse = "; "))
  } else {
    model_summary <- summary(fit)
    if (!all(is.finite(model_summary$coefficients)) || !all(is.finite(model_summary$conf.int)) ||
        any(model_summary$conf.int[, c("exp(coef)", "lower .95", "upper .95")] <= 0)) {
      result$status <- "Cox fit produced non-finite or degenerate estimates"
    } else {
      result$fit <- fit
      result$summary <- model_summary
    }
  }
  result
}

coefficient_rows <- function(model, result) {
  if (is.null(result$summary)) return(NULL)
  coefficients <- result$summary$coefficients
  intervals <- result$summary$conf.int
  data.frame(model = model, coefficient = rownames(coefficients), log_hr = coefficients[, "coef"],
             se = coefficients[, "se(coef)"], hazard_ratio = intervals[, "exp(coef)"],
             lower_95 = intervals[, "lower .95"], upper_95 = intervals[, "upper .95"],
             z = coefficients[, "z"], p_value = coefficients[, "Pr(>|z|)"], row.names = NULL)
}

wald_row <- function(model, term, result) {
  statistic <- degrees <- p_value <- NA_real_
  status <- result$status
  if (!is.null(result$fit)) {
    indices <- result$fit$assign[[term]]
    beta <- coef(result$fit)[indices]
    covariance <- vcov(result$fit)[indices, indices, drop = FALSE]
    degrees <- length(indices)
    statistic <- tryCatch(drop(crossprod(beta, solve(covariance, beta))), error = function(condition) NA_real_)
    if (is.finite(statistic) && statistic >= 0) {
      p_value <- pchisq(statistic, degrees, lower.tail = FALSE)
    } else {
      statistic <- NA_real_
      status <- "Wald covariance is not invertible or produced an invalid statistic"
    }
  }
  data.frame(model = model, term = term, chi_square = statistic, df = degrees,
             p_value = p_value, status = status)
}

write_results <- function(cohort, output_dir) {
  results <- lapply(MODELS, function(terms) fit_model(cohort, terms))
  model_rows <- lapply(names(results), function(model) {
    result <- results[[model]]
    model_summary <- result$summary
    data.frame(model = model, n = result$n, excluded = result$excluded, events = result$events,
               concordance = if (is.null(model_summary)) NA_real_ else model_summary$concordance[[1L]],
               concordance_se = if (is.null(model_summary)) NA_real_ else model_summary$concordance[[2L]],
               status = result$status)
  })
  coefficients <- Map(coefficient_rows, names(results), results)
  coefficient_header <- data.frame(model = character(), coefficient = character(), log_hr = numeric(),
                                   se = numeric(), hazard_ratio = numeric(), lower_95 = numeric(),
                                   upper_95 = numeric(), z = numeric(), p_value = numeric())
  wald <- lapply(WALD_MODELS, function(model) {
    do.call(rbind, lapply(MODELS[[model]], function(term) wald_row(model, term, results[[model]])))
  })
  write.csv(do.call(rbind, model_rows), file.path(output_dir, "cox_models.csv"), row.names = FALSE, na = "")
  write.csv(do.call(rbind, c(list(coefficient_header), coefficients)), file.path(output_dir, "cox_coefficients.csv"),
            row.names = FALSE, na = "")
  write.csv(do.call(rbind, wald), file.path(output_dir, "cox_wald_tests.csv"), row.names = FALSE, na = "")
  capture.output({
    cat(R.version.string, "\n", "survival ", as.character(packageVersion("survival")), "\n", sep = "")
    for (model in names(results)) {
      result <- results[[model]]
      cat("\n", model, "\n", sep = "")
      print(result$formula, showEnv = FALSE)
      cat(sprintf("n = %d, events = %d, excluded = %d; %s\n", result$n, result$events,
                  result$excluded, result$status))
      if (!is.null(result$summary)) print(result$summary)
    }
  }, file = file.path(output_dir, "cox_summaries.txt"))
  sum(vapply(results, function(result) !is.null(result$fit), logical(1)))
}

main <- function(args) {
  usage <- "Usage: Rscript --vanilla scripts/statistical_analysis/run_clinical_cox_analysis.R INPUT_CSV OUTPUT_DIR"
  if (length(args) == 1L && args %in% c("--help", "-h")) {
    cat(usage, "\n", sep = "")
    return(invisible(NULL))
  }
  if (length(args) != 2L) stop(usage, call. = FALSE)
  if (!requireNamespace("survival", quietly = TRUE)) {
    stop("The R package 'survival' is required. See the README for setup.", call. = FALSE)
  }
  Sys.umask("077")
  cohort <- read_cohort(args[1L])
  output_dir <- args[2L]
  if (file.exists(output_dir) || !dir.create(output_dir, recursive = TRUE, showWarnings = FALSE)) {
    stop("Could not create a new output directory: ", output_dir, call. = FALSE)
  }
  fitted <- write_results(cohort, output_dir)
  cat(sprintf("Wrote Cox analysis to %s (%d/%d models fitted, %d patients).\n",
              output_dir, fitted, length(MODELS), nrow(cohort)))
}

tryCatch(main(commandArgs(trailingOnly = TRUE)), error = function(condition) {
  message("Cox analysis error: ", conditionMessage(condition))
  quit(save = "no", status = 1L)
})