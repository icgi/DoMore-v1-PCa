#!/usr/bin/env Rscript

# CAPRA-S integration with DoMore-v1-PCa.
# Implements the updated CAPRA-S scoring model and evaluates
# prognostic discrimination, reclassification and predictive improvement.
# Optional threshold sensitivity analysis does not modify the
# predefined scoring model or the primary analysis.
#
# Install dependencies once in R:
# install.packages(c("survival", "compareC", "Hmisc", "boot", "survIDINRI"))
# Run Rscript --vanilla run_capra_s_reclassification.R --help for usage.
#
# Input: one patient per row, follow-up in years,
# event = biochemical recurrence (1) or censoring (0).
# Exact reproduction requires the same analysis population and row order.
# Patient-level inputs and outputs must be handled in accordance with
# applicable data protection and ethical requirements.

GROUP_COLUMN <- "DoMore-v1-PCa_combined_class"
RISK_LEVELS <- c("low", "intermediate", "high")
CLASS_LABELS <- c(good = "Good", uncertain = "Uncertain", poor = "Poor",
                  agree_good = "Good", disagree = "Uncertain", agree_poor = "Poor")
DM_POINTS <- c(Good = 0L, Uncertain = 3L, Poor = 3L)
LOW_THRESHOLD <- 3L
HIGH_THRESHOLD <- 7L
HORIZON_YEARS <- 10
N_BOOT <- 1000L
N_PERT <- 500L
SEED <- 123L
HISTORICAL_ALPHA <- 0.6 
MIN_PER_GROUP <- 15L
PACKAGES <- c("survival", "compareC", "Hmisc", "boot", "survIDINRI")

read_fields <- function(path, fields) {
  data <- read.csv(path, check.names = FALSE, colClasses = "character",
                   row.names = NULL, fileEncoding = "UTF-8-BOM", fill = FALSE)
  headers <- tolower(names(data))
  if (fields[1L] == "patient_id" && !"patient_id" %in% headers) {
    headers[headers == "case_id"] <- "patient_id"
  }
  occurrences <- vapply(tolower(fields), function(name) sum(headers == name), integer(1))
  if (any(occurrences != 1L)) {
    stop("Expected exactly one of each required column: ",
         paste(fields[occurrences != 1L], collapse = ", "), call. = FALSE)
  }
  data <- data[, match(tolower(fields), headers), drop = FALSE]
  names(data) <- fields
  if (nrow(data) == 0L) stop("Input CSV contains no patients: ", path, call. = FALSE)
  data[] <- lapply(data, trimws)
  ids <- data[[1L]]
  if (anyNA(ids) || any(!nzchar(ids)) || anyDuplicated(ids)) {
    stop(fields[1L], " must be nonblank and unique, with one row per patient.", call. = FALSE)
  }
  data
}

validate <- function(values, valid, field, expected) {
  invalid <- !is.na(values) & (is.na(valid) | !valid)
  if (any(invalid)) {
    stop(sprintf("Column '%s' must contain %s (%d invalid value(s)).",
                 field, expected, sum(invalid)), call. = FALSE)
  }
}

# Right-closed intervals: <=3, (3,7], >7; all valid scores are integers 0-15.
risk_group <- function(score, low = LOW_THRESHOLD, high = HIGH_THRESHOLD) {
  cut(score, breaks = c(-Inf, low, high, Inf), labels = RISK_LEVELS,
      right = TRUE, include.lowest = TRUE, ordered_result = TRUE)
}

read_cohort <- function(prognosis_path, clinical_path, label) {
  prognosis <- read_fields(prognosis_path, c("UnitKey", GROUP_COLUMN))
  clinical <- read_fields(clinical_path, c("patient_id", "time_to_event", "event",
                                          "capra_s", "capra_s_cat"))
  indices <- match(prognosis$UnitKey, clinical$patient_id)
  if (anyNA(indices)) {
    stop(sprintf("[%s] Missing clinical rows for %d of %d prognosis patient(s).",
                 label, sum(is.na(indices)), nrow(prognosis)), call. = FALSE)
  }
  # Keep the prognosis CSV row order and use the same rows for both models.
  cohort <- clinical[indices, , drop = FALSE]
  for (field in setdiff(names(cohort), "patient_id")) {
    cohort[[field]][cohort[[field]] %in% c("", "NA")] <- NA_character_
  }
  cohort$combined_class <- unname(CLASS_LABELS[tolower(prognosis[[GROUP_COLUMN]])])
  if (anyNA(cohort$combined_class)) {
    stop("[", label, "] The prognosis report must contain a valid combined class for every patient.",
         call. = FALSE)
  }

  follow_up <- suppressWarnings(as.numeric(cohort$time_to_event))
  validate(cohort$time_to_event, is.finite(follow_up) & follow_up >= 0,
           "time_to_event", "finite, nonnegative years")
  events <- c("0" = 0L, "1" = 1L, "false" = 0L, "true" = 1L)
  event <- unname(events[tolower(cohort$event)])
  validate(cohort$event, !is.na(event), "event", "0/1 or False/True")
  scores <- suppressWarnings(as.numeric(cohort$capra_s))
  validate(cohort$capra_s, is.finite(scores) & scores >= 0 & scores <= 12 & scores == floor(scores),
           "capra_s", "integer scores in [0, 12]")
  groups <- factor(tolower(cohort$capra_s_cat), levels = RISK_LEVELS, ordered = TRUE)
  validate(cohort$capra_s_cat, !is.na(groups), "capra_s_cat", "low/intermediate/high")

  cohort$time_to_event <- follow_up
  cohort$event <- event
  cohort$capra_s <- as.integer(scores)
  # Preserve the supplied original CAPRA-S category, as in the original script.
  cohort$capra_s_cat <- groups
  cohort$capra_s_updated <- cohort$capra_s + unname(DM_POINTS[cohort$combined_class])
  cohort$capra_s_updated_cat <- risk_group(cohort$capra_s_updated)
  cohort$cohort <- label
  complete <- complete.cases(cohort)
  excluded <- sum(!complete)
  cohort <- cohort[complete, , drop = FALSE]
  if (!nrow(cohort)) stop("[", label, "] No complete patients for analysis.", call. = FALSE)
  list(data = cohort, excluded = excluded)
}

capture_result <- function(expr) {
  notes <- character()
  value <- tryCatch(withCallingHandlers(expr, warning = function(w) {
    notes <<- c(notes, paste("Warning:", conditionMessage(w)))
    invokeRestart("muffleWarning")
  }), error = function(e) {
    notes <<- c(notes, paste("Error:", conditionMessage(e)))
    NULL
  })
  list(value = value, notes = unique(notes))
}

status_text <- function(notes) {
  if (length(notes)) paste(unique(notes), collapse = "; ") else "ok"
}

concordance_fit <- function(cohort, score) {
  outcome <- survival::Surv(cohort$time_to_event, cohort$event)
  inverse <- -as.numeric(score)
  survival::concordance(outcome ~ inverse)
}

paired_p <- function(cohort, original, updated) {
  result <- capture_result(compareC::compareC(cohort$time_to_event, cohort$event,
                                               -as.numeric(original), -as.numeric(updated)))
  p <- result$value$pval
  if (length(p) != 1L || !is.finite(p) || p < 0 || p > 1) {
    p <- NA_real_
    result$notes <- c(result$notes, "Paired C-index p-value unavailable")
  }
  list(p = p, notes = result$notes)
}

# Estimate 95% confidence intervals using event-stratified
# percentile bootstrap resampling.
# Use paired resamples for the original score, updated score and their difference.
# Retain Hmisc and survival concordance estimates separately because
# their handling of ties may differ.
bootstrap_c <- function(cohort, original, updated) {
  work <- data.frame(time = cohort$time_to_event, event = cohort$event,
                     old = -as.numeric(original), new = -as.numeric(updated))
  stat <- function(data, indices) {
    d <- data[indices, , drop = FALSE]
    outcome <- survival::Surv(d$time, d$event)
    old <- as.numeric(Hmisc::rcorr.cens(d$old, outcome)[["C Index"]])
    new <- as.numeric(Hmisc::rcorr.cens(d$new, outcome)[["C Index"]])
    c(old, new, new - old)
  }
  set.seed(SEED)
  bt <- boot::boot(work, statistic = stat, R = N_BOOT, strata = work$event)
  intervals <- matrix(NA_real_, nrow = 3L, ncol = 2L)
  notes <- character()
  valid <- colSums(is.finite(bt$t))
  for (i in seq_len(3L)) {
    if (valid[i] < N_BOOT) notes <- c(notes, sprintf("Bootstrap metric %d: %d/%d finite replicates", i, valid[i], N_BOOT))
    if (valid[i] < 2L || !is.finite(bt$t0[i])) next
    values <- bt$t[is.finite(bt$t[, i]), i]
    if (length(unique(values)) == 1L) {
      intervals[i, ] <- rep(values[1L], 2L)
      notes <- c(notes, sprintf("Bootstrap metric %d is degenerate (constant)", i))
    } else {
      ci <- capture_result(boot::boot.ci(bt, conf = 0.95, type = "perc", index = i))
      notes <- c(notes, ci$notes)
      if (!is.null(ci$value$percent)) intervals[i, ] <- ci$value$percent[1L, 4:5]
    }
  }
  if (any(!is.finite(intervals))) notes <- c(notes, "One or more bootstrap intervals unavailable")
  list(est = bt$t0, ci = intervals, valid = valid, notes = notes)
}

compare_scores <- function(cohort, label, predictor, original, updated, excluded) {
  old_fit <- capture_result(concordance_fit(cohort, original))
  new_fit <- capture_result(concordance_fit(cohort, updated))
  scalar <- function(value) if (length(value) == 1L && is.finite(value)) as.numeric(value) else NA_real_
  se <- function(fit) {
    v <- scalar(fit$var)
    if (is.na(v) || v < 0) NA_real_ else sqrt(v)
  }
  old_c <- scalar(old_fit$value$concordance)
  new_c <- scalar(new_fit$value$concordance)
  result <- data.frame(cohort = label, predictor = predictor, n = nrow(cohort),
                       excluded = excluded, events = sum(cohort$event), original_c = old_c,
                       original_se = se(old_fit$value), updated_c = new_c,
                       updated_se = se(new_fit$value), delta_c = new_c - old_c,
                       paired_p_value = NA_real_, original_boot_c = NA_real_,
                       original_lower_95 = NA_real_, original_upper_95 = NA_real_,
                       updated_boot_c = NA_real_, updated_lower_95 = NA_real_,
                       updated_upper_95 = NA_real_, delta_boot_c = NA_real_,
                       delta_lower_95 = NA_real_, delta_upper_95 = NA_real_,
                       bootstrap_valid_original = NA_integer_, bootstrap_valid_updated = NA_integer_,
                       bootstrap_valid_delta = NA_integer_, status = "ok")
  notes <- c(old_fit$notes, new_fit$notes)
  if (!is.finite(result$delta_c)) {
    result$status <- status_text(c(notes, "No finite concordance comparison"))
    return(result)
  }
  comparison <- paired_p(cohort, original, updated)
  result$paired_p_value <- comparison$p
  notes <- c(notes, comparison$notes)
  b <- capture_result(bootstrap_c(cohort, original, updated))
  notes <- c(notes, b$notes)
  if (!is.null(b$value)) {
    v <- b$value
    result$original_boot_c <- v$est[1L]
    result$updated_boot_c <- v$est[2L]
    result$delta_boot_c <- v$est[3L]
    result$original_lower_95 <- v$ci[1L, 1L]
    result$original_upper_95 <- v$ci[1L, 2L]
    result$updated_lower_95 <- v$ci[2L, 1L]
    result$updated_upper_95 <- v$ci[2L, 2L]
    result$delta_lower_95 <- v$ci[3L, 1L]
    result$delta_upper_95 <- v$ci[3L, 2L]
    result$bootstrap_valid_original <- v$valid[1L]
    result$bootstrap_valid_updated <- v$valid[2L]
    result$bootstrap_valid_delta <- v$valid[3L]
    notes <- c(notes, v$notes)
  }
  result$status <- status_text(notes)
  result
}

plot_idi <- function(fit, title, path) {
  grDevices::png(path, width = 1200, height = 1000, res = 144)
  on.exit(grDevices::dev.off(), add = TRUE)
  survIDINRI::IDI.INF.GRAPH(fit)
  graphics::title(main = title, line = 1, cex.main = 1.1, font.main = 2)
}

# Replacement models: old CAPRA-S alone versus updated CAPRA-S alone, each
# fitted with the Cox working model inside IDI.INF. Ordinal predictors are 0/1/2,
# not dummy variables. NRI is category-free for BOTH predictor types.
idi_nri <- function(cohort, label, predictor, original, updated, output_dir) {
  metrics <- c("IDI", "NRI_half_M2", "NRI_full_2xM2", "median_improvement")
  result <- data.frame(cohort = label, predictor = predictor, n = nrow(cohort),
                       horizon_years = HORIZON_YEARS, perturbations = N_PERT,
                       metric = metrics, estimate = NA_real_, lower_95 = NA_real_,
                       upper_95 = NA_real_, p_value = NA_real_,
                       event_component = NA_real_, nonevent_component = NA_real_,
                       status = "ok")
  if (!any(cohort$event == 1L & cohort$time_to_event <= HORIZON_YEARS) ||
      !any(cohort$time_to_event > HORIZON_YEARS)) {
    result$status <- "IDI/NRI unavailable: no observed event by horizon or no subject followed beyond horizon"
    return(result)
  }
  indata <- as.matrix(cohort[, c("time_to_event", "event")])
  set.seed(SEED)
  fitted <- capture_result(survIDINRI::IDI.INF(indata,
                           covs0 = matrix(as.numeric(original), ncol = 1L),
                           covs1 = matrix(as.numeric(updated), ncol = 1L),
                           t0 = HORIZON_YEARS, npert = N_PERT))
  notes <- fitted$notes
  fit <- fitted$value
  if (is.null(fit)) {
    result$status <- status_text(c(notes, "IDI/NRI fit unavailable"))
    return(result)
  }
  raw <- list(fit$m1, fit$m2, fit$m3)
  components <- list(fit$m1.est, fit$m2.est, fit$m3.est)
  for (i in seq_len(3L)) {
    row <- c(1L, 2L, 4L)[i]
    if (length(raw[[i]]) == 4L) {
      result[row, c("estimate", "lower_95", "upper_95", "p_value")] <- as.list(as.numeric(raw[[i]]))
    } else notes <- c(notes, paste("Unexpected IDI.INF output for metric", i))
    if (length(components[[i]]) == 3L) {
      result[row, c("event_component", "nonevent_component")] <- as.list(as.numeric(components[[i]][2:3]))
    }
  }
  # M2 is one-half of the conventional continuous NRI. Scale estimate and CI
  # together, not its p-value. Preserve the raw M2 for exact comparison.
  scaled <- c("estimate", "lower_95", "upper_95")
  result[3L, scaled] <- 2 * result[2L, scaled]
  result$p_value[3L] <- result$p_value[2L]
  if (any(!is.finite(result$estimate)) || any(!is.finite(result$p_value)) ||
      any(!is.finite(result$lower_95)) || any(!is.finite(result$upper_95))) {
    notes <- c(notes, "One or more IDI/NRI estimates, confidence intervals or p-values unavailable")
  }
  # path <- file.path(output_dir, paste0("IDI_NRI_", label, "_", predictor, ".png"))
  # plotted <- capture_result(plot_idi(fit, paste("IDI/NRI -", predictor, "-", label), path))
  # notes <- c(notes, plotted$notes)
  result$status <- status_text(notes)
  result
}

# Optional exploratory threshold selection.
# Point assignments are fixed at 0/3/3.
# Candidate thresholds are evaluated subject to minimum group sizes
# and intermediate-risk redistribution constraints.
# Eligible combinations are ranked by paired comparison p-value,
# categorical C-index and change in C-index.
# Outcome-informed threshold selection requires independent validation.
threshold_audit <- function(cohort) {
  original <- as.integer(cohort$capra_s_cat) - 1L
  c_old <- concordance_fit(cohort, original)$concordance
  rows <- list()
  for (low in 2:5) {
    for (high in 5:9) {
      if (high <= low) next
      groups <- risk_group(cohort$capra_s_updated, low, high)
      sizes <- as.integer(table(groups))
      int_sizes <- as.integer(table(groups[cohort$capra_s_cat == "intermediate"]))
      eligible <- all(sizes >= MIN_PER_GROUP) && all(int_sizes > 0L)
      c_new <- p <- NA_real_
      notes <- character()
      if (eligible) {
        updated <- as.integer(groups) - 1L
        fit <- capture_result(concordance_fit(cohort, updated))
        if (length(fit$value$concordance) == 1L) c_new <- fit$value$concordance
        cmp <- paired_p(cohort, original, updated)
        p <- cmp$p
        notes <- c(fit$notes, cmp$notes)
      }
      rows[[length(rows) + 1L]] <- data.frame(low_thresh = low, high_thresh = high,
        n_low = sizes[1L], n_intermediate = sizes[2L], n_high = sizes[3L],
        old_intermediate_to_low = int_sizes[1L], old_intermediate_to_intermediate = int_sizes[2L],
        old_intermediate_to_high = int_sizes[3L], eligible_groups = eligible,
        c_old_cat = c_old, c_new_cat = c_new, delta_c_cat = c_new - c_old,
        p_cat = p, passes_historical_filter = eligible && is.finite(p) && p < HISTORICAL_ALPHA,
        published_thresholds = low == LOW_THRESHOLD && high == HIGH_THRESHOLD,
        historical_selected = FALSE, historical_rank = NA_integer_, status = status_text(notes))
    }
  }
  out <- do.call(rbind, rows)
  eligible <- which(out$passes_historical_filter)
  if (length(eligible)) {
    ranked <- eligible[order(out$p_cat[eligible], -out$c_new_cat[eligible], -out$delta_c_cat[eligible])]
    out$historical_rank[ranked] <- seq_along(ranked)
    out$historical_selected[ranked[1L]] <- TRUE
  }
  out[order(is.na(out$historical_rank), out$historical_rank, out$low_thresh, out$high_thresh), , drop = FALSE]
}

analyse_cohort <- function(cohort, label, excluded, output_dir) {
  message("Analysing ", label, " (", nrow(cohort), " patients)")
  table_counts <- as.data.frame(table(original_group = cohort$capra_s_cat,
                                      updated_group = cohort$capra_s_updated_cat), responseName = "n")
  table_counts <- cbind(cohort = label, table_counts)
  changed <- sum(as.character(cohort$capra_s_cat) != as.character(cohort$capra_s_updated_cat))
  summary <- data.frame(cohort = label, input_prognosis_patients = nrow(cohort) + excluded,
                        n = nrow(cohort), excluded = excluded, events = sum(cohort$event),
                        reclassified = changed, reclassified_percent = 100 * changed / nrow(cohort))
  old_cat <- as.integer(cohort$capra_s_cat) - 1L
  new_cat <- as.integer(cohort$capra_s_updated_cat) - 1L
  concordance <- rbind(
    compare_scores(cohort, label, "numeric_score", cohort$capra_s, cohort$capra_s_updated, excluded),
    compare_scores(cohort, label, "ordinal_group", old_cat, new_cat, excluded))
  idi <- rbind(
    idi_nri(cohort, label, "continuous", cohort$capra_s, cohort$capra_s_updated, output_dir),
    idi_nri(cohort, label, "categorical", old_cat, new_cat, output_dir))
  list(summary = summary, reclassification = table_counts, concordance = concordance, idi = idi)
}

usage <- function() {
  paste(
    "Usage:",
    "  Rscript --vanilla run_capra_s_reclassification.R [OPTIONS] PROGNOSIS_CSV CLINICAL_CSV OUTPUT_DIR",
    "  Rscript --vanilla run_capra_s_reclassification.R [OPTIONS] LABEL1 PROGNOSIS1 CLINICAL1 LABEL2 PROGNOSIS2 CLINICAL2 OUTPUT_DIR",
    "  More labelled cohort triples may be supplied before OUTPUT_DIR.",
    "Options:",
    "  --audit-thresholds       Export historical pooled threshold search; never refit the published model.",
    "  --write-patient-scores   Opt in to private, patient-level score export.",
    "  --help                   Show this message.",
    "The output directory must not already exist. Time-to-event must be in years.",
    "Cohort labels may contain letters, numbers, underscores and hyphens; 'combined' is reserved.",
    "Supply cohorts in their original order to reproduce seeded resampling.",
    sep = "\n")
}

main <- function(args) {
  if (length(args) == 1L && args %in% c("--help", "-h")) {
    cat(usage(), "\n", sep = "")
    return(invisible(NULL))
  }
  audit <- "--audit-thresholds" %in% args
  patient_scores <- "--write-patient-scores" %in% args
  args <- args[!args %in% c("--audit-thresholds", "--write-patient-scores")]
  if (any(startsWith(args, "--")) || !(length(args) == 3L ||
      (length(args) >= 7L && (length(args) - 1L) %% 3L == 0L))) {
    stop(usage(), call. = FALSE)
  }
  if (length(args) == 3L) {
    specs <- matrix(c("cohort", args[1:2]), nrow = 1L)
  } else {
    specs <- matrix(head(args, -1L), ncol = 3L, byrow = TRUE)
  }
  labels <- specs[, 1L]
  if (any(!grepl("^[A-Za-z0-9][A-Za-z0-9_-]*$", labels)) ||
      any(tolower(labels) == "combined") || anyDuplicated(tolower(labels))) {
    stop("Cohort labels must be unique, filename-safe and not 'combined'.", call. = FALSE)
  }
  for (package in PACKAGES) {
    if (!requireNamespace(package, quietly = TRUE)) {
      stop("The R package '", package, "' is required. See the installation instructions at the top of this script.", call. = FALSE)
    }
  }
  Sys.umask("077")
  output_dir <- tail(args, 1L)
  if (file.exists(output_dir)) stop("Output directory already exists: ", output_dir, call. = FALSE)
  inputs <- lapply(seq_len(nrow(specs)), function(i) read_cohort(specs[i, 2L], specs[i, 3L], labels[i]))
  names(inputs) <- labels
  pooled <- do.call(rbind, lapply(inputs, function(x) x$data))
  excluded <- sum(vapply(inputs, function(x) x$excluded, integer(1)))
  if (anyDuplicated(pooled$patient_id)) {
    stop("Patient IDs overlap across cohorts. Resolve overlap or use cohort-unique IDs before pooling.", call. = FALSE)
  }
  if (!dir.create(output_dir, recursive = TRUE, showWarnings = FALSE)) {
    stop("Could not create a new output directory: ", output_dir, call. = FALSE)
  }
  # Report pooled results followed by individual cohort results.
  analysis_inputs <- inputs
  if (length(inputs) > 1L) analysis_inputs <- c(list(combined = list(data = pooled, excluded = excluded)), inputs)
  results <- lapply(names(analysis_inputs), function(label) {
    item <- analysis_inputs[[label]]
    analyse_cohort(item$data, label, item$excluded, output_dir)
  })
  write_result <- function(key, name) {
    result <- do.call(rbind, lapply(results, function(x) x[[key]]))
    write.csv(result, file.path(output_dir, name), row.names = FALSE, na = "")
    if ("status" %in% names(result) && any(result$status != "ok")) {
      message("Review non-ok status entries in ", name, ".")
    }
  }
  write_result("summary", "capra_s_cohort_summary.csv")
  write_result("reclassification", "capra_s_reclassification.csv")
  write_result("concordance", "capra_s_concordance.csv")
  write_result("idi", "capra_s_idi_nri.csv")
  if (audit) {
    grid <- threshold_audit(pooled)
    write.csv(grid, file.path(output_dir, "capra_s_historical_threshold_search.csv"), row.names = FALSE, na = "")
    if (!any(grid$historical_selected)) {
      message("Historical audit: no threshold pair passed the original selection rules.")
    } else if (!any(grid$historical_selected & grid$published_thresholds)) {
      message("Historical audit: selected thresholds differ from published 3/7. Main results remain fixed at 3/7.")
    } else message("Historical audit: selected thresholds match published 3/7.")
  }
  if (patient_scores) {
    scores <- pooled[, c("cohort", "patient_id", "combined_class", "capra_s", "capra_s_cat",
                         "capra_s_updated", "capra_s_updated_cat")]
    write.csv(scores, file.path(output_dir, "capra_s_patient_scores.csv"), row.names = FALSE)
    message("Patient-level scores are private; do not commit or publish this file.")
  }
  settings <- data.frame(setting = c("good_points", "uncertain_points", "poor_points", "low_max",
    "intermediate_max", "horizon_years", "bootstrap_replicates", "perturbations", "seed",
    "historical_audit", "historical_p_filter", "historical_min_group_size"),
    value = c(unname(DM_POINTS), LOW_THRESHOLD, HIGH_THRESHOLD, HORIZON_YEARS, N_BOOT,
              N_PERT, SEED, audit, HISTORICAL_ALPHA, MIN_PER_GROUP))
  write.csv(settings, file.path(output_dir, "capra_s_analysis_settings.csv"), row.names = FALSE)
  writeLines(c(capture.output(sessionInfo()), "", "Analysis package versions:",
    vapply(PACKAGES, function(p) paste(p, as.character(utils::packageVersion(p))), character(1))),
    file.path(output_dir, "session_info.txt"))
  cat(sprintf("Wrote CAPRA-S analysis to %s (%d patients, %d excluded for missing fields).\n",
              output_dir, nrow(pooled), excluded))
  invisible(NULL)
}

if (sys.nframe() == 0L) {
  tryCatch(main(commandArgs(trailingOnly = TRUE)), error = function(condition) {
    message("CAPRA-S analysis error: ", conditionMessage(condition))
    quit(save = "no", status = 1L)
  })
}
