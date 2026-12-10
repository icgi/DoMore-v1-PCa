#!/usr/bin/env Rscript

GROUP_COLUMN <- "DoMore-v1-PCa_combined_class"
RISK_LEVELS <- c("low", "intermediate", "high")
CLASS_LABELS <- c(good = "Good", uncertain = "Uncertain", poor = "Poor",
                  agree_good = "Good", disagree = "Uncertain", agree_poor = "Poor")

read_fields <- function(path, fields) {
  data <- read.csv(path, check.names = FALSE, colClasses = "character", row.names = NULL,
                   fileEncoding = "UTF-8-BOM", fill = FALSE)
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
  invalid <- !is.na(values) & !valid
  if (any(invalid)) {
    stop(sprintf("Column '%s' must contain %s (%d invalid value(s)).",
                 field, expected, sum(invalid)), call. = FALSE)
  }
}

read_cohort <- function(prognosis_path, clinical_path) {
  prognosis <- read_fields(prognosis_path, c("UnitKey", GROUP_COLUMN))
  clinical <- read_fields(clinical_path, c("patient_id", "time_to_event", "event", "capra_s", "capra_s_cat"))
  indices <- match(prognosis$UnitKey, clinical$patient_id)
  if (anyNA(indices)) {
    stop(sprintf("Missing clinical rows for %d of %d prognosis patient(s).",
                 sum(is.na(indices)), nrow(prognosis)), call. = FALSE)
  }
  cohort <- clinical[indices, , drop = FALSE]
  for (field in setdiff(names(cohort), "patient_id")) {
    cohort[[field]][cohort[[field]] %in% c("", "NA")] <- NA_character_
  }
  cohort$combined_class <- unname(CLASS_LABELS[tolower(prognosis[[GROUP_COLUMN]])])
  if (anyNA(cohort$combined_class)) {
    stop("The prognosis report must contain a valid combined class for every patient.", call. = FALSE)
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
  cohort$capra_s_cat <- groups
  cohort$capra_s_updated <- cohort$capra_s + ifelse(cohort$combined_class == "Good", 0L, 3L)
  cohort$capra_s_updated_cat <- cut(cohort$capra_s_updated, breaks = c(0, 4, 8, 16),
                                    labels = RISK_LEVELS, right = FALSE, ordered_result = TRUE)
  cohort
}

compare_scores <- function(cohort, predictor, original, updated, excluded) {
  outcome <- survival::Surv(cohort$time_to_event, cohort$event)
  old_fit <- survival::concordance(outcome ~ original, reverse = TRUE)
  new_fit <- survival::concordance(outcome ~ updated, reverse = TRUE)
  result <- data.frame(predictor = predictor, n = nrow(cohort), excluded = excluded,
                       events = sum(cohort$event), original_c = old_fit$concordance,
                       original_se = sqrt(old_fit$var), updated_c = new_fit$concordance,
                       updated_se = sqrt(new_fit$var), delta_c = new_fit$concordance - old_fit$concordance,
                       paired_p_value = NA_real_, status = "ok")
  if (!is.finite(result$delta_c)) {
    result$status <- "No comparable pairs"
    return(result)
  }
  comparison <- tryCatch(compareC::compareC(cohort$time_to_event, cohort$event, -original, -updated),
                         error = identity, warning = identity)
  if (inherits(comparison, "condition")) {
    result$status <- paste("Paired comparison unavailable:", conditionMessage(comparison))
  } else if (length(comparison$pval) != 1L || !is.finite(comparison$pval)) {
    result$status <- "Paired comparison unavailable (non-finite p-value)"
  } else {
    result$paired_p_value <- comparison$pval
  }
  result
}

main <- function(args) {
  usage <- paste("Usage: Rscript --vanilla scripts/statistical_analysis/run_capra_s_reclassification.R",
                 "PROGNOSIS_CSV CLINICAL_CSV OUTPUT_DIR")
  if (length(args) == 1L && args %in% c("--help", "-h")) {
    cat(usage, "\n", sep = "")
    return(invisible(NULL))
  }
  if (length(args) != 3L) stop(usage, call. = FALSE)
  for (package in c("survival", "compareC")) {
    if (!requireNamespace(package, quietly = TRUE)) {
      stop("The R package '", package, "' is required. See the README for setup.", call. = FALSE)
    }
  }
  Sys.umask("077")
  cohort <- read_cohort(args[1L], args[2L])
  complete <- complete.cases(cohort)
  excluded <- sum(!complete)
  cohort <- cohort[complete, , drop = FALSE]
  if (!nrow(cohort)) stop("No complete patients for the paired CAPRA-S analysis.", call. = FALSE)

  output_dir <- args[3L]
  if (file.exists(output_dir) || !dir.create(output_dir, recursive = TRUE, showWarnings = FALSE)) {
    stop("Could not create a new output directory: ", output_dir, call. = FALSE)
  }
  reclassification <- as.data.frame(table(original_group = cohort$capra_s_cat,
                                          updated_group = cohort$capra_s_updated_cat), responseName = "n")
  comparisons <- rbind(
    compare_scores(cohort, "numeric_score", cohort$capra_s, cohort$capra_s_updated, excluded),
    compare_scores(cohort, "ordinal_group", as.integer(cohort$capra_s_cat),
                   as.integer(cohort$capra_s_updated_cat), excluded)
  )
  scores <- cohort[, c("patient_id", "combined_class", "capra_s", "capra_s_cat",
                       "capra_s_updated", "capra_s_updated_cat")]
  write.csv(scores, file.path(output_dir, "capra_s_patient_scores.csv"), row.names = FALSE)
  write.csv(reclassification, file.path(output_dir, "capra_s_reclassification.csv"), row.names = FALSE)
  write.csv(comparisons, file.path(output_dir, "capra_s_concordance.csv"), row.names = FALSE, na = "")
  cat(sprintf("Wrote CAPRA-S analysis to %s (%d patients, %d excluded for missing fields).\n",
              output_dir, nrow(cohort), excluded))
}

if (sys.nframe() == 0L) {
  tryCatch(main(commandArgs(trailingOnly = TRUE)), error = function(condition) {
    message("CAPRA-S analysis error: ", conditionMessage(condition))
    quit(save = "no", status = 1L)
  })
}

