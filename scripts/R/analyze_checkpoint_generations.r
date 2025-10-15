library(plotrix)

WITH_MASKING <- FALSE
TRAINED_SEPARATELY <- TRUE

RUNDATE <- if (WITH_MASKING) '2025-07-03' else '2025-07-10'
BASEDIR <- sprintf('%s/github/llm-tandem', Sys.getenv('HOME'))
DATADIR <- sprintf('%s/data/eval/%s', BASEDIR, RUNDATE)

plot_subdir <- ifelse(WITH_MASKING,
                 if (TRAINED_SEPARATELY) "with-masking_trained-separately" else "with-masking_trained-jointly",
                 if (TRAINED_SEPARATELY) "no-masking_trained-separately"   else "no-masking_trained-jointly"
)
PLOTDIR <- sprintf('%s/plots/%s', BASEDIR, plot_subdir)

LANGS <- c("bg", "de", "en", "fr", "sr")
FANCY_LANGS = c(
  bg = "Bulgarian",
  de = "German",
  fr = "French",
  en = "English",
  sr = "Serbian"
)

FANCY_METRIC_NAMES = c(
  frac_correct = "Accuracy",
  frac_guillemets = "Pr(<<>>)",
  num_tokens = "Num tokens",
  num_letter_chars = "Num letter chars",
  lang_prob_en = "Pr(en)"
)

SAVE_PLOTS <- FALSE

# Assign a colorblind-safe color to each language
LANG_COLORS <- c(
    bg = "#E69F00",
    de = "#56B4E9",
    fr = "#009E73",
    en = "#555555",
    sr = "#D55E00"
)


##############################################################################
# Helper functions
##############################################################################

# Plot matrix for ordered lang pairs (n x n), where the first lang is always the tuned one
plot_ordered_langpair_matrix_for_langprobs <- function(means_group, train_type, prob_prefix = "lang_prob_") {
    # Get all langs
    langs <- c('en', 'de', 'fr', 'bg', 'sr')
    n <- length(langs)

    if (SAVE_PLOTS) pdf(sprintf("%s/langprob_matrix.pdf", PLOTDIR), width = n*1.5, height = n*1.1)

    oldpar <- par(no.readonly = TRUE)
    on.exit({
        par(oldpar)
        if (SAVE_PLOTS && dev.cur() > 1) dev.off()
    })
    
    par(mfrow = c(n, n), oma=c(2,2.3,2,0), mar=c(1,1,1,1))
    
    for (i in seq_len(n)) {
        # Rows: tuned language (lang1)
        tuned_lang <- langs[i]
        
        for (j in seq_len(n)) {
            # Columns: second language (lang2)
            second_lang <- langs[j]

            # Skip diagonal
            if (i == j) {
              plot.new()
              # box()
              # text(0.5, 0.5, tuned_lang, col = LANG_COLORS[tuned_lang], font = 2, cex = 1.5)
              if (i == 1) mtext(paste(second_lang, "junior"), side=3, line=1, cex=1, font=2, col=LANG_COLORS[second_lang])
              if (j == 1) mtext(paste(tuned_lang, "senior"), side=2, line=2, cex=1, font=2, col=LANG_COLORS[tuned_lang])
              if (i == n) mtext("Gradient updates", side=1, line=1.5, cex=0.7)
              if (i == 1) legend("center", legend=sprintf("Pr(%s)", langs), inset=c(0, -0.1), lty=1, lwd=2, pch=19, bty="n", col=LANG_COLORS[langs])
              next
            }
            
            # Create ordered pair key (not sorted)
            pair <- paste(sort(c(tuned_lang, second_lang)), collapse = "-")
            
            # Check if we have data for this pair
            if (!pair %in% names(means_group) || 
                !tuned_lang %in% names(means_group[[pair]])) {
                plot.new(); box(); text(0.5, 0.5, "(none)")
                next
            }
            
            # Get the data for the tuned language
            tbl <- means_group[[pair]][[tuned_lang]]
            if (is.null(tbl)) {
                plot.new(); box(); text(0.5, 0.5, "(no data)")
                next
            }
            
            # Set up plot
            plot(NULL, xlim = c(0, 90), ylim = c(0, 1), mgp = c(3, 0.5, 0),
                 xlab = "", ylab = "", main = "")

            if (i == 1) mtext(paste(second_lang, "junior"), side=3, line=1, cex=1, font=2, col=LANG_COLORS[second_lang])
            if (j == 1) mtext(paste(tuned_lang, "senior"), side=2, line=2, cex=1, font=2, col=LANG_COLORS[tuned_lang])
            if (i == n) mtext("Gradient updates", side=1, line=1.5, cex=0.7)
            
            # Extract data
            x <- tbl$checkpoint
            y_tuned   <- tbl[[paste0(prob_prefix, tuned_lang)]]
            y_second  <- tbl[[paste0(prob_prefix, second_lang)]]
            se_tuned  <- tbl[[paste0("SE_", paste0(prob_prefix, tuned_lang))]]
            se_second <- tbl[[paste0("SE_", paste0(prob_prefix, second_lang))]]

            # Plot lines using language-specific colors
            lines(x, y_tuned, col = LANG_COLORS[tuned_lang], lwd = 2)
            points(x, y_tuned, col = LANG_COLORS[tuned_lang], pch = 19)
            dispersion(x, y_tuned, 2 * se_tuned, col = LANG_COLORS[tuned_lang], arrow.cap=0, arrow.gap=0)
            
            lines(x, y_second, col = LANG_COLORS[second_lang], lwd = 2)
            points(x, y_second, col = LANG_COLORS[second_lang], pch = 19)
            dispersion(x, y_second, 2 * se_second, col = LANG_COLORS[second_lang], arrow.cap=0, arrow.gap=0)

            # Add English line if "en" isn't in the pair
            if (!"en" %in% c(tuned_lang, second_lang) && paste0(prob_prefix, "en") %in% names(tbl)) {
                # Use the English color from LANG_COLORS but with high transparency
                col_en <- adjustcolor(LANG_COLORS["en"], alpha.f = 0.5)
                # col_en <- LANG_COLORS["en"]
                y_en <- tbl[[paste0(prob_prefix, "en")]]
                se_en <- tbl[[paste0("SE_", paste0(prob_prefix, "en"))]]
                lines(x, y_en, col = col_en, lwd = 1, lty = 1)
                points(x, y_en, col = col_en, pch = 19, cex=0.5)
                dispersion(x, y_en, 2 * se_en, col = col_en, arrow.cap=0, arrow.gap=0)
            }
        }
    }
}

# More flexible version of plot_ordered_langpair_matrix that can plot any metric
plot_ordered_langpair_matrix_for_metric <- function(means_group, metric_name, 
                                                    title = NULL,
                                                    ylim = NULL,
                                                    colors = LANG_COLORS) {
    # Get all langs
    langs <- c('en', 'de', 'fr', 'bg', 'sr')
    n <- length(langs)

    if (SAVE_PLOTS) pdf(sprintf("%s/metric_matrix_%s.pdf", PLOTDIR, metric_name), width = n*1.5, height = n*1.1)
    
    oldpar <- par(no.readonly = TRUE)
    on.exit({
        par(oldpar)
        if (SAVE_PLOTS && dev.cur() > 1) dev.off()
    })

    par(mfrow = c(n, n), oma=c(2,2.3,2,0), mar=c(1,1,1,1))
    
    for (i in seq_len(n)) {
        # Rows: tuned language (lang1)
        tuned_lang <- langs[i]
        
        for (j in seq_len(n)) {
            # Columns: second language (lang2)
            second_lang <- langs[j]
            
            # Skip diagonal
            if (i == j) {
                plot.new()
                # box()
                # text(0.5, 0.5, tuned_lang, col = colors[tuned_lang], font = 2, cex = 1.5)
                if (i == 1) mtext(paste(second_lang, "junior"), side=3, line=1, cex=1, font=2, col=LANG_COLORS[second_lang])
                if (j == 1) mtext(paste(tuned_lang, "senior"), side=2, line=2, cex=1, font=2, col=LANG_COLORS[tuned_lang])
                if (i == n) mtext("Gradient updates", side=1, line=1.5, cex=0.7)
                par(lend = "butt")
                if (i == 1) legend("center", legend=c('Senior accuracy\n(with 95% CIs)', 'Junior accuracy\n(95% CI)'),
                                   y.intersp=2, lty=1, lwd=c(2,10), pch=c(19,NA), bty="n", col=c('black', '#c0c0c060'))
              next
            }
            
            # Create ordered pair key (not sorted)
            pair <- paste(sort(c(tuned_lang, second_lang)), collapse = "-")
            
            # Check if we have data for this pair
            if (!pair %in% names(means_group) || 
                !tuned_lang %in% names(means_group[[pair]])) {
                plot.new(); box(); text(0.5, 0.5, "(none)")
                next
            }
            
            # Get the data for the tuned language
            tbl <- means_group[[pair]][[tuned_lang]]
            if (is.null(tbl)) {
                plot.new(); box(); text(0.5, 0.5, "(no data)")
                next
            }
            
            # Check if the metric exists in the data
            if (!metric_name %in% names(tbl)) {
                plot.new(); box(); text(0.5, 0.5, paste0("(no ", metric_name, ")"))
                next
            }

            # Set default title if none provided
            plot_title <- ifelse(is.null(title), paste(tuned_lang, "->", second_lang), title)
            
            # Determine y-axis limits if not provided
            y_range <- if (is.null(ylim)) {
                range(tbl[[metric_name]], na.rm = TRUE)
                # Add a small margin to make the plot look better
                y_margin <- diff(range(tbl[[metric_name]], na.rm = TRUE)) * 0.05
                c(min(tbl[[metric_name]], na.rm = TRUE) - y_margin, 
                  max(tbl[[metric_name]], na.rm = TRUE) + y_margin)
            } else {
                ylim
            }
            
            # Set up plot
            plot(NULL, xlim = c(0, 90), ylim = y_range, mgp = c(3, 0.5, 0),
                 xlab = "", ylab = "", main = "")

            if (i == 1) mtext(paste(second_lang, "junior"), side=3, line=1, cex=1, font=2, col=LANG_COLORS[second_lang])
            if (j == 1) mtext(paste(tuned_lang, "senior"), side=2, line=2, cex=1, font=2, col=LANG_COLORS[tuned_lang])
            if (i == n) mtext("Gradient updates", side=1, line=1.5, cex=0.7)
            
            # Extract data
            x <- tbl$checkpoint
            y <- tbl[[metric_name]]
            se <- tbl[[paste0("SE_", metric_name)]]

            # The value achieved by the other model before training
            baseline <- means_group[[pair]][[second_lang]][[metric_name]][1]
            se_baseline <- means_group[[pair]][[second_lang]][[paste0("SE_", metric_name)]][1]
            baseline_color <- adjustcolor(colors[second_lang], alpha.f = 0.2)

            # abline(h = baseline, lty = 2, lwd = 1.5, col=colors[second_lang])
            dispersion(c(min(x)-10, max(x)+10), c(baseline, baseline), 2 * se_baseline,
                       fill = baseline_color, type = "l", arrow.cap=0, arrow.gap=0)

            # Plot line using tuned language color
            lines(x, y, col = colors[tuned_lang], lwd = 2)
            points(x, y, col = colors[tuned_lang], pch = 19)
            dispersion(x, y, 2 * se, col = colors[tuned_lang], arrow.cap=0, arrow.gap=0)            
        }
    }
}

# Helper function to normalize language codes (sr_lat -> sr)
normalize_lang <- function(lang) {
    if (lang == "sr_lat") "sr" else lang
}

# Helper to parse file info
parse_file_info <- function(f) {
    # Example: features_nll-de-fr-trainAB_modelA_checkpoint050
    ######### TODO: handle cyrillic later on
    m <- regexec("features_nll-(bg|de|en|fr|sr_lat|neuralmagic)-(bg|de|en|fr|sr_lat)-(trainAB|trainA)(.*)_model([AB])_checkpoint([0-9]+)\\.tsv$", basename(f))
    parts <- regmatches(basename(f), m)[[1]]
    if (length(parts) == 7) {
        # Normalize language codes: sr_lat -> sr
        lang1 <- normalize_lang(parts[2])
        lang2 <- normalize_lang(parts[3])
        
        list(
            lang1 = lang1,
            lang2 = lang2,
            train_type = parts[4],
            extra_model_spec = parts[5],  # "-cyrillic" or "-CONFUSING_MULTIPLICATION" etc.
            model = parts[6],
            checkpoint = as.numeric(parts[7])
        )
    } else {
        m <- regexec("features_baseline-(bg|de|en|fr|sr_lat|neuralmagic)\\.tsv$", basename(f))
        parts <- regmatches(basename(f), m)[[1]]
        if (length(parts) == 2) {
            # Normalize language code for baseline too
            lang1 <- normalize_lang(parts[2])
            
            list(
                lang1 = lang1,
                lang2 = NULL,
                train_type = "baseline",
                extra_model_spec = "",
                model = NULL,
                checkpoint = 0
            )
        } else {
            # warning(sprintf("Could not parse file info for %s", f))
            NULL
        }
    }
}

# Helper to create a unique model name from the info list
get_model_name_from_info <- function(info) {
    # Reconstructs the core part of the filename that identifies the model run
    paste0("nll-", info$lang1, "-", info$lang2, "-", info$train_type, info$extra_model_spec, "_model", info$model)
}

# Augment data: for every model run, add its corresponding baseline as checkpoint 0
add_baselines_as_checkpoint0 <- function(all_tables) {
    baselines <- Filter(function(x) x$info$train_type == "baseline", all_tables)
    training_tables <- Filter(function(x) x$info$train_type != "baseline", all_tables)
    
    # Create a lookup map for baselines by their primary language
    baselines_by_lang <- list()
    for (b in baselines) {
        baselines_by_lang[[b$info$lang1]] <- b
    }
    
    # Define what makes a model run unique (ignoring the checkpoint number)
    get_run_signature <- function(info) {
        paste(info$lang1, info$lang2, info$train_type, info$extra_model_spec, info$model, sep = "|")
    }
    
    run_signatures <- sapply(training_tables, function(x) get_run_signature(x$info))
    unique_run_indices <- which(!duplicated(run_signatures))
    
    new_baseline_entries <- list()
    # For each unique training run, create a new checkpoint 0 entry from the baseline
    for (i in unique_run_indices) {
        model_table <- training_tables[[i]]
        model_info <- model_table$info
        
        # Find the corresponding baseline
        trained_lang <- if (model_info$model == "A") model_info$lang1 else model_info$lang2
        baseline_table <- baselines_by_lang[[trained_lang]]
        
        if (!is.null(baseline_table)) {
            # Create a new entry that is a copy of the baseline's data
            new_entry <- baseline_table
            # Overwrite info to match the model run, but set checkpoint to 0
            new_entry$info <- model_info
            new_entry$info$checkpoint <- 0
            
            new_baseline_entries <- c(new_baseline_entries, list(new_entry))
        }
    }
    
    # Return the training tables plus the new baseline entries (as checkpoint 0)
    c(new_baseline_entries, training_tables)
}

load_raw_tables <- function(checkpoint_files) {
    all_tables_raw <- lapply(checkpoint_files, function(f) {
        info <- parse_file_info(f)
        if (is.null(info)) return(NULL)
        
        df <- read.table(f, sep = "\t", header = TRUE, stringsAsFactors = FALSE, check.names = FALSE)
        
        # Postprocess: convert is_correct and has_guillemets to integer columns
        for (colname in c("is_correct", "has_guillemets")) {
            if (colname %in% names(df)) {
                df[[colname]] <- as.integer(as.logical(df[[colname]]) )
            }
        }
        list(info = info, df = df, file = f)
    })
    all_tables_raw <- Filter(Negate(is.null), all_tables_raw)
    all_tables_raw <- add_baselines_as_checkpoint0(all_tables_raw)
    all_tables_raw
}

# For each group, pair, lang: aggregate means and SEMs per checkpoint
aggregate_means <- function(group) {
    lapply(group, function(lang_tables) {
        lapply(lang_tables, function(checkpoint_tables) {
            checkpoints <- names(checkpoint_tables)
            do.call(rbind, lapply(checkpoints, function(ckpt) {
                df <- checkpoint_tables[[ckpt]]
                
                # Calculate means
                means <- sapply(df, function(col) mean(col, na.rm = TRUE))
                
                # Calculate SEMs (standard error of the mean)
                sems <- sapply(df, function(col) {
                    # Skip non-numeric columns
                    if (!is.numeric(col)) return(NA)
                    # Calculate SEM = sd/sqrt(n)
                    sd_val <- sd(col, na.rm = TRUE)
                    n <- sum(!is.na(col))
                    ifelse(n > 0, sd_val / sqrt(n), NA)
                })
                
                # Create result dataframe with means and SEMs
                result <- data.frame(
                    checkpoint = as.numeric(ckpt),
                    t(means),
                    check.names = FALSE
                )
                
                # Add SEM columns with prefix "SE_"
                sem_cols <- as.data.frame(t(sems), check.names = FALSE)
                colnames(sem_cols) <- paste0("SE_", colnames(sem_cols))
                
                # Return combined dataframe with both means and SEMs
                cbind(result, sem_cols)
            }))
        })
    })
}

# Split into "separately tuned" and "jointly tuned"
split_tables_by_training_method <- function(all_tables) {
    separately_tuned <- list()
    jointly_tuned <- list()
    
    for (tbl in all_tables) {
        info <- tbl$info
        if (is.null(info)) next
        # Unordered lang pair key
        checkpoint <- info$checkpoint
        # For now, skip Cyrillic
        if (startsWith(info$extra_model_spec, "-cyrillic")) {
            next
        }
        if (info$train_type == "trainA") {
            pair <- paste(sort(c(info$lang1, info$lang2)), collapse = "-")
            trained_lang <- info$lang1
            if (is.null(separately_tuned[[pair]])) separately_tuned[[pair]] <- list()
            if (is.null(separately_tuned[[pair]][[trained_lang]])) separately_tuned[[pair]][[trained_lang]] <- list()
            separately_tuned[[pair]][[trained_lang]][[as.character(checkpoint)]] <- tbl$df
        } else if (info$train_type == "trainAB") {
            pair <- paste(sort(c(info$lang1, info$lang2)), collapse = "-")
            trained_lang <- if (info$model == "A") info$lang1 else info$lang2
            if (is.null(jointly_tuned[[pair]])) jointly_tuned[[pair]] <- list()
            if (is.null(jointly_tuned[[pair]][[trained_lang]])) jointly_tuned[[pair]][[trained_lang]] <- list()
            jointly_tuned[[pair]][[trained_lang]][[as.character(checkpoint)]] <- tbl$df
        } else {
            stop(sprintf("Unknown train_type '%s' in file %s", info$train_type, basename(tbl$info)))
        }
    }
    list(
        separately_tuned = separately_tuned,
        jointly_tuned = jointly_tuned
    )
}

# Pool all lang_prob_* rows across all pairs/langs
# `means` group is `separately_means` or `jointly_means`
get_langprob_matrix <- function(means_group) {
    langprob_rows <- list()
    run_ids <- character()
    checkpoints <- numeric()
    for (pair in names(means_group)) {
        for (lang in names(means_group[[pair]])) {
            df <- means_group[[pair]][[lang]]
            # Drop runs that involve "en".
            # if (is.null(df) || grepl("en", pair)) next
            # Select lang_prob_* columns
            langprob_cols <- grep("^lang_prob_", colnames(df), value = TRUE)
            mat <- as.matrix(df[, langprob_cols, drop = FALSE])
            # Store run id and checkpoint for each row
            nrows <- nrow(mat)
            run_ids <- c(run_ids, rep(paste(pair, lang, sep = "_"), nrows))
            checkpoints <- c(checkpoints, df$checkpoint)
            langprob_rows <- c(langprob_rows, split(mat, seq(nrows)))
        }
    }
    # Combine into a matrix
    langprob_matrix <- do.call(rbind, langprob_rows)
    # Assign column names for the lang_prob_* columns
    colnames(langprob_matrix) <- sub("lang_prob_(.*)$", "\\1", langprob_cols)
    # Drop "UNK" column if present
    if ("UNK" %in% colnames(langprob_matrix)) {
        langprob_matrix <- langprob_matrix[, setdiff(colnames(langprob_matrix), "UNK"), drop = FALSE]
    }
    # Add a column for other langs
    langprob_matrix <- cbind(langprob_matrix, other = 1 - rowSums(langprob_matrix))
    rownames(langprob_matrix) <- NULL
    # $matrix: rows = all checkpoints, cols = lang_prob_*
    # $run_ids: run identifier for each row
    # $checkpoints: checkpoint number for each row
    list(matrix = langprob_matrix, run_ids = run_ids, checkpoints = checkpoints)
}

# `pooled` is the result of `get_langprob_matrix`
# Method can be "mds" or "tsne"
compute_2d_embedding <- function(pooled) {
    # Add dummy points that represent one-hot distributions for each language
    n_lang <- length(LANGS)
    onehot <- list(
        matrix = cbind(diag(1, n_lang, n_lang), other = rep(0, n_lang)),
        run_ids = colnames(pooled$matrix),
        checkpoints = rep(-1, n_lang)
    )
    
    # Build the full matrix
    all_points <- rbind(onehot$matrix, pooled$matrix)

    k <- ncol(pooled$matrix)  # NB: has one extra coordinate for "other"
    theta <- seq(0, 2*pi, length.out = k + 1)[-k - 1]
    simplex_coords <- cbind(cos(theta), sin(theta))
    # Function to project a probability vector to 2D
    project_simplex <- function(p) p %*% simplex_coords

    # `conf` for "configuration"
    conf <- project_simplex(all_points)
    
    conf_onehot  <- conf[1:n_lang,]
    conf_runs    <- conf[(n_lang+1):nrow(conf),]

    rownames(conf_onehot) <- LANGS

    # Assign colors by language suffix
    unique_runs <- unique(pooled$run_ids)
    # Extract both language parts from run_id
    run_langs <- t(sapply(pooled$run_ids, function(r) strsplit(r, "-")[[1]]))
    run_langs <- if (is.matrix(run_langs)) run_langs else matrix(run_langs, ncol=2, byrow=TRUE)
    run_langs <- apply(run_langs, 1, function(x) {
        # x[2] may contain _a or _b
        parts <- strsplit(x[2], "_")[[1]]
        c(x[1], parts[1], parts[2])
    })
    run_langs <- t(run_langs)
    # run_langs[,1]: first lang, run_langs[,2]: second lang, run_langs[,3]: which model
    
    # Determine the other language for each run (the one not being tuned)
    other_lang <- sapply(1:nrow(run_langs), function(i) {
        ifelse(run_langs[i,3] == run_langs[i,1], run_langs[i,2], run_langs[i,1])
    })
    
    list(
        conf_onehot = conf_onehot,
        conf_runs = conf_runs,
        tuned_lang = run_langs[,3],
        other_lang = other_lang,
        checkpoint = pooled$checkpoints,
        simplex_coords = simplex_coords
    )
}

# Plot MDS and points
plot_2d_embedding <- function(conf, tuned_langs_to_plot=LANGS) {
    conf_runs    <- conf$conf_runs
    conf_onehot  <- conf$conf_onehot
    conf_uniform <- conf$conf_uniform
    
    plot(conf_onehot, type = "n", main = sprintf("Tuned model: %s", tuned_langs_to_plot),
         xlim=range(c(conf_runs[,1], conf_onehot[,1], conf_uniform[1])),
         ylim=range(c(conf_runs[,2], conf_onehot[,2], conf_uniform[2])),
         axes= FALSE, xlab = "", ylab = ""
    )
    light_gray <- "#DDDDDD"
    points(conf_runs, col = light_gray, pch = 21, bg = light_gray)

   # Draw a polygon connecting the one-hot language points
    polygon(conf$simplex_coords[,1], conf$simplex_coords[,2], border = light_gray, lwd = 1.5)

    # Label the n_lang points that correspond to the one-hot rows
    lang_labels <- rownames(conf_onehot)
    text(conf_onehot[,1], conf_onehot[,2], labels = lang_labels, col=LANG_COLORS[lang_labels], cex = 2)
    # and to the uniform distribution
    # text(conf_uniform[1], conf_uniform[2], labels = "(uniform)", pos = 4, cex = 0.8)

    # From here on, consider only the runs where the tuned model started off in one of the tuned_langs
    idx <- conf$tuned_lang %in% tuned_langs_to_plot
    conf_runs    <- conf$conf_runs[idx,]
    tuned_lang  <- conf$tuned_lang[idx]
    other_lang  <- conf$other_lang[idx]
    checkpoint  <- conf$checkpoint[idx]
    n_lang <- length(LANGS)
    
    # Connect checkpoint trajectories for each run
    for (lang_a in unique(tuned_lang)) {
        for (lang_b in unique(other_lang)) {
            idx_run <- which(tuned_lang == lang_a & other_lang == lang_b)
            ord <- order(checkpoint[idx_run])
            x_run <- conf_runs[idx_run[ord], 1]
            y_run <- conf_runs[idx_run[ord], 2]
            n_run <- length(x_run)
            
            # start_col <- "#c0c0c0"
            # start_col <- LANG_COLORS[lang_a]
            start_col <- LANG_COLORS[lang_b]
            end_col   <- LANG_COLORS[lang_b]
            
            # Gradient: start -> end
            pal <- colorRampPalette(c(start_col, end_col))
            seg_cols <- pal(max(n_run - 1, 1))
            # Set alpha for transparency
            seg_cols <- adjustcolor(seg_cols, alpha.f = 0.5)
            if (n_run > 1) {
                points(x_run[1], y_run[1], col = LANG_COLORS[lang_a], pch = 8, cex = 3)  # Star symbol
                segments(x_run[-n_run], y_run[-n_run], x_run[-1], y_run[-1], col = seg_cols, lwd = 4)
            }
        }
    }
    # Add legend
    # legend("bottomleft", legend = LANGS, col = LANG_COLORS[LANGS], pch = 19, bty = "n")
}


##############################################################################
# Load data
##############################################################################

# List all relevant checkpoint TSV files for all model/lang settings in all subdirectories
checkpoint_files <- list.files(
    path = DATADIR,
    pattern = "^features_.*\\.tsv$",
    full.names = TRUE,
    recursive = TRUE
)

all_tables_raw <- load_raw_tables(checkpoint_files)

# Only keep those where the first model is a lang code (not neuralmagic)
all_tables_langfirst <- Filter(function(x) {
    !is.null(x$info) && x$info$lang1 %in% LANGS
}, all_tables_raw)

# Split into "separately tuned" and "jointly tuned"
split_tables <- split_tables_by_training_method(all_tables_langfirst)

separately_means <- aggregate_means(split_tables$separately_tuned)
jointly_means <- aggregate_means(split_tables$jointly_tuned)

means_group <- if (TRAINED_SEPARATELY) separately_means else jointly_means


##############################################################################
# Plot language pair matrix
##############################################################################


# Plot the ordered language pair matrix (first lang is always tuned lang)
plot_ordered_langpair_matrix_for_langprobs(means_group)

# Plot other properties, like completion length
plot_ordered_langpair_matrix_for_metric(means_group, "num_tokens", ylim = c(0, 200))
plot_ordered_langpair_matrix_for_metric(means_group, "num_letter_chars", ylim = c(0, 350))

# Plot fraction correct
plot_ordered_langpair_matrix_for_metric(means_group, "is_correct", ylim = c(0, 0.3))


##############################################################################
# 2-d embedding of language probabilities
##############################################################################

pooled <- get_langprob_matrix(means_group)

coords <- compute_2d_embedding(pooled)

if (SAVE_PLOTS) pdf(sprintf("%s/2d_embedding.pdf", PLOTDIR), width = length(LANGS)*5, height = 5)
oldpar <- par(no.readonly = TRUE)
par(mfrow=c(1, length(LANGS)))
for (tuned_lang in LANGS) {
    plot_2d_embedding(coords, tuned_langs_to_plot = tuned_lang)
}
par(oldpar)
if (SAVE_PLOTS) dev.off()

##############################################################################
# Plot matrix for nll-neuralmagic-X-trainA models across different languages
##############################################################################

filter_neuralmagic_tables <- function(all_tables_raw, langs) {
  # Get tables for neuralmagic models with different languages
  all_tables_nm_langs <- Filter(function(x) {
    !is.null(x$info) && 
    x$info$lang1 == "neuralmagic" && 
    x$info$lang2 %in% langs && 
    x$info$train_type == "trainA"
  }, all_tables_raw)
  
  # Get baseline tables
  all_tables_baselines <- Filter(function(x) {
    !is.null(x$info) && 
    x$info$lang1 %in% langs &&
    x$info$train_type == "trainA" &&
    x$info$checkpoint == 0
  }, all_tables_raw)
  
  # Group baselines by language and select the first one for each
  all_tables_baselines_by_lang <- split(all_tables_baselines, 
                                       sapply(all_tables_baselines, function(t) t$info$lang1))
  all_tables_baselines <- lapply(all_tables_baselines_by_lang, function(x) x[[1]])
  
  list(
    nm_langs = all_tables_nm_langs,
    baselines = all_tables_baselines
  )
}

define_common_metrics <- function() {
  # Helper function to compute both mean and SEM
  compute_mean_and_sem <- function(vals) {
    mean_val <- mean(vals, na.rm=TRUE)
    n <- sum(!is.na(vals))
    sd_val <- sd(vals, na.rm=TRUE)
    sem <- ifelse(n > 0, sd_val / sqrt(n), NA)
    list(mean = mean_val, sem = sem)
  }
  
  list(
    frac_correct = function(df) compute_mean_and_sem(df$is_correct),
    frac_guillemets = function(df) compute_mean_and_sem(df$has_guillemets),
    num_tokens = function(df) compute_mean_and_sem(df$num_tokens),
    num_letter_chars = function(df) compute_mean_and_sem(df$num_letter_chars),
    lang_prob_bg = function(df) compute_mean_and_sem(df$lang_prob_bg),
    lang_prob_de = function(df) compute_mean_and_sem(df$lang_prob_de),
    lang_prob_fr = function(df) compute_mean_and_sem(df$lang_prob_fr),
    lang_prob_sr = function(df) compute_mean_and_sem(df$lang_prob_sr),
    lang_prob_en = function(df) compute_mean_and_sem(df$lang_prob_en)
  )
}

extract_baseline_metrics <- function(baselines, metrics) {
  # Extract metric values from each baseline
  baseline_metrics_list <- lapply(baselines, function(baseline) {
    df <- baseline$df
    lang <- baseline$info$lang1
    
    # Apply each metric function and extract means and SEMs
    results <- lapply(metrics, function(fun) fun(df))
    
    # Extract means and SEMs into separate lists
    means <- sapply(results, function(r) r$mean)
    sems <- sapply(results, function(r) r$sem)
    
    list(lang = lang, means = means, sems = sems)
  })
  
  # Get languages
  langs <- sapply(baseline_metrics_list, function(x) x$lang)
  
  # Create data frames for means and SEMs
  means_df <- do.call(rbind, lapply(baseline_metrics_list, function(x) x$means))
  sems_df <- do.call(rbind, lapply(baseline_metrics_list, function(x) x$sems))
  
  # Set row names
  rownames(means_df) <- langs
  rownames(sems_df) <- langs
  
  # Set column names
  colnames(means_df) <- names(metrics)
  colnames(sems_df) <- names(metrics)
  
  list(means = means_df, sems = sems_df)
}

prepare_model_metrics <- function(tables_by_lang_model, unique_lang_models, target_langs, metrics) {
  lapply(seq_along(unique_lang_models), function(j) {
    mname <- unique_lang_models[j]
    tabs_for_model <- tables_by_lang_model[[mname]]
    if (is.null(tabs_for_model)) return(NULL)
    
    # Get the specific language for this model
    model_lang <- target_langs[j]
    lang_to_use <- model_lang
      
    # Extract checkpoints
    checkpoints <- sapply(tabs_for_model, function(x) x$info$checkpoint)
    ord <- order(checkpoints)
    tabs_for_model <- tabs_for_model[ord]
    checkpoints <- checkpoints[ord]
    
    # Calculate metrics and SEMs for each checkpoint
    all_results <- lapply(tabs_for_model, function(x) {
      # Apply each metric function to this checkpoint's data
      results <- lapply(metrics, function(fun) fun(x$df))
      
      # Extract means and SEMs into separate lists
      means <- sapply(results, function(r) r$mean)
      sems <- sapply(results, function(r) r$sem)
      
      list(means = means, sems = sems)
    })
    
    # Combine results from all checkpoints
    metrics_matrix <- t(sapply(all_results, function(r) r$means))
    sems_matrix <- t(sapply(all_results, function(r) r$sems))
    
    # Set column names
    colnames(metrics_matrix) <- names(metrics)
    colnames(sems_matrix) <- names(metrics)
    
    list(
      checkpoints = checkpoints,
      metrics = metrics_matrix,
      sems = sems_matrix,
      model_lang = model_lang,
      lang_to_use = lang_to_use
    )
  })
}

calculate_y_ranges <- function(metrics_to_show, baseline_metrics, lang_model_metrics) {
  ranges <- lapply(metrics_to_show, function(metric) {
    # For language probability metrics, use fixed range [0,1]
    if (grepl("^lang_prob_", metric)) {
      return(c(0, 1))
    }
    
    if (metric == "frac_correct") {
      return(c(0, 0.4))
    }
      
    # For other metrics, calculate dynamic range
    all_values <- c(
      # Values from baseline metrics
      as.numeric(baseline_metrics$means[, metric]),
      # Values from model checkpoints
      unlist(lapply(lang_model_metrics, function(mm) {
        if (!is.null(mm)) {
          as.numeric(mm$metrics[, metric])
        } else {
          numeric(0)
        }
      }))
    )
    # Calculate min and max with a small buffer
    ymin <- max(0, min(all_values, na.rm = TRUE) * 0.9)
    ymax <- max(all_values, na.rm = TRUE) * 1.1
    c(ymin, ymax)
  })
  
  names(ranges) <- metrics_to_show
  ranges
}

plot_single_metric <- function(x, y, se, y_baseline, se_baseline, metric, y_range,
                               model_lang, is_first_row, lang_colors) {
  baseline_color <- adjustcolor(lang_colors[[model_lang]], alpha.f = 0.2)
  # Set appropriate color based on metric type
  if (grepl("^lang_prob_", metric)) {
    # Extract language code from the metric name
    lang_code <- sub("^lang_prob_", "", metric)
    if (lang_code %in% names(lang_colors)) {
      plot_color <- lang_colors[[lang_code]]
    } else {
      plot_color <- "purple"  # Fallback for unknown languages
    }
  } else {
    plot_color <- "black"  # Default color for non-language metrics
  }
  
  plot(x, y, type="o", pch=19,
      col=plot_color,
      xlab="", ylab="",
      ylim=y_range,
      lwd=2,
      # main=if (is_first_row) model_lang else "",
      main="",
      mgp = c(3, 0.5, 0),
      panel.first = {
        # Add error bar baseline as error band
        if (se_baseline > 0) {
            dispersion(c(min(x)-10, max(x)+10), c(y_baseline, y_baseline), 2 * se_baseline,
                       # fill = "#c0c0c0", type = "l", arrow.cap=0, arrow.gap=0)
                       fill = baseline_color, type = "l", arrow.cap=0, arrow.gap=0)
        } else {
          # abline(h = y_baseline, lty = 2, lwd = 1.5, col="#c0c0c0")
          abline(h = y_baseline, lty = 1, lwd = 1.5, col=baseline_color)
        }
      }
  )
  # Error bars (95% CIs via 2 SEs)
  dispersion(x, y, 2 * se, col = plot_color, arrow.cap=0, arrow.gap=0)
}

plot_neuralmagic_matrix <- function(lang_model_metrics, unique_lang_models, baseline_metrics, 
                               metrics_to_show, y_ranges, lang_colors, num_rows,
                               outfile_name="neuralmagic_matrix.pdf") {
  # Define the metrics we want to show for each model
  num_metrics <- length(metrics_to_show)
  
  if (SAVE_PLOTS) pdf(sprintf("%s/%s", PLOTDIR, outfile_name),
                      height = num_rows*1.1, width = length(unique_lang_models)*1.5)

  oldpar <- par(no.readonly = TRUE)
  on.exit({
    par(oldpar)
    if (SAVE_PLOTS && dev.cur() > 1) dev.off()
  })

  par(mfcol=c(num_rows, length(unique_lang_models)), oma=c(2,2,2,0),
      # mar=c(2,4,2,2))
      mar=c(1,1,1,1))

  for (j in seq_along(unique_lang_models)) {
    mname <- unique_lang_models[j]
    mm <- lang_model_metrics[[j]]
    if (is.null(mm)) next
    
    # Get model info
    model_lang <- mm$model_lang
    lang_to_use <- mm$lang_to_use

    x <- mm$checkpoints

    for (i in 1:length(metrics_to_show)) {
      metric <- metrics_to_show[i]
      y <- mm$metrics[, metric]
      se <- mm$sems[, metric]
      y_baseline <- baseline_metrics$means[model_lang, metric]
      se_baseline <- baseline_metrics$sems[model_lang, metric]
      
      if (startsWith(metric, "lang_prob_")) {
        if (metric != paste0("lang_prob_", model_lang) && metric != "lang_prob_en") {
          # Skip if this is not the language we are interested in or English
          next
        } else if (model_lang == "en" && metric == "lang_prob_en") {
          # For English, plot it twice
          plot_single_metric(x, y, se, y_baseline, se_baseline, metric, 
                           y_ranges[[metric]], model_lang, i==1, lang_colors)
          # if (j == 1) mtext(expression(Pr(L[jun])), side=2, line=1.7, cex=0.7)
          if (j == 1) mtext(FANCY_METRIC_NAMES[metric], side=2, line=1.7, cex=0.7)
        }
      }
      
      plot_single_metric(x, y, se, y_baseline, se_baseline, metric, 
                       y_ranges[[metric]], model_lang, i==1, lang_colors)
      if (i == 1) mtext(paste(model_lang, "junior"), side=3, line=1, cex=1, col=lang_colors[[model_lang]], font=2)
      if (j == 1) {
        if (metric == paste0("lang_prob_", model_lang) && model_lang == "en") {
          mtext(expression(Pr(L[jun])), side=2, line=1.7, cex=0.7)
        } else {
          mtext(FANCY_METRIC_NAMES[metric], side=2, line=2, cex=0.7)
        }
      }
    }
    mtext("Gradient updates", side=1, line=1.5, cex=0.7)
  }
}



# Filter tables for neuralmagic and baselines
filtered_tables <- filter_neuralmagic_tables(all_tables_raw, LANGS)

# Define common metrics
metrics <- define_common_metrics()

# Extract baseline metrics
baseline_metrics <- extract_baseline_metrics(filtered_tables$baselines, metrics)

# Define target languages and model names
target_langs <- LANGS
suffix <- if (WITH_MASKING) "" else "_NO-MASKING"
unique_lang_models <- paste0("nll-neuralmagic-", target_langs, "-trainA", suffix, "_modelA")

# Group tables by model run
tables_by_lang_model <- split(filtered_tables$nm_langs, 
                            sapply(filtered_tables$nm_langs, 
                                    function(x) get_model_name_from_info(x$info)))

# Make sure we have entries for all the models we want
tables_by_lang_model <- tables_by_lang_model[unique_lang_models]

# Prepare metrics data
lang_model_metrics <- prepare_model_metrics(tables_by_lang_model, 
                                        unique_lang_models, 
                                        target_langs, metrics)

# Calculate y-axis ranges
y_ranges <- calculate_y_ranges(names(metrics), baseline_metrics, lang_model_metrics)

# Plot the matrix
# NB: the row labels might be off now, after making changes to the plotting code for the paper.
plot_neuralmagic_matrix(lang_model_metrics, unique_lang_models, baseline_metrics, 
                names(metrics), y_ranges, LANG_COLORS, length(metrics) - 3)

idx <- c(3, 2, 4, 1, 5)
plot_neuralmagic_matrix(lang_model_metrics[idx],
                        # Reordered, so English comes first.
                        unique_lang_models[idx], baseline_metrics,
                        c("frac_guillemets", "lang_prob_en", "lang_prob_bg", "lang_prob_de", "lang_prob_fr", "lang_prob_sr", "frac_correct"),
                        y_ranges, LANG_COLORS, 4, outfile_name="neuralmagic_matrix_PAPER.pdf")



stop("")




################## SCRATCH ###################


##############################################################################
# Plot matrix for nll-neuralmagic-en models and metrics
##############################################################################

# Use all_tables from above
all_tables_nm <- Filter(function(x) !is.null(x$info) && x$info$lang1 == "neuralmagic" && x$info$lang2 == "en", all_tables_raw)

constraints <- c(
    "",
    "-CONFUSING_MULTIPLICATION",
    "-CONFUSING_ALL_OPERATORS",
    "-CONFUSING_TOTAL",
    "-CONFUSING_THE",
    "-CONFUSING_NUMBER_TWO",
    "-CONFUSING_DOLLAR"
)
unique_models <- paste0("nll-neuralmagic-en-trainA", constraints, "_modelA")

# Metrics to plot
metric_names <- c(
    "Fraction correct",
    "Fraction guillemets",
    "Fraction '*'",
    "Fraction 'total'",
    "Fraction 'the'"
)
metric_funs <- list(
  function(df) mean(df$is_correct, na.rm=TRUE),
  function(df) mean(df$has_guillemets, na.rm=TRUE),
  function(df) mean(df[, name_mapping["num_tokens_*"]] > 0, na.rm=TRUE),
  function(df) mean(df[, name_mapping["num_tokens_total"]] > 0, na.rm=TRUE),
  function(df) mean(df[, name_mapping["num_tokens_the"]] > 0, na.rm=TRUE)
)

# Group tables by model run using split
tables_by_model <- split(all_tables_nm, sapply(all_tables_nm, function(x) get_model_name_from_info(x$info)))
tables_by_model <- tables_by_model[unique_models]  # Make sure of order

# Prepare data: for each model, get metric values per checkpoint
model_metrics <- lapply(tables_by_model, function(tabs_for_model) {
  # Extract checkpoints and calculate metrics for each
  checkpoints <- sapply(tabs_for_model, function(x) x$info$checkpoint)
  metrics <- sapply(metric_funs, function(fun) {
    sapply(tabs_for_model, function(x) fun(x$df))
  })
  
  # Order by checkpoint
  ord <- order(checkpoints)
  # Ensure metrics is a matrix even with one row/col
  if (!is.matrix(metrics)) {
      metrics <- matrix(metrics, nrow = length(checkpoints), dimnames = list(NULL, names(metric_funs)))
  }
  
  list(checkpoints = checkpoints[ord], metrics = metrics[ord, , drop = FALSE])
})

# Build model_specs in the same order as unique_models
model_specs <- sapply(unique_models, function(mname) {
  tabs_for_model <- tables_by_model[[mname]]
  tabs_for_model[[1]]$info$extra_model_spec
})

# Plot matrix
# Use a local function to avoid issues with on.exit() and par(oldpar)
plot_nm_matrix <- function() {
  # Calculate the y-axis range for each metric across all models and checkpoints
  y_ranges <- lapply(seq_along(metric_names), function(i) {
    metric_name <- metric_names[i]
    
    # For language probability metrics, use fixed range [0,1]
    if (grepl("^lang_prob_|Fraction", metric_name)) {
      return(c(0, 1))
    }
    
    # For other metrics, calculate dynamic range
    all_values <- unlist(lapply(model_metrics, function(mm) {
      if (!is.null(mm)) {
        as.numeric(mm$metrics[, i])
      } else {
        numeric(0)
      }
    }))
    
    # Calculate min and max with a small buffer
    ymin <- max(0, min(all_values, na.rm = TRUE) * 0.95)
    ymax <- max(all_values, na.rm = TRUE) * 1.05
    c(ymin, ymax)
  })
  
  par(mfcol=c(length(metric_names), length(unique_models)), mar=c(4,4,3,1), oma=c(0,0,2,0))
  for (j in seq_along(unique_models)) {
    mname <- unique_models[j]
    mm <- model_metrics[[mname]]
    for (i in seq_along(metric_names)) {
      if (is.null(mm)) {
        plot.new(); box(); text(0.5, 0.5, "(missing)"); next
      }
      x <- mm$checkpoints
      y <- mm$metrics[, i]
      specs <- sub("^-CONFUSING_", "", model_specs[j])
      
      # Set appropriate color based on metric type
      metric_name <- metric_names[i]
      if (grepl("^lang_prob_", metric_name)) {
        # Extract language code from the metric name
        lang_code <- sub("^lang_prob_", "", metric_name)
        if (lang_code %in% names(LANG_COLORS)) {
          plot_color <- LANG_COLORS[[lang_code]]
        } else {
          plot_color <- "purple"  # Fallback for unknown languages
        }
      } else {
        plot_color <- "black"  # Default for non-language metrics
      }
      
      plot(x, y, type="b", pch=19, col=plot_color,
           xlab="Checkpoint", ylab=metric_names[i],
           ylim=y_ranges[[i]], # Use calculated range for consistent scale across models
           main=if (i==1) specs else "")
    }
  }
  # mtext("Metrics for nll-neuralmagic-en models", outer=TRUE, cex=1.5)
}

# Call the function to create the plot
plot_nm_matrix()

