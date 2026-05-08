# ============================================================
#  Tennis Match Outcome Prediction Using Machine Learning
#  Parameswari Sangili Mariappan | A1935691
#  University of Adelaide – Master of Data Science
#
#  ALL future work from Part A implemented:
#   1. Hyperparameter tuning  – mtry grid (RF) + eta grid (XGB) + k-fold CV (Logit)
#   2. SHAP interpretability  – SHAPforxgboost, summary + dependence plots
#   3. Rolling feature eng.   – 5-match rolling averages + fatigue index
#   4. Elo-XGBoost hybrid     – temporal Elo signal + serve features
#   5. Cross-year evaluation  – test on 2015–2019 walk-forward
#   6. Surface-specific XGB   – Hard / Clay / Grass models
# ============================================================

library(dplyr)

# ── 0. Package check ─────────────────────────────────────────────────────────
# install.packages(c("randomForest","xgboost","ggplot2","SHAPforxgboost"))

# ── 1. Data Download ──────────────────────────────────────────────────────────
years <- 2000:2019

atp_urls <- sprintf(
  "https://raw.githubusercontent.com/JeffSackmann/tennis_atp/master/atp_matches_%d.csv",
  years)
atp_list <- lapply(atp_urls, function(u) {
  message("Downloading: ", u); read.csv(u, stringsAsFactors = FALSE)
})
atp_df <- bind_rows(atp_list)

wta_urls <- sprintf(
  "https://raw.githubusercontent.com/JeffSackmann/tennis_wta/master/wta_matches_%d.csv",
  years)
wta_list <- lapply(wta_urls, function(u) {
  message("Downloading: ", u)
  df <- read.csv(u, stringsAsFactors = FALSE)
  df <- mutate(df, across(everything(), as.character))  # safe bind
  df
})
wta_df <- bind_rows(wta_list)

# ── 2. Base Preprocessing ─────────────────────────────────────────────────────
prep_tennis_noleak <- function(df) {
  df %>%
    mutate(
      year          = as.numeric(substr(tourney_date, 1, 4)),
      winner_age    = as.numeric(winner_age),   loser_age  = as.numeric(loser_age),
      winner_ht     = as.numeric(winner_ht),    loser_ht   = as.numeric(loser_ht),
      w_ace         = as.numeric(w_ace),         l_ace      = as.numeric(l_ace),
      w_df          = as.numeric(w_df),          l_df       = as.numeric(l_df),
      w_1stIn       = as.numeric(w_1stIn),       l_1stIn    = as.numeric(l_1stIn),
      w_1stWon      = as.numeric(w_1stWon),      l_1stWon   = as.numeric(l_1stWon),
      w_2ndWon      = as.numeric(w_2ndWon),      l_2ndWon   = as.numeric(l_2ndWon),
      w_bpSaved     = as.numeric(w_bpSaved),     l_bpSaved  = as.numeric(l_bpSaved),
      winner_rank   = as.numeric(winner_rank),   loser_rank = as.numeric(loser_rank)
    ) %>%
    filter(year >= 2000, year <= 2019, !is.na(surface)) %>%
    mutate(
      higher_rank_wins = ifelse(winner_rank < loser_rank, 1, 0),
      age_diff      = winner_age  - loser_age,
      height_diff   = winner_ht   - loser_ht,
      ace_diff      = w_ace       - l_ace,
      df_diff       = w_df        - l_df,
      fst_in_diff   = w_1stIn     - l_1stIn,
      fst_win_diff  = w_1stWon    - l_1stWon,
      snd_win_diff  = w_2ndWon    - l_2ndWon,
      bp_saved_diff = w_bpSaved   - l_bpSaved,
      surfaceHard   = ifelse(surface == "Hard",   1, 0),
      surfaceClay   = ifelse(surface == "Clay",   1, 0),
      surfaceGrass  = ifelse(surface == "Grass",  1, 0),
      surfaceCarpet = ifelse(surface == "Carpet", 1, 0)
    ) %>%
    select(higher_rank_wins,
           age_diff, height_diff, ace_diff, df_diff,
           fst_in_diff, fst_win_diff, snd_win_diff, bp_saved_diff,
           surfaceHard, surfaceClay, surfaceGrass, surfaceCarpet,
           year) %>%
    na.omit()
}

atp_clean <- prep_tennis_noleak(atp_df)
wta_clean <- prep_tennis_noleak(wta_df)
cat("ATP class dist:\n"); print(table(atp_clean$higher_rank_wins))
cat("WTA class dist:\n"); print(table(wta_clean$higher_rank_wins))

# ── 3. Train/Test Split ───────────────────────────────────────────────────────
make_split <- function(df, test_year = 2019) {
  train <- df[df$year < test_year, ]
  test  <- df[df$year == test_year, ]
  cat("Train n =", nrow(train), "| Test n =", nrow(test), "\n")
  list(X_train = train %>% select(-higher_rank_wins, -year),
       y_train = train$higher_rank_wins,
       X_test  = test  %>% select(-higher_rank_wins, -year),
       y_test  = test$higher_rank_wins)
}
atp_split <- make_split(atp_clean)
wta_split <- make_split(wta_clean)

# ── 4. Metric helpers ─────────────────────────────────────────────────────────
log_loss <- function(y, p) {
  eps <- 1e-15; p <- pmin(pmax(p, eps), 1 - eps)
  -mean(y * log(p) + (1 - y) * log(1 - p))
}
brier_score     <- function(y, p) mean((p - y)^2)
precision_score <- function(yt, yp) {
  tp <- sum(yp == 1 & yt == 1); fp <- sum(yp == 1 & yt == 0)
  if ((tp + fp) == 0) return(NA_real_); tp / (tp + fp)
}
recall_score <- function(yt, yp) {
  tp <- sum(yp == 1 & yt == 1); fn <- sum(yp == 0 & yt == 1)
  if ((tp + fn) == 0) return(NA_real_); tp / (tp + fn)
}
print_metrics <- function(y_true, y_pred, prob, label = "") {
  m <- list(
    accuracy  = mean(y_pred == y_true),
    precision = precision_score(y_true, y_pred),
    recall    = recall_score(y_true, y_pred),
    logloss   = log_loss(y_true, prob),
    brier     = brier_score(y_true, prob),
    confusion = table(Actual = y_true, Predicted = y_pred)
  )
  cat(label, "| Acc:", round(m$accuracy, 3),
      "Prec:", round(m$precision, 3),
      "Rec:",  round(m$recall, 3),
      "LL:",   round(m$logloss, 3),
      "BS:",   round(m$brier, 3), "\n")
  m
}

# ─────────────────────────────────────────────────────────────────────────────
#  MODEL 1: LOGISTIC REGRESSION + k-FOLD CROSS-VALIDATION
# ─────────────────────────────────────────────────────────────────────────────
run_logistic_cv <- function(split, k_values = c(3, 4)) {
  train_df <- data.frame(y = split$y_train, split$X_train)
  test_df  <- data.frame(y = split$y_test,  split$X_test)

  # Standardise continuous features on training set
  feat_cols <- setdiff(names(train_df), "y")
  mu <- sapply(train_df[, feat_cols], mean, na.rm = TRUE)
  sg <- sapply(train_df[, feat_cols], sd,   na.rm = TRUE)
  sg[sg == 0] <- 1
  train_df[, feat_cols] <- scale(train_df[, feat_cols], center = mu, scale = sg)
  test_df[, feat_cols]  <- scale(test_df[, feat_cols],  center = mu, scale = sg)

  set.seed(42)
  cv_results <- list()
  for (k in k_values) {
    fold_id   <- sample(rep(1:k, length.out = nrow(train_df)))
    fold_accs <- sapply(1:k, function(f) {
      m <- glm(y ~ ., data = train_df[fold_id != f, ], family = binomial())
      p <- predict(m, newdata = train_df[fold_id == f, ], type = "response")
      mean(ifelse(p >= 0.5, 1L, 0L) == train_df$y[fold_id == f])
    })
    cat(sprintf("Logistic %d-fold CV: mean=%.4f  sd=%.4f\n",
                k, mean(fold_accs), sd(fold_accs)))
    cv_results[[paste0("k", k)]] <- list(mean = mean(fold_accs), sd = sd(fold_accs))
  }

  model <- glm(y ~ ., data = train_df, family = binomial())
  prob  <- predict(model, newdata = test_df, type = "response")
  pred  <- ifelse(prob >= 0.5, 1L, 0L)
  m     <- print_metrics(test_df$y, pred, prob, "Logistic (test)")
  print(m$confusion)
  c(list(model = model, prob = prob, pred = pred, cv_results = cv_results), m)
}

cat("\n=== ATP Logistic Regression ===\n")
atp_logit <- run_logistic_cv(atp_split)
cat("\n=== WTA Logistic Regression ===\n")
wta_logit <- run_logistic_cv(wta_split)

# ─────────────────────────────────────────────────────────────────────────────
#  MODEL 2: RANDOM FOREST + mtry GRID SEARCH + PERMUTATION IMPORTANCE
# ─────────────────────────────────────────────────────────────────────────────
library(randomForest)

run_rf_tuned <- function(split, ntree = 300, nodesize = 5,
                          mtry_grid = c(2, 3, 4, 6)) {
  X_train <- as.data.frame(split$X_train)
  X_test  <- as.data.frame(split$X_test)
  y_train <- as.factor(split$y_train)
  y_test  <- split$y_test

  set.seed(42)
  k <- 3
  fold_id <- sample(rep(1:k, length.out = nrow(X_train)))

  mtry_acc <- sapply(mtry_grid, function(mv) {
    mean(sapply(1:k, function(f) {
      rf <- randomForest(x = X_train[fold_id != f, ],
                         y = y_train[fold_id != f],
                         ntree = 100, mtry = mv, nodesize = nodesize)
      p  <- predict(rf, newdata = X_train[fold_id == f, ], type = "prob")[, "1"]
      mean(ifelse(p >= 0.5, 1L, 0L) ==
             as.integer(as.character(y_train[fold_id == f])))
    }))
  })
  names(mtry_acc) <- as.character(mtry_grid)
  for (i in seq_along(mtry_grid))
    cat(sprintf("  RF mtry=%d  3-fold CV acc=%.4f\n", mtry_grid[i], mtry_acc[i]))

  best_mtry <- mtry_grid[which.max(mtry_acc)]
  cat("Best mtry =", best_mtry, "\n")

  rf_model <- randomForest(x = X_train, y = y_train, ntree = ntree,
                           mtry = best_mtry, nodesize = nodesize,
                           importance = TRUE)
  prob <- predict(rf_model, newdata = X_test, type = "prob")[, "1"]
  pred <- ifelse(prob >= 0.5, 1L, 0L)
  m    <- print_metrics(y_test, pred, prob, paste("RF (mtry=", best_mtry, ")"))
  print(m$confusion)

  # Tree-based importance
  gini_imp <- as.data.frame(importance(rf_model, type = 2))
  gini_imp <- gini_imp[order(-gini_imp$MeanDecreaseGini), , drop = FALSE]
  cat("\nMean Decrease Gini:\n"); print(round(gini_imp, 3))

  # Permutation importance
  set.seed(123)
  base_acc  <- mean(pred == y_test)
  perm_drop <- sapply(names(X_test), function(feat) {
    Xp <- X_test; Xp[, feat] <- sample(Xp[, feat])
    pp <- predict(rf_model, newdata = Xp, type = "prob")[, "1"]
    base_acc - mean(ifelse(pp >= 0.5, 1L, 0L) == y_test)
  })
  cat("\nPermutation importance (accuracy drop):\n")
  print(round(sort(perm_drop, decreasing = TRUE), 4))

  c(list(model = rf_model, prob = prob, pred = pred,
         mtry_grid_results = mtry_acc, best_mtry = best_mtry,
         gini_importance = gini_imp, perm_importance = perm_drop), m)
}

cat("\n=== ATP Random Forest ===\n"); atp_rf <- run_rf_tuned(atp_split)
cat("\n=== WTA Random Forest ===\n"); wta_rf <- run_rf_tuned(wta_split)

# ─────────────────────────────────────────────────────────────────────────────
#  MODEL 3: XGBOOST + LEARNING RATE GRID SEARCH
# ─────────────────────────────────────────────────────────────────────────────
library(xgboost)

run_xgb_tuned <- function(split, nrounds = 200, max_depth = 4,
                            subsample = 0.8,
                            eta_grid  = c(0.01, 0.05, 0.1, 0.2)) {
  X_train <- as.matrix(split$X_train); y_train <- split$y_train
  X_test  <- as.matrix(split$X_test);  y_test  <- split$y_test

  set.seed(42)
  k <- 3
  fold_id <- sample(rep(1:k, length.out = nrow(X_train)))

  eta_acc <- sapply(eta_grid, function(ev) {
    mean(sapply(1:k, function(f) {
      dc <- xgb.DMatrix(X_train[fold_id != f, ], label = y_train[fold_id != f])
      dv <- xgb.DMatrix(X_train[fold_id == f, ], label = y_train[fold_id == f])
      m  <- xgb.train(
        params  = list(objective="binary:logistic", eval_metric="logloss",
                       eta=ev, max_depth=max_depth, subsample=subsample),
        data=dc, nrounds=nrounds, verbose=0)
      mean(ifelse(predict(m, dv) >= 0.5, 1L, 0L) == y_train[fold_id == f])
    }))
  })
  names(eta_acc) <- as.character(eta_grid)
  for (i in seq_along(eta_grid))
    cat(sprintf("  XGB eta=%.2f  3-fold CV acc=%.4f\n", eta_grid[i], eta_acc[i]))

  best_eta <- eta_grid[which.max(eta_acc)]
  cat("Best eta =", best_eta, "\n")

  dtrain <- xgb.DMatrix(X_train, label = y_train)
  dtest  <- xgb.DMatrix(X_test,  label = y_test)
  xgb_model <- xgb.train(
    params  = list(objective="binary:logistic", eval_metric="logloss",
                   eta=best_eta, max_depth=max_depth, subsample=subsample),
    data=dtrain, nrounds=nrounds, verbose=0)

  prob <- predict(xgb_model, dtest)
  pred <- ifelse(prob >= 0.5, 1L, 0L)
  m    <- print_metrics(y_test, pred, prob, paste("XGB (eta=", best_eta, ")"))
  print(m$confusion)

  xgb_imp <- xgb.importance(model = xgb_model)
  cat("\nXGBoost Gain importance:\n"); print(xgb_imp)

  c(list(model=xgb_model, prob=prob, pred=pred,
         eta_grid_results=eta_acc, best_eta=best_eta,
         importance=xgb_imp), m)
}

cat("\n=== ATP XGBoost ===\n"); atp_xgb <- run_xgb_tuned(atp_split)
cat("\n=== WTA XGBoost ===\n"); wta_xgb <- run_xgb_tuned(wta_split)

# ─────────────────────────────────────────────────────────────────────────────
#  FUTURE WORK 2: SHAP INTERPRETABILITY
# ─────────────────────────────────────────────────────────────────────────────
library(SHAPforxgboost)
library(ggplot2)

run_shap_analysis <- function(xgb_result, split, tour_name) {
  cat("\n====", tour_name, "SHAP Analysis ====\n")
  X_test_mat <- as.matrix(split$X_test)

  shap_vals <- shap.values(xgb_model = xgb_result$model,
                           X_train   = X_test_mat)
  cat("Mean |SHAP| importance:\n")
  print(round(sort(shap_vals$mean_shap_score, decreasing = TRUE), 4))

  shap_long <- shap.prep(xgb_model = xgb_result$model,
                         X_train   = X_test_mat)

  p_summary <- shap.plot.summary(shap_long) +
    labs(title = paste("SHAP Summary –", tour_name)) +
    theme_minimal(base_size = 12)
  print(p_summary)
  ggsave(paste0("shap_summary_", tolower(tour_name), ".png"),
         p_summary, width = 7, height = 5, dpi = 300)

  p_dep <- shap.plot.dependence(
    data_long     = shap_long,
    x             = "fst_win_diff",
    color_feature = "snd_win_diff"
  ) + labs(title = paste("SHAP Dependence: fst_win_diff |", tour_name)) +
    theme_minimal(base_size = 12)
  print(p_dep)
  ggsave(paste0("shap_dep_", tolower(tour_name), ".png"),
         p_dep, width = 7, height = 5, dpi = 300)

  invisible(list(shap_vals = shap_vals, shap_long = shap_long))
}

atp_shap <- run_shap_analysis(atp_xgb, atp_split, "ATP")
wta_shap <- run_shap_analysis(wta_xgb, wta_split, "WTA")

# ─────────────────────────────────────────────────────────────────────────────
#  FUTURE WORK 3: ROLLING FEATURE ENGINEERING + FATIGUE INDEX
# ─────────────────────────────────────────────────────────────────────────────
build_rolling_features <- function(df, window = 5) {
  # Safe numeric conversion (handles WTA all-character data)
  to_num <- function(x) suppressWarnings(as.numeric(as.character(x)))

  df <- df %>%
    mutate(
      tourney_date = as.Date(as.character(tourney_date), format = "%Y%m%d"),
      year         = as.integer(format(tourney_date, "%Y")),
      winner_id    = as.character(winner_id),
      loser_id     = as.character(loser_id),
      winner_rank  = to_num(winner_rank),
      loser_rank   = to_num(loser_rank),
      w_ace        = to_num(w_ace),      l_ace      = to_num(l_ace),
      w_1stIn      = to_num(w_1stIn),    l_1stIn    = to_num(l_1stIn),
      w_svpt       = to_num(w_svpt),     l_svpt     = to_num(l_svpt),
      w_bpSaved    = to_num(w_bpSaved),  l_bpSaved  = to_num(l_bpSaved),
      w_bpFaced    = to_num(w_bpFaced),  l_bpFaced  = to_num(l_bpFaced),
      surface      = as.character(surface)
    ) %>%
    filter(year >= 2000, year <= 2019, !is.na(tourney_date)) %>%
    arrange(tourney_date)

  n <- nrow(df)
  w_roll_ace <- l_roll_ace <-
    w_roll_1sp <- l_roll_1sp <-
    w_roll_bp  <- l_roll_bp  <-
    w_fat <- l_fat <- rep(NA_real_, n)

  hist_data  <- list()   # player_id -> data.frame(ace, fst_p, bp_win)
  hist_dates <- list()   # player_id -> Date vector

  for (i in seq_len(n)) {
    wid  <- df$winner_id[i]
    lid  <- df$loser_id[i]
    date <- df$tourney_date[i]

    get_roll <- function(pid) {
      if (is.null(hist_data[[pid]]) || nrow(hist_data[[pid]]) == 0)
        return(c(NA_real_, NA_real_, NA_real_))
      h <- tail(hist_data[[pid]], window)
      c(mean(h$ace,   na.rm = TRUE),
        mean(h$fst_p, na.rm = TRUE),
        mean(h$bp_w,  na.rm = TRUE))
    }
    get_fat <- function(pid) {
      if (is.null(hist_dates[[pid]])) return(0L)
      sum(hist_dates[[pid]] >= (date - 7) & hist_dates[[pid]] < date)
    }

    rw <- get_roll(wid); rl <- get_roll(lid)
    w_roll_ace[i] <- rw[1]; l_roll_ace[i] <- rl[1]
    w_roll_1sp[i] <- rw[2]; l_roll_1sp[i] <- rl[2]
    w_roll_bp[i]  <- rw[3]; l_roll_bp[i]  <- rl[3]
    w_fat[i] <- get_fat(wid); l_fat[i] <- get_fat(lid)

    # Compute match stats for history update
    sv_w  <- df$w_svpt[i]; sv_l <- df$l_svpt[i]
    fst_w <- if (!is.na(df$w_1stIn[i]) & !is.na(sv_w) & sv_w > 0)
               df$w_1stIn[i] / sv_w else NA_real_
    fst_l <- if (!is.na(df$l_1stIn[i]) & !is.na(sv_l) & sv_l > 0)
               df$l_1stIn[i] / sv_l else NA_real_
    bpw_w <- if (!is.na(df$w_bpSaved[i]) & !is.na(df$w_bpFaced[i]) &
                 df$w_bpFaced[i] > 0)
               df$w_bpSaved[i] / df$w_bpFaced[i] else NA_real_
    bpw_l <- if (!is.na(df$l_bpSaved[i]) & !is.na(df$l_bpFaced[i]) &
                 df$l_bpFaced[i] > 0)
               df$l_bpSaved[i] / df$l_bpFaced[i] else NA_real_

    hist_data[[wid]]  <- rbind(hist_data[[wid]],
                               data.frame(ace=df$w_ace[i], fst_p=fst_w, bp_w=bpw_w))
    hist_data[[lid]]  <- rbind(hist_data[[lid]],
                               data.frame(ace=df$l_ace[i], fst_p=fst_l, bp_w=bpw_l))
    hist_dates[[wid]] <- c(hist_dates[[wid]], date)
    hist_dates[[lid]] <- c(hist_dates[[lid]], date)
  }

  df$w_roll_ace <- w_roll_ace; df$l_roll_ace <- l_roll_ace
  df$w_roll_1sp <- w_roll_1sp; df$l_roll_1sp <- l_roll_1sp
  df$w_roll_bp  <- w_roll_bp;  df$l_roll_bp  <- l_roll_bp
  df$w_fat      <- w_fat;      df$l_fat      <- l_fat
  df
}

prep_rolling <- function(df_roll) {
  df_roll %>%
    mutate(
      higher_rank_wins = ifelse(winner_rank < loser_rank, 1, 0),
      roll_ace_diff  = w_roll_ace - l_roll_ace,
      roll_1sp_diff  = w_roll_1sp - l_roll_1sp,
      roll_bp_diff   = w_roll_bp  - l_roll_bp,
      fatigue_diff   = w_fat      - l_fat,
      surfaceHard    = ifelse(surface == "Hard",   1, 0),
      surfaceClay    = ifelse(surface == "Clay",   1, 0),
      surfaceGrass   = ifelse(surface == "Grass",  1, 0),
      surfaceCarpet  = ifelse(surface == "Carpet", 1, 0)
    ) %>%
    select(higher_rank_wins, year,
           roll_ace_diff, roll_1sp_diff, roll_bp_diff, fatigue_diff,
           surfaceHard, surfaceClay, surfaceGrass, surfaceCarpet) %>%
    na.omit()
}

cat("\n=== Building rolling features ATP (may take a few mins) ===\n")
atp_rolling_raw <- build_rolling_features(atp_df)
atp_rolling     <- prep_rolling(atp_rolling_raw)

cat("\n=== Building rolling features WTA ===\n")
wta_rolling_raw <- build_rolling_features(wta_df)
wta_rolling     <- prep_rolling(wta_rolling_raw)

run_rolling_xgb <- function(df_roll, tour_name) {
  cat("\n====", tour_name, "XGBoost Rolling Features ====\n")
  train <- df_roll[df_roll$year <= 2018, ]
  test  <- df_roll[df_roll$year == 2019, ]
  cat("Rolling train n =", nrow(train), "| test n =", nrow(test), "\n")
  if (nrow(test) == 0) { cat("No 2019 test data\n"); return(NULL) }

  X_tr <- as.matrix(train %>% select(-higher_rank_wins, -year))
  y_tr <- train$higher_rank_wins
  X_te <- as.matrix(test  %>% select(-higher_rank_wins, -year))
  y_te <- test$higher_rank_wins

  m <- xgb.train(
    params  = list(objective="binary:logistic", eval_metric="logloss",
                   eta=0.1, max_depth=4, subsample=0.8),
    data    = xgb.DMatrix(X_tr, label=y_tr),
    nrounds = 200, verbose = 0)
  prob <- predict(m, xgb.DMatrix(X_te))
  pred <- ifelse(prob >= 0.5, 1L, 0L)
  res  <- print_metrics(y_te, pred, prob, paste(tour_name, "Rolling XGB"))
  print(res$confusion)
  invisible(list(model=m, prob=prob, pred=pred, metrics=res))
}

atp_roll_xgb <- run_rolling_xgb(atp_rolling, "ATP")
wta_roll_xgb <- run_rolling_xgb(wta_rolling, "WTA")

# ─────────────────────────────────────────────────────────────────────────────
#  ELO (STANDARD + SURFACE-STRATIFIED)
# ─────────────────────────────────────────────────────────────────────────────

# Helper: safely get rating for a player id from a named numeric vector
get_rating <- function(ratings, pid, base = 1500) {
  idx <- match(pid, names(ratings))
  if (is.na(idx)) return(base)
  r <- ratings[idx]
  if (is.na(r)) return(base)
  r
}

compute_elo <- function(df, K = 32, base_rating = 1500) {
  df$tourney_date <- as.character(df$tourney_date)
  df$year         <- as.numeric(substr(df$tourney_date, 1, 4))
  df$winner_id    <- as.character(df$winner_id)
  df$loser_id     <- as.character(df$loser_id)
  df <- df[!is.na(df$winner_id) & !is.na(df$loser_id), ]
  df <- df[df$year >= 2000 & df$year <= 2019, ]
  if (!"match_num" %in% names(df)) df$match_num <- 1L
  df <- df[order(df$tourney_date, df$match_num), ]

  n   <- nrow(df)
  p_elo <- numeric(n)
  # Use environment-based named vector for fast lookup
  ratings <- c()

  for (i in seq_len(n)) {
    wid <- df$winner_id[i]; lid <- df$loser_id[i]
    r_w <- get_rating(ratings, wid, base_rating)
    r_l <- get_rating(ratings, lid, base_rating)
    E   <- 1 / (1 + 10^((r_l - r_w) / 400))
    p_elo[i]     <- E
    ratings[wid] <- r_w + K * (1 - E)
    ratings[lid] <- r_l + K * (0 - (1 - E))
  }
  df$elo_p_win <- p_elo
  df
}

compute_elo_surface <- function(df, K = 32, base_rating = 1500) {
  df$tourney_date <- as.character(df$tourney_date)
  df$year         <- as.numeric(substr(df$tourney_date, 1, 4))
  df$winner_id    <- as.character(df$winner_id)
  df$loser_id     <- as.character(df$loser_id)
  # Ensure surface is character (critical for WTA all-character data)
  df$surface      <- as.character(df$surface)
  df <- df[!is.na(df$winner_id) & !is.na(df$loser_id), ]
  df <- df[df$year >= 2000 & df$year <= 2019, ]
  if (!"match_num" %in% names(df)) df$match_num <- 1L
  df <- df[order(df$tourney_date, df$match_num), ]

  # One named-vector of ratings per surface
  surfaces <- c("Hard", "Clay", "Grass", "Carpet")
  surf_ratings <- lapply(surfaces, function(s) c())
  names(surf_ratings) <- surfaces

  n       <- nrow(df)
  p_surf  <- rep(0.5, n)

  for (i in seq_len(n)) {
    s <- df$surface[i]
    # Skip if surface not in our set (NA or unusual string)
    if (is.na(s) || !s %in% surfaces) next

    wid <- df$winner_id[i]; lid <- df$loser_id[i]
    r_w <- get_rating(surf_ratings[[s]], wid, base_rating)
    r_l <- get_rating(surf_ratings[[s]], lid, base_rating)
    E   <- 1 / (1 + 10^((r_l - r_w) / 400))
    p_surf[i] <- E
    surf_ratings[[s]][wid] <- r_w + K * (1 - E)
    surf_ratings[[s]][lid] <- r_l + K * (0 - (1 - E))
  }
  df$elo_surface_p_win <- p_surf
  df
}

# BUG FIX: guard against empty test subset
evaluate_elo <- function(df_elo, prob_col = "elo_p_win", test_year = 2019) {
  test <- df_elo[df_elo$year == test_year, ]
  if (nrow(test) == 0) {
    warning("No rows for test_year =", test_year, " in Elo df – returning NA")
    return(list(accuracy = NA_real_, logloss = NA_real_,
                brier = NA_real_, n = 0L))
  }
  p <- as.numeric(test[[prob_col]])
  if (all(is.na(p))) {
    warning("All Elo probabilities are NA – returning NA")
    return(list(accuracy = NA_real_, logloss = NA_real_,
                brier = NA_real_, n = nrow(test)))
  }
  # Drop any remaining NAs
  keep <- !is.na(p)
  p    <- p[keep]
  y    <- rep(1L, length(p))
  list(accuracy = mean(ifelse(p >= 0.5, 1L, 0L) == y),
       logloss  = log_loss(y, p),
       brier    = brier_score(y, p),
       n        = length(p))
}

cat("\n=== Computing Standard Elo (ATP) ===\n")
atp_elo_df   <- compute_elo(atp_df)
cat("=== Computing Standard Elo (WTA) ===\n")
wta_elo_df   <- compute_elo(wta_df)

cat("=== Computing Surface Elo (ATP) ===\n")
atp_surf_elo <- compute_elo_surface(atp_df)
cat("=== Computing Surface Elo (WTA) ===\n")
wta_surf_elo <- compute_elo_surface(wta_df)

atp_elo_std  <- evaluate_elo(atp_elo_df,   "elo_p_win")
wta_elo_std  <- evaluate_elo(wta_elo_df,   "elo_p_win")
atp_elo_surf <- evaluate_elo(atp_surf_elo, "elo_surface_p_win")
wta_elo_surf <- evaluate_elo(wta_surf_elo, "elo_surface_p_win")

cat(sprintf("Standard Elo  | ATP acc=%.3f  WTA acc=%.3f\n",
            atp_elo_std$accuracy,  wta_elo_std$accuracy))
cat(sprintf("Surface Elo   | ATP acc=%.3f  WTA acc=%.3f\n",
            atp_elo_surf$accuracy, wta_elo_surf$accuracy))

# ─────────────────────────────────────────────────────────────────────────────
#  FUTURE WORK 4: ELO-XGBOOST HYBRID
#  BUG FIX: ensure surface column is character before join (WTA issue)
# ─────────────────────────────────────────────────────────────────────────────
run_elo_hybrid <- function(df_raw, elo_df, tour_name) {
  cat("\n====", tour_name, "Elo-XGBoost Hybrid ====\n")

  df_key <- elo_df %>%
    mutate(tourney_date = as.character(tourney_date),
           winner_id    = as.character(winner_id),
           loser_id     = as.character(loser_id)) %>%
    select(tourney_date, winner_id, loser_id, elo_p_win)

  df2 <- df_raw %>%
    mutate(
      tourney_date = as.character(tourney_date),
      winner_id    = as.character(winner_id),
      loser_id     = as.character(loser_id),
      year         = as.numeric(substr(tourney_date, 1, 4)),
      surface      = as.character(surface),
      winner_rank  = suppressWarnings(as.numeric(winner_rank)),
      loser_rank   = suppressWarnings(as.numeric(loser_rank)),
      w_1stWon     = suppressWarnings(as.numeric(w_1stWon)),
      l_1stWon     = suppressWarnings(as.numeric(l_1stWon)),
      w_2ndWon     = suppressWarnings(as.numeric(w_2ndWon)),
      l_2ndWon     = suppressWarnings(as.numeric(l_2ndWon)),
      w_ace        = suppressWarnings(as.numeric(w_ace)),
      l_ace        = suppressWarnings(as.numeric(l_ace)),
      w_bpSaved    = suppressWarnings(as.numeric(w_bpSaved)),
      l_bpSaved    = suppressWarnings(as.numeric(l_bpSaved))
    ) %>%
    filter(year >= 2000, year <= 2019, !is.na(surface)) %>%
    left_join(df_key, by = c("tourney_date","winner_id","loser_id")) %>%
    mutate(
      higher_rank_wins = ifelse(winner_rank < loser_rank, 1, 0),
      fst_win_diff  = w_1stWon  - l_1stWon,
      snd_win_diff  = w_2ndWon  - l_2ndWon,
      ace_diff      = w_ace     - l_ace,
      bp_saved_diff = w_bpSaved - l_bpSaved,
      surfaceHard   = ifelse(surface == "Hard",   1, 0),
      surfaceClay   = ifelse(surface == "Clay",   1, 0),
      surfaceGrass  = ifelse(surface == "Grass",  1, 0),
      surfaceCarpet = ifelse(surface == "Carpet", 1, 0)
    ) %>%
    select(higher_rank_wins, year, elo_p_win,
           fst_win_diff, snd_win_diff, ace_diff, bp_saved_diff,
           surfaceHard, surfaceClay, surfaceGrass, surfaceCarpet) %>%
    na.omit()

  train <- df2[df2$year <= 2018, ]
  test  <- df2[df2$year == 2019, ]
  cat("Hybrid train n =", nrow(train), "| test n =", nrow(test), "\n")
  if (nrow(test) == 0) { cat("No 2019 test data\n"); return(NULL) }

  X_tr <- as.matrix(train %>% select(-higher_rank_wins, -year))
  y_tr <- train$higher_rank_wins
  X_te <- as.matrix(test  %>% select(-higher_rank_wins, -year))
  y_te <- test$higher_rank_wins

  m <- xgb.train(
    params  = list(objective="binary:logistic", eval_metric="logloss",
                   eta=0.1, max_depth=4, subsample=0.8),
    data    = xgb.DMatrix(X_tr, label=y_tr),
    nrounds = 200, verbose = 0)
  prob <- predict(m, xgb.DMatrix(X_te))
  pred <- ifelse(prob >= 0.5, 1L, 0L)
  res  <- print_metrics(y_te, pred, prob, paste(tour_name, "Elo Hybrid"))
  print(res$confusion)
  invisible(list(model=m, prob=prob, metrics=res))
}

atp_hybrid <- run_elo_hybrid(atp_df, atp_elo_df, "ATP")
wta_hybrid <- run_elo_hybrid(wta_df, wta_elo_df, "WTA")

# ─────────────────────────────────────────────────────────────────────────────
#  FUTURE WORK 5: CROSS-YEAR EVALUATION
# ─────────────────────────────────────────────────────────────────────────────
run_cross_year <- function(clean_df, tour_name,
                            test_years = c(2015, 2016, 2017, 2018, 2019)) {
  cat("\n====", tour_name, "Cross-Year Evaluation ====\n")
  rows <- lapply(test_years, function(ty) {
    train <- clean_df[clean_df$year < ty, ]
    test  <- clean_df[clean_df$year == ty, ]
    if (nrow(test) < 30 || nrow(train) < 100) {
      cat("  Skipping", ty, "(insufficient data)\n"); return(NULL)
    }
    X_tr <- as.matrix(train %>% select(-higher_rank_wins, -year))
    y_tr <- train$higher_rank_wins
    X_te <- as.matrix(test  %>% select(-higher_rank_wins, -year))
    y_te <- test$higher_rank_wins

    m <- xgb.train(
      params  = list(objective="binary:logistic", eval_metric="logloss",
                     eta=0.1, max_depth=4, subsample=0.8),
      data    = xgb.DMatrix(X_tr, label=y_tr),
      nrounds = 200, verbose = 0)
    prob <- predict(m, xgb.DMatrix(X_te))
    acc  <- mean(ifelse(prob >= 0.5, 1L, 0L) == y_te)
    ll   <- log_loss(y_te, prob)
    cat(sprintf("  %d | train=%5d test=%4d | Acc=%.4f LL=%.4f\n",
                ty, nrow(train), nrow(test), acc, ll))
    data.frame(Year=ty, TrainN=nrow(train), TestN=nrow(test),
               Accuracy=round(acc,4), LogLoss=round(ll,4))
  })
  res_df <- do.call(rbind, Filter(Negate(is.null), rows))
  print(res_df)

  p <- ggplot(res_df, aes(x=Year, y=Accuracy)) +
    geom_line(colour="#2C7BB6", linewidth=1) +
    geom_point(colour="#2C7BB6", size=3) +
    ylim(0.55, 0.75) +
    labs(title=paste("Cross-Year Accuracy –", tour_name, "(XGBoost)"),
         x="Test Year", y="Accuracy") +
    theme_minimal(base_size=13)
  print(p)
  ggsave(paste0("cross_year_", tolower(tour_name), ".png"),
         p, width=6, height=4, dpi=300)
  invisible(res_df)
}

atp_cy <- run_cross_year(atp_clean, "ATP")
wta_cy <- run_cross_year(wta_clean, "WTA")

# ─────────────────────────────────────────────────────────────────────────────
#  FUTURE WORK 6: SURFACE-SPECIFIC XGBOOST MODELS
# ─────────────────────────────────────────────────────────────────────────────
prep_with_surface <- function(df) {
  df %>%
    mutate(
      year         = as.numeric(substr(as.character(tourney_date), 1, 4)),
      surface      = as.character(surface),
      winner_rank  = suppressWarnings(as.numeric(winner_rank)),
      loser_rank   = suppressWarnings(as.numeric(loser_rank)),
      higher_rank_wins = ifelse(winner_rank < loser_rank, 1, 0),
      age_diff     = suppressWarnings(as.numeric(winner_age))  - suppressWarnings(as.numeric(loser_age)),
      height_diff  = suppressWarnings(as.numeric(winner_ht))   - suppressWarnings(as.numeric(loser_ht)),
      ace_diff     = suppressWarnings(as.numeric(w_ace))        - suppressWarnings(as.numeric(l_ace)),
      df_diff      = suppressWarnings(as.numeric(w_df))         - suppressWarnings(as.numeric(l_df)),
      fst_in_diff  = suppressWarnings(as.numeric(w_1stIn))      - suppressWarnings(as.numeric(l_1stIn)),
      fst_win_diff = suppressWarnings(as.numeric(w_1stWon))     - suppressWarnings(as.numeric(l_1stWon)),
      snd_win_diff = suppressWarnings(as.numeric(w_2ndWon))     - suppressWarnings(as.numeric(l_2ndWon)),
      bp_saved_diff= suppressWarnings(as.numeric(w_bpSaved))    - suppressWarnings(as.numeric(l_bpSaved))
    ) %>%
    filter(year >= 2000, year <= 2019, !is.na(surface)) %>%
    select(higher_rank_wins, year, surface,
           age_diff, height_diff, ace_diff, df_diff,
           fst_in_diff, fst_win_diff, snd_win_diff, bp_saved_diff) %>%
    na.omit()
}

atp_surf_df <- prep_with_surface(atp_df)
wta_surf_df <- prep_with_surface(wta_df)

run_surface_models <- function(df_surf, tour_name) {
  cat("\n====", tour_name, "Surface-Specific XGBoost ====\n")
  feat_cols <- c("age_diff","height_diff","ace_diff","df_diff",
                 "fst_in_diff","fst_win_diff","snd_win_diff","bp_saved_diff")
  lapply(c("Hard","Clay","Grass"), function(s) {
    sub   <- df_surf[df_surf$surface == s, ]
    train <- sub[sub$year <= 2018, ]
    test  <- sub[sub$year == 2019, ]
    if (nrow(train) < 50 || nrow(test) < 20) {
      cat("  Skipping", s, "\n"); return(NULL)
    }
    m <- xgb.train(
      params  = list(objective="binary:logistic", eval_metric="logloss",
                     eta=0.1, max_depth=4, subsample=0.8),
      data    = xgb.DMatrix(as.matrix(train[,feat_cols]), label=train$higher_rank_wins),
      nrounds = 200, verbose = 0)
    prob <- predict(m, xgb.DMatrix(as.matrix(test[,feat_cols])))
    acc  <- mean(ifelse(prob >= 0.5, 1L, 0L) == test$higher_rank_wins)
    cat(sprintf("  %s | train=%5d test=%4d | Acc=%.4f\n",
                s, nrow(train), nrow(test), acc))
    data.frame(Surface=s, TrainN=nrow(train), TestN=nrow(test), Accuracy=round(acc,4))
  }) %>% { do.call(rbind, Filter(Negate(is.null), .)) }
}

atp_surf_res <- run_surface_models(atp_surf_df, "ATP")
wta_surf_res <- run_surface_models(wta_surf_df, "WTA")
cat("\nATP surface results:\n"); print(atp_surf_res)
cat("\nWTA surface results:\n"); print(wta_surf_res)

# ─────────────────────────────────────────────────────────────────────────────
#  FULL RESULTS SUMMARY
#  BUG FIX: use safe_acc() so a NULL result doesn't break the data.frame
# ─────────────────────────────────────────────────────────────────────────────
safe_acc <- function(x) {
  if (is.null(x)) return(NA_real_)
  if (is.list(x) && "accuracy" %in% names(x)) return(as.numeric(x$accuracy))
  if (is.list(x) && "metrics" %in% names(x))  return(as.numeric(x$metrics$accuracy))
  NA_real_
}

results_summary <- data.frame(
  Model = c("Logistic","Logistic","Random Forest","Random Forest",
            "XGBoost","XGBoost","Elo (std)","Elo (std)",
            "Elo (surf)","Elo (surf)","XGB Rolling","XGB Rolling",
            "Elo Hybrid","Elo Hybrid"),
  Tour  = rep(c("ATP","WTA"), 7),
  Accuracy = c(
    safe_acc(atp_logit),      safe_acc(wta_logit),
    safe_acc(atp_rf),         safe_acc(wta_rf),
    safe_acc(atp_xgb),        safe_acc(wta_xgb),
    atp_elo_std$accuracy,     wta_elo_std$accuracy,
    atp_elo_surf$accuracy,    wta_elo_surf$accuracy,
    safe_acc(atp_roll_xgb),   safe_acc(wta_roll_xgb),
    safe_acc(atp_hybrid),     safe_acc(wta_hybrid)
  )
)
cat("\n=== FULL RESULTS SUMMARY ===\n"); print(results_summary)

# ─────────────────────────────────────────────────────────────────────────────
#  CALIBRATION PLOTS – distinct symbols, NO connecting lines
# ─────────────────────────────────────────────────────────────────────────────
library(ggplot2)

calibration_curve_df <- function(y_true, y_prob, n_bins = 10) {
  df     <- data.frame(y_true=y_true, y_prob=y_prob)
  df$bin <- cut(df$y_prob, breaks=seq(0,1,length.out=n_bins+1),
                include.lowest=TRUE)
  df %>%
    group_by(bin) %>%
    summarise(mean_pred=mean(y_prob), frac_pos=mean(y_true),
              count=n(), .groups="drop") %>%
    na.omit()
}
add_labels <- function(df, model, tour) {
  df$model <- model; df$tour <- tour; df
}

# Pull 2019 Elo data safely
df_atp_e19 <- atp_elo_df %>% filter(year == 2019)
df_wta_e19 <- wta_elo_df %>% filter(year == 2019)

calib_all <- dplyr::bind_rows(
  add_labels(calibration_curve_df(atp_split$y_test, atp_logit$prob),
             "Logistic Regression", "ATP"),
  add_labels(calibration_curve_df(wta_split$y_test, wta_logit$prob),
             "Logistic Regression", "WTA"),
  add_labels(calibration_curve_df(atp_split$y_test, atp_rf$prob),
             "Random Forest", "ATP"),
  add_labels(calibration_curve_df(wta_split$y_test, wta_rf$prob),
             "Random Forest", "WTA"),
  add_labels(calibration_curve_df(atp_split$y_test, atp_xgb$prob),
             "XGBoost", "ATP"),
  add_labels(calibration_curve_df(wta_split$y_test, wta_xgb$prob),
             "XGBoost", "WTA"),
  add_labels(calibration_curve_df(rep(1L, nrow(df_atp_e19)),
                                   df_atp_e19$elo_p_win),
             "Elo Rating", "ATP"),
  add_labels(calibration_curve_df(rep(1L, nrow(df_wta_e19)),
                                   df_wta_e19$elo_p_win),
             "Elo Rating", "WTA")
)

model_shapes  <- c("Logistic Regression"=16,"Random Forest"=17,
                   "XGBoost"=15,"Elo Rating"=18)
model_colours <- c("Logistic Regression"="#E41A1C","Random Forest"="#377EB8",
                   "XGBoost"="#4DAF4A","Elo Rating"="#984EA3")

plot_calib <- function(df, title) {
  ggplot(df, aes(x=mean_pred, y=frac_pos, shape=model, colour=model)) +
    geom_abline(slope=1, intercept=0, linetype="dashed",
                colour="grey40", linewidth=0.7) +
    geom_point(size=3.5, stroke=0.8) +
    scale_shape_manual(values=model_shapes) +
    scale_colour_manual(values=model_colours) +
    coord_equal(xlim=c(0,1), ylim=c(0,1)) +
    labs(title=title, x="Predicted Probability",
         y="Observed Win Frequency", shape="Model", colour="Model") +
    theme_minimal(base_size=13) +
    theme(legend.position="bottom",
          legend.title=element_text(face="bold"))
}

p_atp <- plot_calib(calib_all %>% filter(tour=="ATP"), "Calibration – ATP (2019)")
p_wta <- plot_calib(calib_all %>% filter(tour=="WTA"), "Calibration – WTA (2019)")
print(p_atp); print(p_wta)
ggsave("calib_atp.png", p_atp, width=6, height=6, dpi=300)
ggsave("calib_wta.png", p_wta, width=6, height=6, dpi=300)

# Combined ATP + WTA calibration plot
calib_all$model_tour <- paste(calib_all$model, calib_all$tour)
comb_shapes <- c(
  "Logistic Regression ATP"=16, "Logistic Regression WTA"=21,
  "Random Forest ATP"=17,       "Random Forest WTA"=24,
  "XGBoost ATP"=15,             "XGBoost WTA"=22,
  "Elo Rating ATP"=18,          "Elo Rating WTA"=23
)
comb_cols <- c(
  "Logistic Regression ATP"="#E41A1C", "Logistic Regression WTA"="#E41A1C",
  "Random Forest ATP"="#377EB8",       "Random Forest WTA"="#377EB8",
  "XGBoost ATP"="#4DAF4A",             "XGBoost WTA"="#4DAF4A",
  "Elo Rating ATP"="#984EA3",          "Elo Rating WTA"="#984EA3"
)
p_comb <- ggplot(calib_all,
                  aes(x=mean_pred, y=frac_pos, shape=model_tour, colour=model_tour)) +
  geom_abline(slope=1, intercept=0, linetype="dashed",
              colour="grey40", linewidth=0.7) +
  geom_point(size=3, stroke=0.9) +
  scale_shape_manual(values=comb_shapes,
                     name="Model  (filled = ATP,  open = WTA)") +
  scale_colour_manual(values=comb_cols,
                      name="Model  (filled = ATP,  open = WTA)") +
  coord_equal(xlim=c(0,1), ylim=c(0,1)) +
  labs(title="Combined Calibration – All Models, ATP and WTA",
       x="Predicted Probability", y="Observed Win Frequency") +
  theme_minimal(base_size=12) +
  theme(legend.position="bottom",
        legend.title=element_text(face="bold"),
        legend.text=element_text(size=8))
print(p_comb)
ggsave("calib_combined.png", p_comb, width=7, height=7, dpi=300)

message("\n=== ALL DONE ===")
message("Calibration : calib_atp.png  calib_wta.png  calib_combined.png")
message("SHAP        : shap_summary_atp.png  shap_summary_wta.png")
message("             shap_dep_atp.png  shap_dep_wta.png")
message("Cross-year  : cross_year_atp.png  cross_year_wta.png")

