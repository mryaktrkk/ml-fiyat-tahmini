import numpy as np

class NumpyRegressorPipeline:
    def __init__(self, num_cols, kind="linear", alpha=1.0, n_estimators=20, lr=0.12, max_depth=4, seed=42):
        self.num_cols = list(num_cols)
        self.kind = kind
        self.alpha = alpha
        self.n_estimators = n_estimators
        self.lr = lr
        self.max_depth = max_depth
        self.seed = seed
        self.medians_ = {}
        self.mean_ = None
        self.std_ = None
        self.y_mean_ = 0.0
        self.trees_ = []
        self.w_ = None

    def _tx(self, X_df, fit=False):
        X_num = X_df[self.num_cols].copy()
        for c in self.num_cols:
            if fit:
                m = float(X_num[c].median())
                self.medians_[c] = 0.0 if np.isnan(m) else m
            X_num[c] = X_num[c].fillna(self.medians_[c])
        arr = X_num.to_numpy(dtype=float)
        if fit:
            self.mean_ = arr.mean(axis=0)
            self.std_ = np.where(arr.std(axis=0) == 0, 1.0, arr.std(axis=0))
        return (arr - self.mean_) / self.std_

    def _fit_tree(self, X, resid, rng, max_depth):
        n_s, n_f = X.shape
        idx = rng.choice(n_s, size=min(n_s, 2500), replace=True)
        f_sub = rng.choice(n_f, size=max(1, int(np.sqrt(n_f)) + 2), replace=False)

        def build(sub_i, d):
            vals = resid[sub_i]
            if d >= max_depth or len(sub_i) < 25:
                return {"leaf": True, "val": float(vals.mean())}
            best_sse, best_sp = np.inf, None
            for f in f_sub:
                col_v = X[sub_i, f]
                for thr in np.unique(np.quantile(col_v, [0.3, 0.5, 0.7])):
                    l, r = sub_i[col_v <= thr], sub_i[col_v > thr]
                    if len(l) < 10 or len(r) < 10:
                        continue
                    sse = ((resid[l] - resid[l].mean()) ** 2).sum() + ((resid[r] - resid[r].mean()) ** 2).sum()
                    if sse < best_sse:
                        best_sse, best_sp = sse, (int(f), float(thr), l, r)
            if best_sp is None:
                return {"leaf": True, "val": float(vals.mean())}
            f, thr, l, r = best_sp
            return {"leaf": False, "f": f, "thr": thr, "left": build(l, d + 1), "right": build(r, d + 1)}

        return build(idx, 0)

    def _pred_tree(self, tree, X):
        if tree["leaf"]:
            return np.full(len(X), tree["val"], dtype=float)
        mask = X[:, tree["f"]] <= tree["thr"]
        out = np.empty(len(X), dtype=float)
        if mask.any():
            out[mask] = self._pred_tree(tree["left"], X[mask])
        if (~mask).any():
            out[~mask] = self._pred_tree(tree["right"], X[~mask])
        return out

    def fit(self, X_df, y_s):
        Xs, y = self._tx(X_df, fit=True), np.asarray(y_s, dtype=float)
        self.y_mean_, rng = float(y.mean()), np.random.default_rng(self.seed)
        Xb = np.column_stack([np.ones(len(Xs)), Xs])
        reg = np.eye(Xb.shape[1]) * self.alpha
        reg[0, 0] = 0.0
        self.w_ = np.linalg.solve(Xb.T @ Xb + reg, Xb.T @ y)
        self.trees_ = []
        if self.kind == "bagging":
            for _ in range(self.n_estimators):
                self.trees_.append(self._fit_tree(Xs, y, rng, self.max_depth + 1))
        elif self.kind == "boosting":
            pred = np.full(len(y), self.y_mean_, dtype=float)
            for _ in range(self.n_estimators):
                t = self._fit_tree(Xs, y - pred, rng, self.max_depth)
                self.trees_.append(t)
                pred = pred + self.lr * self._pred_tree(t, Xs)
        return self

    def predict(self, X_df):
        Xs = self._tx(X_df, fit=False)
        lin = np.column_stack([np.ones(len(Xs)), Xs]) @ self.w_
        if self.kind == "linear":
            return lin
        if self.kind == "bagging":
            return 0.25 * lin + 0.75 * np.mean([self._pred_tree(t, Xs) for t in self.trees_], axis=0)
        bp = np.full(len(Xs), self.y_mean_, dtype=float)
        for t in self.trees_:
            bp = bp + self.lr * self._pred_tree(t, Xs)
        return 0.15 * lin + 0.85 * bp
