from __future__ import annotations

import warnings
from typing import Literal

import numpy as np
import pandas as pd
from pydantic import BaseModel, Field

from ..charts.figures import (
    acf_pacf,
    actual_vs_pred,
    confusion_matrix_fig,
    feature_importance,
    forecast_fig,
    residual_panel,
    tree_figure,
)
from ..models import ToolResult
from ..profiling import round_sig
from .helpers import (
    date_series,
    ensure_not_pii,
    fmt,
    numeric,
    numeric_columns,
    pii_names,
    require_column,
    table_dict,
)
from .registry import ToolContext, tool


def _design_matrix(
    df: pd.DataFrame,
    target: str,
    features: list[str] | None,
    *,
    max_features: int = 25,
    exclude: set[str] | None = None,
) -> tuple[pd.DataFrame, pd.Series]:
    require_column(df, target)
    blocked = exclude or set()
    feats = features or [c for c in numeric_columns(df, exclude=[target, *blocked])]
    feats = [f for f in feats if f in df.columns and f != target and f not in blocked][:max_features]
    if not feats:
        raise ValueError("没有可用特征列")
    X = pd.DataFrame(index=df.index)
    for name in feats:
        s = df[name]
        num = pd.to_numeric(s, errors="coerce")
        if num.notna().mean() >= 0.8:
            X[name] = num.fillna(num.median())
        else:
            top = s.astype(str).value_counts().head(12).index
            cleaned = s.where(s.astype(str).isin(top), "other").astype(str)
            dummies = pd.get_dummies(cleaned, prefix=name, drop_first=True, dtype=float)
            X = pd.concat([X, dummies], axis=1)
    y = df[target]
    mask = y.notna() & X.notna().all(axis=1)
    return X.loc[mask], y.loc[mask]


def _numeric_target(y: pd.Series) -> pd.Series:
    return pd.to_numeric(y, errors="coerce")


def resolve_positive_label(y: pd.Series | list, explicit: str | None = None) -> tuple[str, str]:
    """R10-04: single source of truth for the positive class.

    Default is the minority class (imbalanced targets such as 20% churn);
    an explicit ``positive_label`` (real label or its wire alias, already
    resolved by the caller) always wins.  Returns (label, definition).
    """
    s = y if isinstance(y, pd.Series) else pd.Series(list(y))
    s = s.dropna().astype(str)
    values = list(pd.unique(s))
    if explicit is not None and str(explicit).strip():
        text = str(explicit).strip()
        if text not in values:
            raise ValueError(f"positive_label「{text}」不在目标类别中；可选：{', '.join(sorted(values)[:12])}")
        return text, "explicit"
    if len(values) == 2:
        counts = s.value_counts()
        ordered = sorted(values, key=lambda v: (int(counts.get(v, 0)), 0 if v == "1" else 1, v))
        return ordered[0], "minority"
    if "1" in values:
        return "1", "default_binary_flag"
    return (sorted(values)[-1] if values else "1"), "fallback"


def resolve_explicit_positive(ctx: ToolContext, explicit: str | None, values) -> str | None:
    """Resolve an explicit positive label given as real label or wire alias."""
    if explicit is None or not str(explicit).strip():
        return None
    text = str(explicit).strip()
    candidates = {str(v) for v in values}
    if text in candidates:
        return text
    real = ctx.real(text)
    if real in candidates:
        return real
    alias_map = ctx.alias_map
    for raw, alias in getattr(alias_map, "_value_forward", {}).items():
        if (alias == text or raw == text) and raw in candidates:
            return raw
    return text


def _positive_param(p) -> str | None:
    return getattr(p, "positive_label", None) or getattr(p, "positive_class", None)


def _classification_metrics(y_test: pd.Series, pred, proba, classes, positive_label: str | None = None) -> dict:
    """Round-6: imbalance-aware classification metrics (AUC / AP / positive class)."""
    from sklearn.metrics import (
        accuracy_score,
        average_precision_score,
        confusion_matrix,
        f1_score,
        precision_score,
        recall_score,
        roc_auc_score,
    )

    labels = [str(c) for c in classes]
    if len(labels) == 2 or positive_label is not None:
        pos, definition = resolve_positive_label(pd.Series(labels), positive_label)
    elif "1" in labels:
        pos, definition = "1", "default_binary_flag"
    else:
        pos, definition = sorted(labels)[-1], "fallback"
    y_true = y_test.astype(str)
    pred_s = pd.Series(pred, index=y_true.index).astype(str)
    y_bin = (y_true == pos).astype(int).to_numpy()
    out: dict = {
        "accuracy": round_sig(float(accuracy_score(y_true, pred_s))),
        "f1_weighted": round_sig(float(f1_score(y_true, pred_s, average="weighted"))),
        "positive_label": pos,
        "positive_definition": definition,
        "positive_rate": round_sig(float(y_bin.mean()) if y_bin.size else 0.0),
        "support_positive": int(y_bin.sum()),
        "baseline_accuracy": round_sig(float(1.0 - y_bin.mean()) if y_bin.size else 0.0),
    }
    out["accuracy_minus_baseline"] = round_sig(float(out["accuracy"]) - float(out["baseline_accuracy"]))
    pred_bin = (pred_s == pos).astype(int).to_numpy()
    if y_bin.size and len(set(y_bin.tolist())) == 2 and proba is not None:
        idx = labels.index(pos)
        proba_pos = np.asarray(proba[:, idx], dtype=float)
        out["roc_auc"] = round_sig(float(roc_auc_score(y_bin, proba_pos)))
        out["average_precision"] = round_sig(float(average_precision_score(y_bin, proba_pos)))
        out["baseline_ap"] = round_sig(float(y_bin.mean()))
        out["precision_positive"] = round_sig(float(precision_score(y_bin, pred_bin, zero_division=0)))
        out["recall_positive"] = round_sig(float(recall_score(y_bin, pred_bin, zero_division=0)))
        out["f1_positive"] = round_sig(float(f1_score(y_bin, pred_bin, zero_division=0)))
        # Round-7: probability quality (Brier + calibration bins) and threshold
        # trade-off.  With imbalanced targets, a hard 0.5 threshold often hides
        # what the model can actually rank; report both.
        out["brier_score"] = round_sig(float(np.mean((proba_pos - y_bin) ** 2)))
        edges = np.linspace(0.0, 1.0, 6)
        bin_idx = np.clip(np.digitize(proba_pos, edges[1:-1]), 0, 4)
        calibration: list[dict] = []
        for b in range(5):
            sel = bin_idx == b
            n_b = int(sel.sum())
            if n_b:
                calibration.append(
                    {
                        "bin": f"{edges[b]:.1f}-{edges[b + 1]:.1f}",
                        "predicted_mean": round_sig(float(proba_pos[sel].mean())),
                        "observed_rate": round_sig(float(y_bin[sel].mean())),
                        "n": n_b,
                    }
                )
        out["calibration"] = calibration
        thresholds: list[dict] = []
        best_f1: dict | None = None
        for t in (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9):
            pred_t = (proba_pos >= t).astype(int)
            p_t = float(precision_score(y_bin, pred_t, zero_division=0))
            r_t = float(recall_score(y_bin, pred_t, zero_division=0))
            f_t = float(f1_score(y_bin, pred_t, zero_division=0))
            thresholds.append(
                {
                    "threshold": t,
                    "precision": round_sig(p_t),
                    "recall": round_sig(r_t),
                    "f1": round_sig(f_t),
                    "predicted_positive_rate": round_sig(float(pred_t.mean())),
                }
            )
            if best_f1 is None or f_t > float(best_f1["f1"]):
                best_f1 = {
                    "threshold": t,
                    "f1": round_sig(f_t),
                    "precision": round_sig(p_t),
                    "recall": round_sig(r_t),
                }
        out["threshold_analysis"] = thresholds
        out["best_f1"] = best_f1
    out["confusion_matrix"] = confusion_matrix(y_true, pred_s, labels=classes).tolist()
    return out


def _cv_eval(
    X: pd.DataFrame,
    y: pd.Series,
    make_model,
    task: str,
    cv: int,
    pos_label: str | None = None,
    balanced: bool = False,
) -> dict | None:
    """Round-6: optional k-fold cross-validation summary (AUC/AP or R2)."""
    from sklearn.metrics import average_precision_score, r2_score, roc_auc_score
    from sklearn.model_selection import KFold, StratifiedKFold
    from sklearn.utils.class_weight import compute_sample_weight

    n = len(X)
    k = int(cv)
    if task == "classification":
        counts = y.astype(str).value_counts()
        k = min(k, int(counts.min())) if len(counts) else 0
        if k < 2:
            return None
        pos = str(pos_label)
        y_bin = (y.astype(str) == pos).astype(int).to_numpy()
        aucs: list[float] = []
        aps: list[float] = []
        for tr, te in StratifiedKFold(n_splits=k, shuffle=True, random_state=42).split(X, y):
            if len(set(y_bin[te].tolist())) < 2:
                continue
            m = make_model()
            fit_kwargs = {"sample_weight": compute_sample_weight("balanced", y.iloc[tr])} if balanced else {}
            m.fit(X.iloc[tr], y.iloc[tr], **fit_kwargs)
            proba = m.predict_proba(X.iloc[te])
            classes = [str(c) for c in m.classes_]
            idx = classes.index(pos) if pos in classes else len(classes) - 1
            aucs.append(float(roc_auc_score(y_bin[te], proba[:, idx])))
            aps.append(float(average_precision_score(y_bin[te], proba[:, idx])))
        if not aucs:
            return None
        return {
            "cv": k,
            "auc_mean": round_sig(float(np.mean(aucs))),
            "auc_std": round_sig(float(np.std(aucs))),
            "ap_mean": round_sig(float(np.mean(aps))),
            "ap_std": round_sig(float(np.std(aps))),
        }
    k = min(k, n // 10) if n >= 20 else 0
    if k < 2:
        return None
    r2s: list[float] = []
    for tr, te in KFold(n_splits=k, shuffle=True, random_state=42).split(X):
        m = make_model()
        m.fit(X.iloc[tr], y.iloc[tr])
        r2s.append(float(r2_score(y.iloc[te], m.predict(X.iloc[te]))))
    if not r2s:
        return None
    return {"cv": k, "r2_mean": round_sig(float(np.mean(r2s))), "r2_std": round_sig(float(np.std(r2s)))}


def _time_values_for(df: pd.DataFrame, index, time_column: str) -> pd.Series:
    """Parse a time column aligned to the design-matrix index; drop unparseable rows."""
    values = pd.to_datetime(df.loc[index, time_column], errors="coerce", format="mixed")
    if values.notna().mean() < 0.8:
        raise ValueError(f"time_column {time_column} 无法解析为时间；请先用 SQL/清洗处理日期格式")
    return values


def _balanced_sample_weight(y: pd.Series) -> np.ndarray:
    """sklearn 1.9.1 crashes on class_weight='balanced' with string labels in forests;
    compute explicit balanced sample weights instead (works for trees and forests)."""
    from sklearn.utils.class_weight import compute_sample_weight

    return compute_sample_weight("balanced", y)


class RegressionParams(BaseModel):
    target: str
    positive_label: str | None = Field(None, description="正类标签（仅 logit；默认少数类）")
    positive_class: str | None = Field(None, description="positive_label 的别名")
    features: list[str] | None = None
    model_type: Literal["ols", "logit", "ridge", "lasso"] = "ols"
    alpha: float = 1.0
    diagnostics: bool = True


@tool(
    "fit_regression",
    category="model",
    title_zh="回归建模",
    title_en="Regression",
    description=(
        "Fit OLS / logistic / ridge / lasso regression. OLS also returns VIF, Breusch-Pagan, "
        "Durbin-Watson and residual diagnostics charts."
    ),
    params=RegressionParams,
    cost="medium",
    column_fields=("target", "features"),
    produces=("chart", "table", "model"),
)
def fit_regression(ctx: ToolContext, p: RegressionParams) -> ToolResult:
    import statsmodels.api as sm
    from statsmodels.stats.diagnostic import het_breuschpagan
    from statsmodels.stats.outliers_influence import variance_inflation_factor
    from statsmodels.stats.stattools import durbin_watson, jarque_bera

    df = ctx.pdf()
    ensure_not_pii(ctx, p.target)
    X, y_raw = _design_matrix(df, p.target, p.features, exclude=pii_names(ctx))
    if len(X) < 20:
        raise ValueError("有效样本不足（<20）")
    warnings_list: list[str] = []
    artifacts: list[str] = []
    coeff_df = pd.DataFrame()

    if p.model_type in ("ols", "logit"):
        if p.model_type == "logit":
            raw = y_raw.dropna()
            if raw.nunique() != 2:
                raise ValueError("logit 需要二分类目标变量")
            if pd.api.types.is_numeric_dtype(raw):
                y = pd.to_numeric(y_raw, errors="coerce")
            else:
                positive_values = list(pd.unique(raw.astype(str)))
                positive, positive_definition = resolve_positive_label(
                    raw, resolve_explicit_positive(ctx, _positive_param(p), positive_values)
                )
                y = y_raw.map(
                    lambda value: 1.0 if value == positive else (0.0 if pd.notna(value) else np.nan)
                ).astype(float)
        else:
            y = _numeric_target(y_raw)
            if y.nunique(dropna=True) <= 2 and not pd.api.types.is_float_dtype(y_raw):
                raise ValueError("目标变量看起来是分类变量，请使用 logit 或 train_tree")

        mask = y.notna()
        X, y = X.loc[mask], y.loc[mask].astype(float)
        if p.model_type == "logit" and y.nunique() != 2:
            raise ValueError("logit 需要二分类目标")
        Xc = sm.add_constant(X, has_constant="add")
        try:
            model = sm.OLS(y, Xc).fit() if p.model_type == "ols" else sm.Logit(y, Xc).fit(disp=0)
        except (np.linalg.LinAlgError, ValueError) as exc:
            raise ValueError(f"模型拟合失败：{exc}") from exc

        params = model.params
        pvalues = model.pvalues
        tvalues = model.tvalues if p.model_type == "ols" else model.tvalues
        conf = model.conf_int()
        coeff_df = pd.DataFrame(
            {
                "feature": params.index,
                "coef": params.values,
                "std_err": model.bse.reindex(params.index).values,
                "stat": tvalues.values,
                "p_value": pvalues.values,
                "ci_low": conf[0].values,
                "ci_high": conf[1].values,
            }
        )
        if p.model_type == "logit":
            coeff_df["odds_ratio"] = np.exp(coeff_df["coef"])

        diag: dict = {}
        if p.model_type == "ols":
            resid = np.asarray(model.resid, dtype=float)
            fitted = np.asarray(model.fittedvalues, dtype=float)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                bp_stat, bp_p, _, _ = het_breuschpagan(resid, Xc)
                jb_stat, jb_p = jarque_bera(resid)[:2]
            dw = float(durbin_watson(resid))

            vif = []
            values = Xc.to_numpy(dtype=float)
            for i, name in enumerate(Xc.columns):
                if name == "const":
                    continue
                try:
                    v = float(variance_inflation_factor(values, i))
                except (ValueError, ZeroDivisionError):
                    v = float("nan")
                vif.append({"feature": name, "vif": round_sig(v) if np.isfinite(v) else None})
            max_vif = max([v["vif"] for v in vif if v["vif"] is not None], default=None)

            diag = {
                "breusch_pagan_p": round_sig(float(bp_p)),
                "jarque_bera_p": round_sig(float(jb_p)),
                "durbin_watson": round_sig(dw),
                "max_vif": max_vif,
                "condition_number": round_sig(float(model.condition_number)),
            }
            if bp_p < 0.05:
                warnings_list.append("heteroskedasticity: 残差方差不齐，考虑稳健标准误或对 y 做变换")
            if jb_p < 0.05:
                warnings_list.append("non_normal_residuals: 残差非正态，系数显著性可能不可靠")
            if dw < 1.5 or dw > 2.5:
                warnings_list.append("autocorrelation: 残差存在自相关，时序数据请改用时间序列模型")
            if max_vif is not None and max_vif > 10:
                warnings_list.append(f"multicollinearity: 最大 VIF={max_vif}，建议删除或合并共线特征")
            if float(model.condition_number) > 30:
                warnings_list.append("ill_conditioned: 设计矩阵条件数偏高")

            if p.diagnostics and len(resid) >= 10:
                fig = residual_panel(fitted, resid, title="回归残差诊断")
                art = ctx.artifacts.save(
                    dataset_id=ctx.dataset_id,
                    kind="chart",
                    title={"zh": "回归残差诊断（四联图）", "en": "Regression diagnostics (4 panels)"},
                    caption={
                        "zh": "左上：残差应随机散布在 0 附近；右上：点应贴近参考线；右下：残差应近似对称。",
                        "en": "Residuals should scatter randomly around zero and follow the QQ reference line.",
                    },
                    fig=fig,
                    stats=diag,
                )
                artifacts.append(art.id)
                pred_fig = actual_vs_pred(y.to_numpy(), fitted, title="实际值 vs 预测值")
                art2 = ctx.artifacts.save(
                    dataset_id=ctx.dataset_id,
                    kind="chart",
                    title={"zh": "实际值 vs 预测值", "en": "Actual vs predicted"},
                    fig=pred_fig,
                )
                artifacts.append(art2.id)

            r2 = round_sig(float(model.rsquared))
            adj = round_sig(float(model.rsquared_adj))
            f_p = round_sig(float(model.f_pvalue))
            wire = {
                "model": "OLS",
                "n": int(len(X)),
                "features": int(X.shape[1]),
                "r2": r2,
                "adj_r2": adj,
                "f_p_value": f_p,
                "aic": round_sig(float(model.aic)),
                "diagnostics": diag,
                "coefficients": coeff_df.head(10).to_dict("records"),
                "warnings": warnings_list,
            }
            summary = f"OLS: R2={fmt(r2, 3)}, adjR2={fmt(adj, 3)}, n={len(X)}, maxVIF={max_vif}"
        else:
            # Round-7: logit coefficients alone are not evidence of usefulness;
            # report discrimination (AUC/AP) and probability quality (Brier) so
            # a weak model is not presented as a strong risk model.
            from sklearn.metrics import average_precision_score, roc_auc_score

            proba = np.asarray(model.predict(Xc), dtype=float)
            y_bin = (y.to_numpy(dtype=float) > 0.5).astype(int)
            logit_auc = float(roc_auc_score(y_bin, proba)) if y_bin.min() != y_bin.max() else None
            logit_ap = float(average_precision_score(y_bin, proba)) if logit_auc is not None else None
            logit_brier = float(np.mean((proba - y_bin) ** 2))
            if logit_auc is not None and logit_auc < 0.6:
                warnings_list.append(
                    f"weak_discrimination: logit AUC={round_sig(logit_auc)}，区分力有限；"
                    "不要仅凭系数显著性下强结论，请结合 AUC/AP、校准/阈值与基线解读"
                )
            wire = {
                "model": "Logit",
                "n": int(len(X)),
                "positive_label": positive,
                "positive_definition": positive_definition,
                "positive_rate": round_sig(float(y_bin.mean())),
                "pseudo_r2": round_sig(float(model.prsquared)),
                "aic": round_sig(float(model.aic)),
                "llr_p_value": round_sig(float(model.llr_pvalue)),
                "roc_auc": round_sig(logit_auc) if logit_auc is not None else None,
                "average_precision": round_sig(logit_ap) if logit_ap is not None else None,
                "baseline_ap": round_sig(float(y_bin.mean())),
                "brier_score": round_sig(logit_brier),
                "coefficients": coeff_df.head(10).to_dict("records"),
                "warnings": warnings_list,
            }
            summary = (
                f"Logit: pseudoR2={fmt(model.prsquared, 3)}, "
                f"AUC={fmt(logit_auc, 3) if logit_auc is not None else 'n/a'}, "
                f"AP={fmt(logit_ap, 3) if logit_ap is not None else 'n/a'}, n={len(X)}"
            )
    else:
        from sklearn.linear_model import LassoCV, RidgeCV
        from sklearn.model_selection import cross_val_score
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler

        y = _numeric_target(y_raw)
        mask = y.notna()
        X, y = X.loc[mask], y.loc[mask].astype(float)
        estimator = (
            RidgeCV(alphas=np.logspace(-3, 3, 13))
            if p.model_type == "ridge"
            else LassoCV(alphas=np.logspace(-3, 3, 13), max_iter=20000)
        )
        pipe = make_pipeline(StandardScaler(), estimator)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            pipe.fit(X, y)
            scores = cross_val_score(pipe, X, y, cv=min(5, max(2, len(X) // 20)), scoring="r2")
        coefs = pipe.named_steps[estimator.__class__.__name__.lower()].coef_.ravel()
        coeff_df = pd.DataFrame({"feature": X.columns, "coef": coefs}).sort_values(
            "coef", key=lambda s: s.abs(), ascending=False
        )
        best_alpha = float(pipe.named_steps[estimator.__class__.__name__.lower()].alpha_)
        wire = {
            "model": p.model_type,
            "n": int(len(X)),
            "cv_r2_mean": round_sig(float(scores.mean())),
            "cv_r2_std": round_sig(float(scores.std())),
            "alpha": round_sig(best_alpha),
            "coefficients": coeff_df.head(10).to_dict("records"),
        }
        summary = f"{p.model_type}: cv R2={fmt(float(scores.mean()), 3)}, alpha={fmt(best_alpha, 3)}"

    if not coeff_df.empty:
        art = ctx.artifacts.save(
            dataset_id=ctx.dataset_id,
            kind="table",
            title={"zh": "回归系数表", "en": "Regression coefficients"},
            table=table_dict(coeff_df),
        )
        artifacts.append(art.id)

    return ToolResult(
        summary=summary,
        wire=wire,
        ui={"coefficients": coeff_df.to_dict("records")},
        artifacts=artifacts,
    )


# --------------------------------------------------------------------------- tree
class TreeParams(BaseModel):
    target: str
    positive_label: str | None = Field(None, description="正类标签（默认少数类；可用数据卡别名）")
    positive_class: str | None = Field(None, description="positive_label 的别名")
    features: list[str] | None = None
    task: Literal["auto", "classification", "regression"] = "auto"
    max_depth: int = Field(4, ge=1, le=10)
    min_samples_leaf: int = Field(5, ge=1, le=100)
    test_size: float = Field(0.25, ge=0.1, le=0.5)
    class_weight: Literal["none", "balanced"] = Field(
        "none", description="分类类别权重；balanced 用于不平衡目标"
    )
    cv: int = Field(0, ge=0, le=10, description="交叉验证折数；0 关闭")
    split: Literal["random", "time"] = Field(
        "random", description="random=随机分层切分；time=按时间列切分做时间外验证"
    )
    time_column: str | None = Field(None, description="split=time 时必填：时间列")


@tool(
    "train_tree",
    category="model",
    title_zh="决策树",
    title_en="Decision tree",
    description=(
        "Train a decision tree (classification or regression), export readable rules, "
        "feature importance and the tree diagram. Supports class_weight='balanced' for "
        "imbalanced targets, cv>=2 cross-validation and split='time' + time_column for "
        "out-of-time validation; classification metrics include AUC/AP and positive-class scores."
    ),
    params=TreeParams,
    cost="medium",
    column_fields=("target", "features", "time_column"),
    produces=("chart", "table", "model"),
)
def train_tree(ctx: ToolContext, p: TreeParams) -> ToolResult:
    from sklearn.metrics import (
        accuracy_score,
        confusion_matrix,
        f1_score,
        mean_absolute_error,
        mean_squared_error,
        r2_score,
    )
    from sklearn.model_selection import train_test_split
    from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor, export_text

    df = ctx.pdf()
    ensure_not_pii(ctx, p.target)
    X, y_raw = _design_matrix(df, p.target, p.features, exclude=pii_names(ctx))
    if len(X) < 30:
        raise ValueError("有效样本不足（<30）")

    time_values: pd.Series | None = None
    if p.split == "time":
        if not p.time_column:
            raise ValueError("split='time' 需要提供 time_column")
        ensure_not_pii(ctx, p.time_column)
        require_column(df, p.time_column)
        time_values = _time_values_for(df, X.index, p.time_column)
        keep = time_values.notna()
        X = X.loc[keep]
        y_raw = y_raw.loc[keep]
        time_values = time_values.loc[keep]
    use_time = p.split == "time" and time_values is not None

    task = p.task
    if task == "auto":
        is_numeric = pd.api.types.is_numeric_dtype(y_raw)
        task = "classification" if (not is_numeric or y_raw.nunique() <= 2) else "regression"

    stratify = None
    if task == "classification":
        y = y_raw.astype(str)
        counts = y.value_counts()
        if len(counts) > 12:
            raise ValueError("分类目标类别过多（>12），请先合并类别或使用回归模型")
        positive_label, positive_definition = resolve_positive_label(
            y, resolve_explicit_positive(ctx, _positive_param(p), y.unique())
        )
        if use_time:
            order = time_values.sort_values(kind="mergesort").index
            n_test = max(1, int(round(len(X) * p.test_size)))
            test_idx, train_idx = order[-n_test:], order[:-n_test]
            X_train, X_test = X.loc[train_idx], X.loc[test_idx]
            y_train, y_test = y.loc[train_idx], y.loc[test_idx]
        elif counts.min() >= 2:
            stratify = y
            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=p.test_size, random_state=42, stratify=stratify
            )
        else:
            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=p.test_size, random_state=42
            )
        model = DecisionTreeClassifier(
            max_depth=p.max_depth,
            min_samples_leaf=p.min_samples_leaf,
            random_state=42,
        )
    else:
        y = pd.to_numeric(y_raw, errors="coerce")
        mask = y.notna()
        X, y = X.loc[mask], y.loc[mask].astype(float)
        if time_values is not None:
            time_values = time_values.loc[mask]
        if use_time:
            order = time_values.sort_values(kind="mergesort").index
            n_test = max(1, int(round(len(X) * p.test_size)))
            test_idx, train_idx = order[-n_test:], order[:-n_test]
            X_train, X_test = X.loc[train_idx], X.loc[test_idx]
            y_train, y_test = y.loc[train_idx], y.loc[test_idx]
        else:
            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=p.test_size, random_state=42
            )
        model = DecisionTreeRegressor(
            max_depth=p.max_depth, min_samples_leaf=p.min_samples_leaf, random_state=42
        )

    fit_kwargs: dict = {}
    if task == "classification" and p.class_weight == "balanced":
        fit_kwargs["sample_weight"] = _balanced_sample_weight(y_train)
    model.fit(X_train, y_train, **fit_kwargs)
    pred = model.predict(X_test)
    artifacts: list[str] = []
    warnings_list: list[str] = []
    metrics: dict
    model_id: str | None = None

    if task == "classification":
        train_acc = float(model.score(X_train, y_train))
        labels = [str(c) for c in model.classes_]
        cm = confusion_matrix(y_test, pred, labels=model.classes_)
        proba = model.predict_proba(X_test) if hasattr(model, "predict_proba") else None
        metrics = _classification_metrics(y_test, pred, proba, model.classes_, positive_label=positive_label)
        metrics["positive_definition"] = positive_definition
        metrics["train_accuracy"] = round_sig(train_acc)
        acc = float(metrics["accuracy"])
        if train_acc - acc > 0.2:
            warnings_list.append("overfitting: 训练集准确率明显高于测试集，建议减小 max_depth 或增大 min_samples_leaf")
        if "roc_auc" in metrics and float(metrics["roc_auc"]) < 0.55:
            warnings_list.append(
                "weak_discrimination: AUC 接近 0.5，模型区分力有限；不要据此下强结论，先检查特征/泄漏/口径"
            )
        if acc <= float(metrics["baseline_accuracy"]) + 0.01:
            warnings_list.append(
                "accuracy_not_above_baseline: accuracy 未超过多数类基线；不要以 accuracy 作为主要证据，"
                "请改报 AUC/AP/正类召回与阈值分析"
            )
        if int(metrics.get("support_positive", 0)) < 50:
            warnings_list.append("正类 <50：模型仅供风险提示，不可上线或用于决策；请结合 AUC/AP 与正类召回谨慎解读")
        if len(model.classes_) == 2:
            # R12-R4/A-02: retain the exact fitted estimator, split and
            # preprocessing in memory so ROC/PR/calibration can evaluate the
            # trained model instead of fitting a second, different model.
            pos_idx = list(model.classes_).index(positive_label)
            y_test_bin = (y_test.astype(str) == positive_label).astype(int)
            try:
                dataset_version = ctx.store.version(ctx.dataset_id)
            except Exception:
                dataset_version = ""
            model_id = ctx.artifacts.save_model_state(
                dataset_id=ctx.dataset_id,
                run_id=ctx.run_id,
                kind="tree_binary",
                dataset_version=dataset_version,
                target=p.target,
                requested_features=list(p.features) if p.features is not None else None,
                feature_columns=list(X.columns),
                max_depth=p.max_depth,
                min_samples_leaf=p.min_samples_leaf,
                test_size=p.test_size,
                split=p.split,
                time_column=p.time_column if use_time else None,
                class_weight=p.class_weight,
                estimator=model,
                X=X,
                y_binary=(y == positive_label).astype(int),
                X_test=X_test,
                y_test=y_test_bin,
                y_test_raw=y_test,
                test_proba=proba[:, pos_idx],
                positive_label=positive_label,
                positive_definition=positive_definition,
                n_train=int(len(X_train)),
                n_test=int(len(X_test)),
                n_total=int(len(X)),
            )
        art = ctx.artifacts.save(
            dataset_id=ctx.dataset_id,
            kind="chart",
            title={"zh": "混淆矩阵", "en": "Confusion matrix"},
            fig=confusion_matrix_fig(cm, labels, title="混淆矩阵"),
            stats={"accuracy": round_sig(acc)},
        )
        artifacts.append(art.id)
    else:
        rmse = float(np.sqrt(mean_squared_error(y_test, pred)))
        mae = float(mean_absolute_error(y_test, pred))
        r2 = float(r2_score(y_test, pred))
        train_r2 = float(model.score(X_train, y_train))
        metrics = {"r2": round_sig(r2), "rmse": round_sig(rmse), "mae": round_sig(mae), "train_r2": round_sig(train_r2)}
        if train_r2 - r2 > 0.25:
            warnings_list.append("overfitting: 训练集 R² 明显高于测试集")
        art = ctx.artifacts.save(
            dataset_id=ctx.dataset_id,
            kind="chart",
            title={"zh": "实际值 vs 预测值（决策树）", "en": "Actual vs predicted (tree)"},
            fig=actual_vs_pred(y_test.to_numpy(), pred, title="实际值 vs 预测值"),
        )
        artifacts.append(art.id)

    cv_result = None
    if p.cv and p.cv >= 2:
        if use_time:
            warnings_list.append("按时间切分时跳过随机交叉验证；时间外验证由切分体现。")
        elif task == "classification":
            pos_label = positive_label
            cv_result = _cv_eval(
                X,
                y,
                lambda: DecisionTreeClassifier(
                    max_depth=p.max_depth,
                    min_samples_leaf=p.min_samples_leaf,
                    random_state=42,
                ),
                "classification",
                p.cv,
                pos_label,
                balanced=(p.class_weight == "balanced"),
            )
            if cv_result is None:
                warnings_list.append("类别样本不足，未执行交叉验证。")
        else:
            cv_result = _cv_eval(
                X,
                y,
                lambda: DecisionTreeRegressor(
                    max_depth=p.max_depth, min_samples_leaf=p.min_samples_leaf, random_state=42
                ),
                "regression",
                p.cv,
            )
            if cv_result is None:
                warnings_list.append("样本不足，未执行交叉验证。")

    importance = pd.DataFrame(
        {"feature": X.columns, "importance": model.feature_importances_}
    ).sort_values("importance", ascending=False)
    top_importance = importance.head(10).to_dict("records")

    tree_art = ctx.artifacts.save(
        dataset_id=ctx.dataset_id,
        kind="chart",
        title={"zh": "决策树结构", "en": "Decision tree"},
        caption={
            "zh": "每个节点显示分裂条件；叶节点显示样本量与预测值。",
            "en": "Each node shows the split rule; leaves show sample count and prediction.",
        },
        fig=tree_figure(model, list(X.columns), title="决策树结构"),
        stats={"depth": int(model.get_depth())},
    )
    artifacts.append(tree_art.id)

    imp_art = ctx.artifacts.save(
        dataset_id=ctx.dataset_id,
        kind="chart",
        title={"zh": "特征重要性", "en": "Feature importance"},
        fig=feature_importance(
            importance["feature"].tolist(), importance["importance"].tolist(), title="特征重要性"
        ),
    )
    artifacts.append(imp_art.id)

    rules = export_text(model, feature_names=list(X.columns), max_depth=p.max_depth)
    rules = "\n".join(rules.splitlines()[:30])[:900]

    table_art = ctx.artifacts.save(
        dataset_id=ctx.dataset_id,
        kind="table",
        title={"zh": "特征重要性", "en": "Feature importance"},
        table=table_dict(importance),
    )
    artifacts.append(table_art.id)

    wire = {
        "task": task,
        "target": p.target,
        "n_train": int(len(X_train)),
        "n_test": int(len(X_test)),
        "split": "time" if use_time else "random",
        "time_column": p.time_column if use_time else None,
        "class_weight": p.class_weight if task == "classification" else None,
        "cv": cv_result,
        "max_depth": int(model.get_depth()),
        "leaves": int(model.get_n_leaves()),
        "metrics": metrics,
        "top_features": top_importance[:8],
        "rules_preview": rules,
        "warnings": warnings_list,
    }
    if model_id is not None:
        wire["model_id"] = model_id
    if task == "classification":
        wire["positive_label"] = metrics.get("positive_label")
        wire["positive_rate"] = metrics.get("positive_rate")
        wire["positive_definition"] = metrics.get("positive_definition")
        key_metric = metrics.get("roc_auc", metrics.get("accuracy"))
        key_name = "auc" if "roc_auc" in metrics else "accuracy"
    else:
        key_metric = metrics.get("r2")
        key_name = "R2"
    summary = f"decision tree ({task}): {key_name}={fmt(key_metric, 3)}, depth={model.get_depth()}, leaves={model.get_n_leaves()}"
    return ToolResult(
        summary=summary,
        wire=wire,
        ui={"importance": top_importance, "rules": rules, "metrics": metrics},
        artifacts=artifacts,
    )


# --------------------------------------------------------------------------- time series
class TimeSeriesParams(BaseModel):
    time_column: str
    value_column: str
    model: Literal["auto", "arima", "ets"] = "auto"
    horizon: int = Field(12, ge=1, le=60)
    seasonal_period: int | None = Field(None, ge=2, le=365)
    aggregate: Literal["mean", "sum"] = "mean"


@tool(
    "train_timeseries",
    category="model",
    title_zh="时间序列预测",
    title_en="Time series",
    description=(
        "Decompose-free ARIMA/SARIMA or ETS forecast with 95% interval, ADF stationarity test, "
        "ACF/PACF and backtest error. Aggregates multiple rows per timestamp."
    ),
    params=TimeSeriesParams,
    cost="high",
    column_fields=("time_column", "value_column"),
    produces=("chart", "model"),
)
def train_timeseries(ctx: ToolContext, p: TimeSeriesParams) -> ToolResult:
    from statsmodels.tsa.arima.model import ARIMA
    from statsmodels.tsa.holtwinters import ExponentialSmoothing
    from statsmodels.tsa.statespace.sarimax import SARIMAX
    from statsmodels.tsa.stattools import adfuller

    df = ctx.pdf()
    ensure_not_pii(ctx, p.time_column, p.value_column)
    frame = pd.DataFrame(
        {"t": date_series(df, p.time_column), "v": numeric(df, p.value_column, allow_partial=True)}
    ).dropna()
    if frame.empty:
        raise ValueError("时间列与数值列没有有效的成对数据")

    series = frame.groupby("t")["v"].agg(p.aggregate).sort_index()
    series = series[~series.index.duplicated(keep="last")]
    if len(series) < 24:
        raise ValueError(f"时间点不足（{len(series)}），至少需要 24 个")

    freq = None
    try:
        freq = pd.infer_freq(series.index)
    except (ValueError, TypeError):
        freq = None
    if freq is None:
        diffs = pd.Series(series.index).diff().dt.days.dropna()
        median_gap = float(diffs.median()) if not diffs.empty else 30.0
        if median_gap <= 1.5:
            freq = "D"
        elif median_gap <= 8:
            freq = "W"
        elif median_gap <= 32:
            freq = "MS"
        elif median_gap <= 95:
            freq = "QS"
        else:
            freq = "YS"
    full_index = pd.date_range(series.index[0], series.index[-1], freq=freq)
    series = series.reindex(full_index).interpolate(limit_direction="both").dropna()
    if len(series) > 3000:
        series = series.iloc[-3000:]
    series.index = pd.DatetimeIndex(series.index, freq=freq)

    adf_p = float(adfuller(series.to_numpy(), autolag="AIC", result_object=False)[1])
    d = 0 if adf_p < 0.05 else 1
    if d == 1:
        diff = series.diff().dropna()
        if len(diff) > 20 and float(adfuller(diff.to_numpy(), autolag="AIC", result_object=False)[1]) > 0.05:
            d = 2

    artifacts: list[str] = []
    warnings_list: list[str] = []
    order: tuple[int, int, int] | None = None
    seasonal_order: tuple[int, int, int, int] | None = None
    aic = None
    fitted_model = None
    model_name = ""

    if p.model == "ets":
        seasonal = "add" if p.seasonal_period and len(series) >= 2 * p.seasonal_period else None
        try:
            fitted_model = ExponentialSmoothing(
                series,
                trend="add",
                seasonal=seasonal,
                seasonal_periods=p.seasonal_period if seasonal else None,
                initialization_method="estimated",
            ).fit(optimized=True)
            model_name = "ETS"
            aic = round_sig(float(fitted_model.aic)) if hasattr(fitted_model, "aic") else None
        except (ValueError, np.linalg.LinAlgError) as exc:
            raise ValueError(f"ETS 拟合失败：{exc}") from exc
    else:
        best = None
        for pp in range(0, 3):
            for qq in range(0, 3):
                try:
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore")
                        if p.seasonal_period and len(series) >= 2 * p.seasonal_period + 8:
                            model = SARIMAX(
                                series,
                                order=(pp, d, qq),
                                seasonal_order=(1, 0, 1, p.seasonal_period),
                                enforce_stationarity=False,
                                enforce_invertibility=False,
                            )
                            res = model.fit(disp=False, maxiter=60)
                        else:
                            model = ARIMA(series, order=(pp, d, qq), enforce_stationarity=False)
                            res = model.fit()
                    if np.isfinite(res.aic) and (best is None or res.aic < best[0]):
                        best = (float(res.aic), (pp, d, qq), res)
                except (ValueError, np.linalg.LinAlgError):
                    continue
        if best is None:
            raise ValueError("ARIMA 未能收敛，请尝试 ETS 或减少数据量")
        aic, order, fitted_model = best
        model_name = "SARIMA" if p.seasonal_period and len(series) >= 2 * p.seasonal_period + 8 else "ARIMA"
        seasonal_order = (1, 0, 1, p.seasonal_period) if model_name == "SARIMA" else None

    if p.model == "ets":
        forecast_values = np.asarray(fitted_model.forecast(p.horizon), dtype=float)
        resid_std = float(np.std(fitted_model.resid, ddof=1))
        z = 1.96
        lower = forecast_values - z * resid_std
        upper = forecast_values + z * resid_std
        future_index = pd.date_range(series.index[-1], periods=p.horizon + 1, freq=freq)[1:]
    else:
        fc = fitted_model.get_forecast(steps=p.horizon)
        forecast_values = np.asarray(fc.predicted_mean, dtype=float)
        conf = np.asarray(fc.conf_int(alpha=0.05), dtype=float)
        lower, upper = conf[:, 0], conf[:, 1]
        future_index = pd.date_range(series.index[-1], periods=p.horizon + 1, freq=freq)[1:]

    if len(forecast_values) != len(future_index):
        future_index = future_index[: len(forecast_values)]

    history_tail = series.iloc[-200:]
    fig = forecast_fig(
        [d.strftime("%Y-%m-%d") for d in history_tail.index],
        history_tail.to_numpy(),
        [d.strftime("%Y-%m-%d") for d in future_index],
        forecast_values,
        lower=lower,
        upper=upper,
        title=f"{model_name} 预测（{p.value_column}）",
        x_title="时间",
        y_title=p.value_column,
    )
    art = ctx.artifacts.save(
        dataset_id=ctx.dataset_id,
        kind="chart",
        title={"zh": f"{model_name} 预测", "en": f"{model_name} forecast"},
        caption={"zh": "阴影为 95% 预测区间；区间随预测步长变宽。", "en": "Shaded area is the 95% prediction interval."},
        fig=fig,
        stats={"adf_p": round_sig(adf_p), "horizon": p.horizon},
    )
    artifacts.append(art.id)

    acf_art = ctx.artifacts.save(
        dataset_id=ctx.dataset_id,
        kind="chart",
        title={"zh": "ACF / PACF", "en": "ACF / PACF"},
        fig=acf_pacf(series.to_numpy(), title="自相关 / 偏自相关", lags=min(40, len(series) // 2 - 1)),
    )
    artifacts.append(acf_art.id)

    # simple holdout backtest
    mape = None
    try:
        holdout = max(3, min(p.horizon, len(series) // 5))
        train, test = series.iloc[:-holdout], series.iloc[-holdout:]
        if p.model == "ets":
            seasonal = "add" if p.seasonal_period and len(train) >= 2 * p.seasonal_period else None
            bt = ExponentialSmoothing(
                train,
                trend="add",
                seasonal=seasonal,
                seasonal_periods=p.seasonal_period if seasonal else None,
                initialization_method="estimated",
            ).fit(optimized=True)
            preds = np.asarray(bt.forecast(holdout), dtype=float)
        else:
            if seasonal_order:
                bt = SARIMAX(
                    train,
                    order=order,
                    seasonal_order=seasonal_order,
                    enforce_stationarity=False,
                    enforce_invertibility=False,
                ).fit(disp=False, maxiter=60)
            else:
                bt = ARIMA(train, order=order, enforce_stationarity=False).fit()
            preds = np.asarray(bt.get_forecast(steps=holdout).predicted_mean, dtype=float)
        actual = test.to_numpy()
        denom = np.where(actual == 0, np.nan, actual)
        mape = float(np.nanmean(np.abs((actual - preds) / denom)) * 100)
    except (ValueError, np.linalg.LinAlgError):
        warnings_list.append("backtest_failed: 回测未能完成")

    preview = [
        {"time": d.strftime("%Y-%m-%d"), "forecast": round_sig(float(v))}
        for d, v in list(zip(future_index, forecast_values, strict=False))[:3]
    ]
    wire = {
        "model": model_name,
        "order": list(order) if order else None,
        "seasonal_order": list(seasonal_order) if seasonal_order else None,
        "n": int(len(series)),
        "freq": freq,
        "adf_p_value": round_sig(adf_p),
        "differencing": d,
        "aic": round_sig(aic) if aic is not None else None,
        "horizon": p.horizon,
        "forecast_preview": preview,
        "backtest_mape_pct": round_sig(mape) if mape is not None else None,
        "warnings": warnings_list,
    }
    summary = (
        f"{model_name}: ADF p={fmt(adf_p, 3)}, d={d}, AIC={fmt(aic, 4)}, "
        f"MAPE={fmt(mape, 3)}%, horizon={p.horizon}"
    )
    return ToolResult(summary=summary, wire=wire, ui={"forecast": preview}, artifacts=artifacts)


# --------------------------------------------------------------------------- clustering
class ClusterParams(BaseModel):
    features: list[str] | None = None
    k: int | None = Field(None, ge=2, le=12)
    standardize: bool = True


@tool(
    "cluster",
    category="model",
    title_zh="聚类分析",
    title_en="Clustering",
    description="KMeans clustering with automatic k selection by silhouette, PCA scatter and cluster profiles.",
    params=ClusterParams,
    cost="medium",
    column_fields=("features",),
    produces=("chart", "table"),
)
def cluster(ctx: ToolContext, p: ClusterParams) -> ToolResult:
    from sklearn.cluster import KMeans
    from sklearn.decomposition import PCA
    from sklearn.metrics import silhouette_score
    from sklearn.preprocessing import StandardScaler

    df = ctx.pdf()
    cols = p.features or numeric_columns(df)
    cols = [c for c in cols if c in df.columns and c not in pii_names(ctx)]
    if len(cols) < 2:
        raise ValueError("至少需要 2 个数值特征")
    numeric_df = df[cols].apply(pd.to_numeric, errors="coerce")
    numeric_df = numeric_df.dropna()
    if len(numeric_df) < 30:
        raise ValueError("有效样本不足（<30）")
    if len(numeric_df) > 50_000:
        numeric_df = numeric_df.sample(50_000, random_state=42)

    X = numeric_df.to_numpy(dtype=float)
    if p.standardize:
        X = StandardScaler().fit_transform(X)

    k = p.k
    if k is None:
        best_k, best_score = 2, -1.0
        for candidate in range(2, 9):
            labels = KMeans(n_clusters=candidate, n_init=10, random_state=42).fit_predict(X)
            if len(set(labels)) < 2:
                continue
            score = float(silhouette_score(X, labels))
            if score > best_score:
                best_k, best_score = candidate, score
        k = best_k

    model = KMeans(n_clusters=k, n_init=10, random_state=42)
    labels = model.fit_predict(X)
    score = float(silhouette_score(X, labels)) if len(set(labels)) > 1 else 0.0
    sizes = pd.Series(labels).value_counts().sort_index().to_dict()

    prof = numeric_df.copy()
    prof["cluster"] = labels
    profile = prof.groupby("cluster").mean().round(4)
    profile["n"] = prof.groupby("cluster").size()

    pca = PCA(n_components=2)
    coords = pca.fit_transform(X)
    fig = go_cluster_scatter(coords, labels)
    art = ctx.artifacts.save(
        dataset_id=ctx.dataset_id,
        kind="chart",
        title={"zh": f"聚类结果（k={k}，PCA 投影）", "en": f"Clusters (k={k}, PCA projection)"},
        caption={
            "zh": f"轮廓系数 {score:.3f}；二维投影仅用于展示，聚类在高维空间完成。",
            "en": f"Silhouette {score:.3f}; projection shown for display only.",
        },
        fig=fig,
        stats={"k": k, "silhouette": round_sig(score)},
    )

    importance = (
        prof.drop(columns=["cluster"])
        .groupby(prof["cluster"])
        .mean()
        .sub(prof.drop(columns=["cluster"]).mean())
    )
    top_features = []
    for c in profile.index:
        row = importance.loc[c].abs().sort_values(ascending=False).head(3)
        top_features.append(
            {"cluster": int(c), "n": int(sizes.get(c, 0)), "features": [str(x) for x in row.index]}
        )

    table_art = ctx.artifacts.save(
        dataset_id=ctx.dataset_id,
        kind="table",
        title={"zh": "聚类画像", "en": "Cluster profiles"},
        table=table_dict(profile.reset_index()),
    )

    wire = {
        "k": int(k),
        "silhouette": round_sig(score),
        "n": int(len(numeric_df)),
        "cluster_sizes": {str(kk): int(vv) for kk, vv in sizes.items()},
        "profile": profile.reset_index().round(4).to_dict("records"),
        "distinguishing_features": top_features,
        "note": "聚类结果依赖标准化与特征选择，建议结合业务解释",
    }
    summary = f"KMeans k={k}, silhouette={fmt(score, 3)}, n={len(numeric_df)}"
    return ToolResult(
        summary=summary,
        wire=wire,
        ui={"profile": profile.reset_index().to_dict("records")},
        artifacts=[art.id, table_art.id],
    )


def go_cluster_scatter(coords: np.ndarray, labels: np.ndarray):
    import plotly.graph_objects as go

    from ..charts.theme import PALETTE, apply

    fig = go.Figure()
    for i, label in enumerate(sorted(set(labels.tolist()))):
        mask = labels == label
        fig.add_trace(
            go.Scatter(
                x=coords[mask, 0],
                y=coords[mask, 1],
                mode="markers",
                name=f"簇 {label}",
                marker={"size": 7, "opacity": 0.7, "color": PALETTE[i % len(PALETTE)]},
            )
        )
    apply(fig, title="PCA 聚类散点", x_title="PC1", y_title="PC2", showlegend=True)
    return fig


# --------------------------------------------------------------------------- neural network
class MlpParams(BaseModel):
    target: str
    positive_label: str | None = Field(None, description="正类标签（默认少数类；可用数据卡别名）")
    positive_class: str | None = Field(None, description="positive_label 的别名")
    features: list[str] | None = None
    task: Literal["auto", "classification", "regression"] = "auto"
    hidden: list[int] = Field([32, 16], description="Hidden layer sizes, e.g. [32, 16]")
    alpha: float = Field(1e-3, ge=0)
    max_iter: int = Field(400, ge=50, le=2000)


@tool(
    "train_mlp",
    category="model",
    title_zh="神经网络（MLP）",
    title_en="Neural network (MLP)",
    description=(
        "Train a scikit-learn multilayer perceptron for classification or regression, "
        "with learning curve and evaluation charts. Suitable for tabular data."
    ),
    params=MlpParams,
    cost="high",
    column_fields=("target", "features"),
    produces=("chart", "model"),
)
def train_mlp(ctx: ToolContext, p: MlpParams) -> ToolResult:
    import plotly.graph_objects as go
    from sklearn.metrics import accuracy_score, confusion_matrix, mean_squared_error, r2_score
    from sklearn.model_selection import train_test_split
    from sklearn.neural_network import MLPClassifier, MLPRegressor
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    from ..charts.theme import base_layout

    df = ctx.pdf()
    ensure_not_pii(ctx, p.target)
    X, y_raw = _design_matrix(df, p.target, p.features, exclude=pii_names(ctx))
    if len(X) < 50:
        raise ValueError("有效样本不足（<50），不建议使用神经网络")

    task = p.task
    if task == "auto":
        task = "classification" if (not pd.api.types.is_numeric_dtype(y_raw) or y_raw.nunique() <= 2) else "regression"

    hidden = tuple(int(h) for h in p.hidden if int(h) > 0) or (32, 16)
    layers = " → ".join(str(h) for h in hidden)
    artifacts: list[str] = []
    warnings_list: list[str] = []

    if task == "classification":
        y = y_raw.astype(str)
        positive_label, positive_definition = resolve_positive_label(
            y, resolve_explicit_positive(ctx, _positive_param(p), y.unique())
        )
        stratify = y if y.value_counts().min() >= 2 else None
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.25, random_state=42, stratify=stratify
        )
        model = make_pipeline(
            StandardScaler(),
            MLPClassifier(
                hidden_layer_sizes=hidden,
                alpha=p.alpha,
                max_iter=p.max_iter,
                early_stopping=True,
                random_state=42,
            ),
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model.fit(X_train, y_train)
        pred = model.predict(X_test)
        acc = float(accuracy_score(y_test, pred))
        train_acc = float(model.score(X_train, y_train))
        metrics = {
            "accuracy": round_sig(acc),
            "train_accuracy": round_sig(train_acc),
            "positive_label": positive_label,
            "positive_definition": positive_definition,
            "positive_rate": round_sig(float(np.mean(y_test.astype(str) == positive_label))),
        }
        if train_acc - acc > 0.15:
            warnings_list.append("overfitting: 训练集准确率明显高于测试集，建议增大 alpha 或减少隐藏层")
        art = ctx.artifacts.save(
            dataset_id=ctx.dataset_id,
            kind="chart",
            title={"zh": "神经网络混淆矩阵", "en": "MLP confusion matrix"},
            fig=confusion_matrix_fig(
                confusion_matrix(y_test, pred, labels=sorted(set(y))),
                sorted(set(y)),
                title="混淆矩阵",
            ),
        )
        artifacts.append(art.id)
        key = "accuracy"
        key_value = acc
    else:
        y = pd.to_numeric(y_raw, errors="coerce")
        mask = y.notna()
        X, y = X.loc[mask], y.loc[mask].astype(float)
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42)
        model = make_pipeline(
            StandardScaler(),
            MLPRegressor(
                hidden_layer_sizes=hidden,
                alpha=p.alpha,
                max_iter=p.max_iter,
                early_stopping=True,
                random_state=42,
            ),
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model.fit(X_train, y_train)
        pred = model.predict(X_test)
        r2 = float(r2_score(y_test, pred))
        rmse = float(np.sqrt(mean_squared_error(y_test, pred)))
        train_r2 = float(model.score(X_train, y_train))
        metrics = {"r2": round_sig(r2), "rmse": round_sig(rmse), "train_r2": round_sig(train_r2)}
        if train_r2 - r2 > 0.2:
            warnings_list.append("overfitting: 训练集 R² 明显高于测试集")
        art = ctx.artifacts.save(
            dataset_id=ctx.dataset_id,
            kind="chart",
            title={"zh": "神经网络 实际 vs 预测", "en": "MLP actual vs predicted"},
            fig=actual_vs_pred(y_test.to_numpy(), pred, title="实际值 vs 预测值"),
        )
        artifacts.append(art.id)
        key = "r2"
        key_value = r2

    mlp = model[-1]
    loss_curve = list(getattr(mlp, "loss_curve_", []))
    if loss_curve:
        fig = go.Figure(
            go.Scatter(
                x=list(range(1, len(loss_curve) + 1)),
                y=loss_curve,
                mode="lines",
                line={"color": "#5B8DEF", "width": 2},
            )
        )
        fig.update_layout(**base_layout(title="训练损失曲线", x_title="迭代轮次", y_title="Loss", height=340))
        art = ctx.artifacts.save(
            dataset_id=ctx.dataset_id,
            kind="chart",
            title={"zh": "神经网络训练损失", "en": "MLP training loss"},
            caption={"zh": "损失应持续下降并趋于平稳；若测试集提前变差则为过拟合。", "en": "Loss should decrease and plateau."},
            fig=fig,
            stats={"epochs": len(loss_curve), "final_loss": round_sig(float(loss_curve[-1]))},
        )
        artifacts.append(art.id)

    wire = {
        "task": task,
        "architecture": layers,
        "n_train": int(len(X_train)),
        "n_test": int(len(X_test)),
        "metrics": metrics,
        "epochs": len(loss_curve),
        "final_loss": round_sig(float(loss_curve[-1])) if loss_curve else None,
        "warnings": warnings_list,
    }
    if task == "classification":
        # T7-F3: mirror the same positive-class fields exposed by the other
        # classification trainers at the top level of the wire payload.
        wire["positive_label"] = metrics.get("positive_label")
        wire["positive_definition"] = metrics.get("positive_definition")
        wire["positive_rate"] = metrics.get("positive_rate")
    summary = f"MLP({layers}) {task}: {key}={fmt(key_value, 3)}, epochs={len(loss_curve)}"
    return ToolResult(summary=summary, wire=wire, ui={"metrics": metrics}, artifacts=artifacts)


# --------------------------------------------------------------------------- random forest
class ForestParams(BaseModel):
    target: str
    positive_label: str | None = Field(None, description="正类标签（默认少数类；可用数据卡别名）")
    positive_class: str | None = Field(None, description="positive_label 的别名")
    features: list[str] | None = None
    task: Literal["auto", "classification", "regression"] = "auto"
    n_estimators: int = Field(200, ge=10, le=1000)
    max_depth: int | None = Field(6, ge=1, le=30)
    min_samples_leaf: int = Field(3, ge=1, le=100)
    test_size: float = Field(0.25, ge=0.1, le=0.5)
    class_weight: Literal["none", "balanced"] = Field(
        "none", description="分类类别权重；balanced 用于不平衡目标"
    )
    cv: int = Field(0, ge=0, le=10, description="交叉验证折数；0 关闭")
    split: Literal["random", "time"] = Field(
        "random", description="random=随机分层切分；time=按时间列切分做时间外验证"
    )
    time_column: str | None = Field(None, description="split=time 时必填：时间列")


@tool(
    "train_forest",
    category="model",
    title_zh="随机森林",
    title_en="Random forest",
    description=(
        "Train a random forest for classification or regression. Returns test metrics (AUC/AP and "
        "positive-class scores for classification), OOB score, feature importance and evaluation "
        "charts. Supports class_weight='balanced', cv>=2 cross-validation and split='time' + "
        "time_column for out-of-time validation."
    ),
    params=ForestParams,
    cost="high",
    column_fields=("target", "features", "time_column"),
    produces=("chart", "table", "model"),
)
def train_forest(ctx: ToolContext, p: ForestParams) -> ToolResult:
    from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
    from sklearn.metrics import (
        accuracy_score,
        confusion_matrix,
        f1_score,
        mean_absolute_error,
        mean_squared_error,
        r2_score,
    )
    from sklearn.model_selection import train_test_split

    df = ctx.pdf()
    ensure_not_pii(ctx, p.target)
    X, y_raw = _design_matrix(df, p.target, p.features, exclude=pii_names(ctx))
    if len(X) < 50:
        raise ValueError("有效样本不足（<50）")

    time_values: pd.Series | None = None
    if p.split == "time":
        if not p.time_column:
            raise ValueError("split='time' 需要提供 time_column")
        ensure_not_pii(ctx, p.time_column)
        require_column(df, p.time_column)
        time_values = _time_values_for(df, X.index, p.time_column)
        keep = time_values.notna()
        X = X.loc[keep]
        y_raw = y_raw.loc[keep]
        time_values = time_values.loc[keep]
    use_time = p.split == "time" and time_values is not None

    task = p.task
    if task == "auto":
        task = (
            "classification"
            if (not pd.api.types.is_numeric_dtype(y_raw) or y_raw.nunique() <= 2)
            else "regression"
        )

    artifacts: list[str] = []
    warnings_list: list[str] = []
    oob_score = None

    if task == "classification":
        y = y_raw.astype(str)
        counts = y.value_counts()
        if len(counts) > 12:
            raise ValueError("分类目标类别过多（>12），请先合并类别")
        positive_label, positive_definition = resolve_positive_label(
            y, resolve_explicit_positive(ctx, _positive_param(p), y.unique())
        )
        if use_time:
            order = time_values.sort_values(kind="mergesort").index
            n_test = max(1, int(round(len(X) * p.test_size)))
            test_idx, train_idx = order[-n_test:], order[:-n_test]
            X_train, X_test = X.loc[train_idx], X.loc[test_idx]
            y_train, y_test = y.loc[train_idx], y.loc[test_idx]
        else:
            stratify = y if counts.min() >= 2 else None
            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=p.test_size, random_state=42, stratify=stratify
            )
        model = RandomForestClassifier(
            n_estimators=p.n_estimators,
            max_depth=p.max_depth,
            min_samples_leaf=p.min_samples_leaf,
            random_state=42,
            n_jobs=-1,
            oob_score=len(X) >= 200,
        )
        fit_kwargs = {}
        if p.class_weight == "balanced":
            fit_kwargs["sample_weight"] = _balanced_sample_weight(y_train)
        model.fit(X_train, y_train, **fit_kwargs)
        pred = model.predict(X_test)
        train_accuracy = float(model.score(X_train, y_train))
        proba = model.predict_proba(X_test) if hasattr(model, "predict_proba") else None
        metrics = _classification_metrics(y_test, pred, proba, model.classes_, positive_label=positive_label)
        metrics["positive_definition"] = positive_definition
        metrics["train_accuracy"] = round_sig(train_accuracy)
        accuracy = float(metrics["accuracy"])
        if train_accuracy - accuracy > 0.15:
            warnings_list.append("overfitting: 训练集准确率明显高于测试集，建议减小 max_depth 或增大 min_samples_leaf")
        if "roc_auc" in metrics and float(metrics["roc_auc"]) < 0.55:
            warnings_list.append(
                "weak_discrimination: AUC 接近 0.5，模型区分力有限；不要据此下强结论，先检查特征/泄漏/口径"
            )
        if accuracy <= float(metrics["baseline_accuracy"]) + 0.01:
            warnings_list.append(
                "accuracy_not_above_baseline: accuracy 未超过多数类基线；不要以 accuracy 作为主要证据，"
                "请改报 AUC/AP/正类召回与阈值分析"
            )
        if int(metrics.get("support_positive", 0)) < 50:
            warnings_list.append("正类 <50：模型仅供风险提示，不可上线或用于决策；请结合 AUC/AP 与正类召回谨慎解读")
        labels = [str(c) for c in model.classes_]
        cm = confusion_matrix(y_test, pred, labels=model.classes_)
        art = ctx.artifacts.save(
            dataset_id=ctx.dataset_id,
            kind="chart",
            title={"zh": "随机森林混淆矩阵", "en": "Random forest confusion matrix"},
            fig=confusion_matrix_fig(cm, labels, title="混淆矩阵"),
            stats={"accuracy": round_sig(accuracy)},
        )
        artifacts.append(art.id)
    else:
        y = pd.to_numeric(y_raw, errors="coerce")
        mask = y.notna()
        X, y = X.loc[mask], y.loc[mask].astype(float)
        if time_values is not None:
            time_values = time_values.loc[mask]
        if use_time:
            order = time_values.sort_values(kind="mergesort").index
            n_test = max(1, int(round(len(X) * p.test_size)))
            test_idx, train_idx = order[-n_test:], order[:-n_test]
            X_train, X_test = X.loc[train_idx], X.loc[test_idx]
            y_train, y_test = y.loc[train_idx], y.loc[test_idx]
        else:
            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=p.test_size, random_state=42
            )
        model = RandomForestRegressor(
            n_estimators=p.n_estimators,
            max_depth=p.max_depth,
            min_samples_leaf=p.min_samples_leaf,
            random_state=42,
            n_jobs=-1,
            oob_score=len(X) >= 200,
        )
        model.fit(X_train, y_train)
        pred = model.predict(X_test)
        rmse = float(np.sqrt(mean_squared_error(y_test, pred)))
        mae = float(mean_absolute_error(y_test, pred))
        r2 = float(r2_score(y_test, pred))
        train_r2 = float(model.score(X_train, y_train))
        metrics = {
            "r2": round_sig(r2),
            "rmse": round_sig(rmse),
            "mae": round_sig(mae),
            "train_r2": round_sig(train_r2),
        }
        if train_r2 - r2 > 0.2:
            warnings_list.append("overfitting: 训练集 R² 明显高于测试集")
        art = ctx.artifacts.save(
            dataset_id=ctx.dataset_id,
            kind="chart",
            title={"zh": "随机森林 实际 vs 预测", "en": "Random forest actual vs predicted"},
            fig=actual_vs_pred(y_test.to_numpy(), pred, title="实际值 vs 预测值"),
        )
        artifacts.append(art.id)

    cv_result = None
    if p.cv and p.cv >= 2:
        if use_time:
            warnings_list.append("按时间切分时跳过随机交叉验证；时间外验证由切分体现。")
        elif task == "classification":
            pos_label = positive_label
            cv_result = _cv_eval(
                X,
                y,
                lambda: RandomForestClassifier(
                    n_estimators=p.n_estimators,
                    max_depth=p.max_depth,
                    min_samples_leaf=p.min_samples_leaf,
                    random_state=42,
                    n_jobs=-1,
                ),
                "classification",
                p.cv,
                pos_label,
                balanced=(p.class_weight == "balanced"),
            )
            if cv_result is None:
                warnings_list.append("类别样本不足，未执行交叉验证。")
        else:
            cv_result = _cv_eval(
                X,
                y,
                lambda: RandomForestRegressor(
                    n_estimators=p.n_estimators,
                    max_depth=p.max_depth,
                    min_samples_leaf=p.min_samples_leaf,
                    random_state=42,
                    n_jobs=-1,
                ),
                "regression",
                p.cv,
            )
            if cv_result is None:
                warnings_list.append("样本不足，未执行交叉验证。")

    if getattr(model, "oob_score_", None) is not None:
        oob_score = round_sig(float(model.oob_score_))

    importance = pd.DataFrame(
        {"feature": X.columns, "importance": model.feature_importances_}
    ).sort_values("importance", ascending=False)
    top_importance = importance.head(10).to_dict("records")

    imp_art = ctx.artifacts.save(
        dataset_id=ctx.dataset_id,
        kind="chart",
        title={"zh": "随机森林特征重要性", "en": "Random forest feature importance"},
        fig=feature_importance(
            importance["feature"].tolist(),
            importance["importance"].tolist(),
            title="特征重要性",
        ),
    )
    artifacts.append(imp_art.id)

    table_art = ctx.artifacts.save(
        dataset_id=ctx.dataset_id,
        kind="table",
        title={"zh": "随机森林特征重要性", "en": "Feature importance table"},
        table=table_dict(importance),
    )
    artifacts.append(table_art.id)

    wire = {
        "task": task,
        "target": p.target,
        "n_estimators": p.n_estimators,
        "max_depth": p.max_depth,
        "min_samples_leaf": p.min_samples_leaf,
        "n_train": int(len(X_train)),
        "n_test": int(len(X_test)),
        "split": "time" if use_time else "random",
        "time_column": p.time_column if use_time else None,
        "class_weight": p.class_weight if task == "classification" else None,
        "cv": cv_result,
        "metrics": metrics,
        "oob_score": oob_score,
        "top_features": top_importance[:8],
        "warnings": warnings_list,
    }
    if task == "classification":
        wire["positive_label"] = metrics.get("positive_label")
        wire["positive_rate"] = metrics.get("positive_rate")
        wire["positive_definition"] = metrics.get("positive_definition")
        key_metric = metrics.get("roc_auc", metrics.get("accuracy"))
        key_name = "auc" if "roc_auc" in metrics else "accuracy"
    else:
        key_metric = metrics.get("r2")
        key_name = "R2"
    summary = (
        f"random forest ({task}, {p.n_estimators} trees): "
        f"{key_name}={fmt(key_metric, 3)}, "
        f"oob={oob_score}"
    )
    return ToolResult(
        summary=summary,
        wire=wire,
        ui={"importance": top_importance, "metrics": metrics},
        artifacts=artifacts,
    )


# --------------------------------------------------------------------------- model comparison
ModelName = Literal["logit", "ols", "tree", "forest"]


class CompareModelsParams(BaseModel):
    target: str
    positive_label: str | None = Field(None, description="正类标签（默认少数类；可用数据卡别名）")
    positive_class: str | None = Field(None, description="positive_label 的别名")
    features: list[str] | None = None
    task: Literal["auto", "classification", "regression"] = "auto"
    models: list[ModelName] | None = Field(None, description="默认：分类 logit/tree/forest；回归 ols/tree/forest")
    test_size: float = Field(0.25, ge=0.1, le=0.5)
    max_depth: int | None = Field(None, ge=1, le=20)
    n_estimators: int = Field(200, ge=50, le=800)
    class_weight: Literal["none", "balanced"] = "balanced"
    split: Literal["random", "time"] = "random"
    time_column: str | None = None


@tool(
    "compare_models",
    category="model",
    title_zh="多模型对比",
    title_en="Compare models",
    description=(
        "Compare several candidate models on the SAME train/test split before committing to a "
        "single model. Classification compares logit / decision tree / random forest and reports "
        "AUC, AP, Brier, positive-class precision/recall/F1, best-F1 threshold and baseline; "
        "regression compares OLS / tree / forest on R2, RMSE, MAE. Supports split='time'+time_column. "
        "Use it when the user asks for a model or when choosing between algorithms—do not report "
        "a single model as 'the' result without a baseline or comparison."
    ),
    params=CompareModelsParams,
    cost="medium",
    column_fields=("target", "features", "time_column"),
    produces=("table",),
)
def compare_models(ctx: ToolContext, p: CompareModelsParams) -> ToolResult:
    import warnings as _warnings

    from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
    from sklearn.model_selection import train_test_split
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

    df = ctx.pdf()
    ensure_not_pii(ctx, p.target, p.time_column)
    X, y_raw = _design_matrix(df, p.target, p.features, exclude=pii_names(ctx))
    if len(X) < 40:
        raise ValueError("有效样本不足（<40）")
    time_values: pd.Series | None = None
    if p.split == "time":
        if not p.time_column:
            raise ValueError("split='time' 需要提供 time_column")
        require_column(df, p.time_column)
        time_values = _time_values_for(df, X.index, p.time_column)
        keep = time_values.notna()
        X = X.loc[keep]
        y_raw = y_raw.loc[keep]
        time_values = time_values.loc[keep]
    use_time = p.split == "time" and time_values is not None

    task = p.task
    if task == "auto":
        is_numeric = pd.api.types.is_numeric_dtype(y_raw)
        task = "classification" if (not is_numeric or y_raw.nunique() <= 2) else "regression"

    warnings_list: list[str] = []
    if task == "classification":
        y = y_raw.astype(str)
        counts = y.value_counts()
        if len(counts) > 12:
            raise ValueError("分类目标类别过多（>12），请先合并类别或使用回归模型")
        positive_label, positive_definition = resolve_positive_label(
            y, resolve_explicit_positive(ctx, _positive_param(p), y.unique())
        )
        if counts.min() < 2:
            raise ValueError("最少类别样本数 <2，无法分层切分；请先合并稀有类")
        models = list(p.models) if p.models else ["logit", "tree", "forest"]
        bad = [m for m in models if m in ("ols",)]
        if bad:
            raise ValueError(f"分类任务不支持 {bad}；可选 logit/tree/forest")
        if use_time:
            order = time_values.sort_values(kind="mergesort").index
            n_test = max(1, int(round(len(X) * p.test_size)))
            test_idx, train_idx = order[-n_test:], order[:-n_test]
            X_train, X_test = X.loc[train_idx], X.loc[test_idx]
            y_train, y_test = y.loc[train_idx], y.loc[test_idx]
        else:
            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=p.test_size, random_state=42, stratify=y
            )
        records: list[dict] = []
        table_rows: list[dict] = []
        for name in models:
            if name == "logit":
                # T7-F2: scikit-learn 1.9 pipelines no longer accept
                # ``clf__sample_weight`` as a positional fit kwarg (KeyError:
                # 'clf'). Scale explicitly and fit the classifier directly so
                # class_weight="balanced" works for the default logit model.
                if p.class_weight == "balanced":
                    scaler = StandardScaler()
                    X_train_logit = scaler.fit_transform(X_train)
                    X_test_logit = scaler.transform(X_test)
                    model = LogisticRegression(max_iter=3000, random_state=42)
                    model.fit(
                        X_train_logit,
                        y_train,
                        sample_weight=_balanced_sample_weight(y_train),
                    )
                    pred = model.predict(X_test_logit)
                    proba = model.predict_proba(X_test_logit)
                else:
                    # T13/G2: make_pipeline takes estimators, not (name, est)
                    # tuples; this branch has no sample_weight fit kwargs, so
                    # the plain make_pipeline form is sufficient.
                    model = make_pipeline(
                        StandardScaler(),
                        LogisticRegression(max_iter=3000, random_state=42),
                    )
                    model.fit(X_train, y_train)
                    pred = model.predict(X_test)
                    proba = model.predict_proba(X_test) if hasattr(model, "predict_proba") else None
                classes = model.classes_
            elif name == "tree":
                model = DecisionTreeClassifier(
                    max_depth=p.max_depth, min_samples_leaf=5, random_state=42
                )
                fit_kwargs = {}
                if p.class_weight == "balanced":
                    fit_kwargs["sample_weight"] = _balanced_sample_weight(y_train)
                model.fit(X_train, y_train, **fit_kwargs)
                pred = model.predict(X_test)
                proba = model.predict_proba(X_test) if hasattr(model, "predict_proba") else None
                classes = model.classes_
            else:
                model = RandomForestClassifier(
                    n_estimators=p.n_estimators,
                    max_depth=p.max_depth,
                    min_samples_leaf=5,
                    random_state=42,
                    n_jobs=-1,
                )
                fit_kwargs = {}
                if p.class_weight == "balanced":
                    fit_kwargs["sample_weight"] = _balanced_sample_weight(y_train)
                model.fit(X_train, y_train, **fit_kwargs)
                pred = model.predict(X_test)
                proba = model.predict_proba(X_test) if hasattr(model, "predict_proba") else None
                classes = model.classes_
            full = _classification_metrics(y_test, pred, proba, classes, positive_label=positive_label)
            full["positive_definition"] = positive_definition
            keep_keys = (
                "accuracy",
                "accuracy_minus_baseline",
                "baseline_accuracy",
                "roc_auc",
                "average_precision",
                "baseline_ap",
                "brier_score",
                "positive_rate",
                "positive_definition",
                "support_positive",
                "precision_positive",
                "recall_positive",
                "f1_positive",
                "best_f1",
            )
            compact = {k: full[k] for k in keep_keys if k in full}
            records.append({"model": name, "metrics": compact})
            table_rows.append(
                {
                    "model": name,
                    "accuracy": compact.get("accuracy"),
                    "baseline_acc": compact.get("baseline_accuracy"),
                    "auc": compact.get("roc_auc"),
                    "ap": compact.get("average_precision"),
                    "brier": compact.get("brier_score"),
                    "pos_recall": compact.get("recall_positive"),
                    "best_f1": (compact.get("best_f1") or {}).get("f1"),
                }
            )
            if "roc_auc" in compact and float(compact["roc_auc"]) < 0.55:
                warnings_list.append(f"{name}: AUC 接近 0.5，区分力有限")
            if float(compact.get("accuracy", 0.0)) <= float(compact.get("baseline_accuracy", 0.0)) + 0.01:
                warnings_list.append(f"{name}: accuracy 未超过多数类基线，请以 AUC/AP/正类召回为主要证据")
        best_name = "models[0]"
        valid = [r for r in records if "roc_auc" in r["metrics"]]
        if valid:
            best_name = max(valid, key=lambda r: (r["metrics"].get("roc_auc", 0.0), r["metrics"].get("average_precision", 0.0)))["model"]
        wire = {
            "task": task,
            "target": p.target,
            "n_train": int(len(X_train)),
            "n_test": int(len(X_test)),
            "split": "time" if use_time else "random",
            "time_column": p.time_column if use_time else None,
            "class_weight": p.class_weight,
            "positive_label": positive_label,
            "positive_definition": positive_definition,
            "positive_rate": round_sig(float((y_test.astype(str) == positive_label).mean())),
            "models": records,
            "best_by_auc": best_name,
            "warnings": warnings_list,
            "note": (
                "same split across models; single train/test split is noisy—report CV or repeated "
                "splits when differences are small; do not pick a model from accuracy alone"
            ),
        }
        summary = (
            f"compared {len(records)} models ({task}) on {len(X_train)}/{len(X_test)} split; "
            f"best AUC={best_name}: "
            + ", ".join(
                f"{r['model']} AUC={fmt(r['metrics'].get('roc_auc'), 3)} AP={fmt(r['metrics'].get('average_precision'), 3)}"
                for r in records
            )
        )
        return ToolResult(
            summary=summary,
            wire=wire,
            ui={"table": table_dict(pd.DataFrame(table_rows))},
        )

    # regression comparison
    y = pd.to_numeric(y_raw, errors="coerce")
    mask = y.notna()
    X, y = X.loc[mask], y.loc[mask].astype(float)
    if time_values is not None:
        time_values = time_values.loc[mask]
    models = list(p.models) if p.models else ["ols", "tree", "forest"]
    bad = [m for m in models if m in ("logit",)]
    if bad:
        raise ValueError(f"回归任务不支持 {bad}；可选 ols/tree/forest")
    if use_time:
        order = time_values.sort_values(kind="mergesort").index
        n_test = max(1, int(round(len(X) * p.test_size)))
        test_idx, train_idx = order[-n_test:], order[:-n_test]
        X_train, X_test = X.loc[train_idx], X.loc[test_idx]
        y_train, y_test = y.loc[train_idx], y.loc[test_idx]
    else:
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=p.test_size, random_state=42
        )
    records = []
    table_rows = []
    for name in models:
        with _warnings.catch_warnings():
            _warnings.simplefilter("ignore")
            if name == "ols":
                import statsmodels.api as sm

                Xc_tr = sm.add_constant(X_train, has_constant="add")
                Xc_te = sm.add_constant(X_test, has_constant="add")
                model = sm.OLS(y_train, Xc_tr).fit()
                pred = np.asarray(model.predict(Xc_te), dtype=float)
                train_pred = np.asarray(model.predict(Xc_tr), dtype=float)
            elif name == "tree":
                model = DecisionTreeRegressor(
                    max_depth=p.max_depth, min_samples_leaf=5, random_state=42
                )
                model.fit(X_train, y_train)
                pred = model.predict(X_test)
                train_pred = model.predict(X_train)
            else:
                model = RandomForestRegressor(
                    n_estimators=p.n_estimators,
                    max_depth=p.max_depth,
                    min_samples_leaf=5,
                    random_state=42,
                    n_jobs=-1,
                    oob_score=len(X) >= 200,
                )
                model.fit(X_train, y_train)
                pred = model.predict(X_test)
                train_pred = model.predict(X_train)
        r2 = float(r2_score(y_test, pred))
        train_r2 = float(r2_score(y_train, train_pred))
        rmse = float(np.sqrt(mean_squared_error(y_test, pred)))
        mae = float(mean_absolute_error(y_test, pred))
        metrics = {
            "r2": round_sig(r2),
            "rmse": round_sig(rmse),
            "mae": round_sig(mae),
            "train_r2": round_sig(train_r2),
            "r2_gap_train_minus_test": round_sig(train_r2 - r2),
        }
        records.append({"model": name, "metrics": metrics})
        table_rows.append(
            {"model": name, "r2": metrics["r2"], "rmse": metrics["rmse"], "mae": metrics["mae"], "train_r2": metrics["train_r2"]}
        )
        if train_r2 - r2 > 0.25:
            warnings_list.append(f"{name}: 训练集 R² 明显高于测试集，存在过拟合迹象")
    best_name = max(records, key=lambda r: r["metrics"]["r2"])["model"] if records else "n/a"
    wire = {
        "task": "regression",
        "target": p.target,
        "n_train": int(len(X_train)),
        "n_test": int(len(X_test)),
        "split": "time" if use_time else "random",
        "time_column": p.time_column if use_time else None,
        "models": records,
        "best_by_r2": best_name,
        "warnings": warnings_list,
        "note": "same split across models; single split is noisy—report CV or compare against a constant baseline",
    }
    summary = (
        f"compared {len(records)} regression models on {len(X_train)}/{len(X_test)} split; "
        f"best R2={best_name}: " + ", ".join(f"{r['model']} R2={fmt(r['metrics']['r2'], 3)}" for r in records)
    )
    return ToolResult(
        summary=summary,
        wire=wire,
        ui={"table": table_dict(pd.DataFrame(table_rows))},
    )
