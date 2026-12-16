from __future__ import annotations

import re
from collections import Counter

from .models import DatasetProfile, Proposal
from .profiling import TARGET_STRONG


def _t(zh: str, en: str) -> dict[str, str]:
    return {"zh": zh, "en": en}


def _top_numeric(profile: DatasetProfile, k: int = 3):
    cols = [c for c in profile.columns if c.dtype == "numeric" and c.role != "id" and not c.is_pii]

    def score(col) -> tuple[int, int, int, float]:
        continuous = 1 if col.unique > 10 else 0
        strong = 1 if TARGET_STRONG.search(col.name) else 0
        named_target = 1 if col.role == "target" else 0
        return (continuous, strong, named_target, abs(col.skew or 0))

    cols.sort(key=score, reverse=True)
    return cols[:k]


def _cats(profile: DatasetProfile, max_levels: int = 12):
    out = [
        c
        for c in profile.columns
        if c.dtype in ("categorical", "boolean") and 2 <= c.unique <= max_levels and not c.is_pii
    ]
    out.sort(key=lambda c: c.unique)
    return out


def build_suggestions(profile: DatasetProfile, locale: str = "zh", limit: int = 14) -> list[Proposal]:
    proposals: list[Proposal] = []
    numeric = _top_numeric(profile, 4)
    cats = _cats(profile)
    targets = profile.target_candidates
    target_numeric = [c for c in numeric if c.name in targets]
    time_col = profile.time_column

    # 1) always start with a fast health check
    proposals.append(
        Proposal(
            id="health_check",
            category="quality",
            title=_t("先做一次数据体检", "Quick data health check"),
            rationale=_t(
                f"数据共 {profile.rows:,} 行 × {profile.cols} 列，质量分 {profile.quality_score}/100。"
                f"先检查缺失、重复与异常，避免后面所有分析建立在脏数据上。",
                f"{profile.rows:,} rows × {profile.cols} columns, quality score {profile.quality_score}/100. "
                "Check missingness, duplicates and outliers before modeling.",
            ),
            steps=["quality_report()", "plot_missing()", "correlation_matrix()"],
            charts=["missing", "heatmap"],
            priority=0.99,
            seconds=8,
            columns=[c.name for c in profile.columns[:8]],
        )
    )

    # 2) quality remediation
    serious = [i for i in profile.issues if i.code in ("high_missing", "duplicates", "constant", "outliers")]
    has_missing = any(column.missing > 0 for column in profile.columns)
    if serious or has_missing or profile.duplicate_rows:
        codes = Counter(i.code for i in serious)
        missing_cols = sum(1 for column in profile.columns if column.missing > 0)
        proposals.append(
            Proposal(
                id="clean",
                category="quality",
                title=_t("清洗数据并生成副本", "Clean the data and create a copy"),
                rationale=_t(
                    f"发现 {missing_cols} 列有缺失、{codes.get('outliers', 0)} 列存在异常值，"
                    f"重复行约 {profile.duplicate_rows:,} 行。会在本地生成一个「清洗后」副本，"
                    f"原始数据完全不动，左侧数据集列表会出现新副本。",
                    f"{missing_cols} columns have missing values, {codes.get('outliers', 0)} with outliers, "
                    f"~{profile.duplicate_rows:,} duplicate rows. A cleaned copy is created locally; the "
                    "original stays untouched and the new dataset appears in the list.",
                ),
                steps=["quality_report()", "plot_missing()", "clean_data()"],
                charts=["missing"],
                priority=0.92,
                seconds=12,
            )
        )

    # 3) time series
    if time_col and numeric and profile.rows >= 50:
        continuous = [c for c in numeric if c.unique > 10]
        value = next((c for c in target_numeric if c.unique > 10), None) or (
            continuous[0] if continuous else numeric[0]
        )
        agg = (
            "sum"
            if re.search(r"(销售额|销量|营收|收入|gmv|sales|revenue|amount|订单)", value.name, re.I)
            else "mean"
        )
        proposals.append(
            Proposal(
                id="timeseries",
                category="timeseries",
                title=_t(f"对「{value.name}」做时间序列预测", f"Forecast {value.name} over time"),
                rationale=_t(
                    f"检测到时间列「{time_col}」。可以先分解趋势/季节项，确认平稳性，再用 ARIMA 或 ETS 预测，"
                    f"并给出 95% 预测区间。",
                    f"Time column '{time_col}' detected. Decompose trend/seasonality, test stationarity, "
                    "then forecast with ARIMA/ETS and a 95% interval.",
                ),
                steps=[
                    f"plot_decomposition(time_column='{time_col}', value_column='{value.name}')",
                    f"plot_seasonal_subseries(time_column='{time_col}', value_column='{value.name}')",
                    f"plot_lag(column='{value.name}', lag=1)",
                    f"train_timeseries(time_column='{time_col}', value_column='{value.name}', horizon=12, aggregate='{agg}')",
                ],
                charts=["decomposition", "forecast", "acf_pacf"],
                priority=0.95,
                seconds=25,
                columns=[time_col, value.name],
            )
        )

    # 4) group comparisons
    group_numeric = (target_numeric + [c for c in numeric if c not in target_numeric])[:3]
    group_cats = cats[:3]
    made = 0
    for num in group_numeric:
        for cat in group_cats:
            if made >= 2:
                break
            proposals.append(
                Proposal(
                    id=f"group_{num.name}_{cat.name}",
                    category="group",
                    title=_t(f"比较不同「{cat.name}」下的「{num.name}」", f"Compare {num.name} across {cat.name}"),
                    rationale=_t(
                        f"「{cat.name}」有 {cat.unique} 个类别，各组「{num.name}」的均值差异可能包含业务信息。"
                        f"先做组间检验（自动选择 t / ANOVA / 非参数检验），再画均值置信区间图。",
                        f"'{cat.name}' has {cat.unique} levels. Group differences in '{num.name}' may be meaningful. "
                        "Run a group test (auto t/ANOVA/non-parametric) and plot means with CI.",
                    ),
                    steps=[
                        f"compare_groups(value_column='{num.name}', group_column='{cat.name}')",
                        f"plot_mean_ci(value_column='{num.name}', group_column='{cat.name}')",
                        f"plot_box(value_column='{num.name}', group_column='{cat.name}')",
                    ],
                    charts=["mean_ci", "box"],
                    priority=0.88 - made * 0.04,
                    seconds=10,
                    columns=[num.name, cat.name],
                )
            )
            made += 1
        if made >= 2:
            break

    # 4b) interaction effects (e.g. region × gender on sales)
    for i, inter in enumerate(profile.interactions[:2]):
        cell = inter.top_cells[0] if inter.top_cells else None
        example_zh = f"，例如「{cell['a']} · {cell['b']}」的均值偏离最大（{cell['mean']}）" if cell else ""
        example_en = (
            f", e.g. the '{cell['a']} · {cell['b']}' cell deviates most (mean {cell['mean']})"
            if cell
            else ""
        )
        proposals.append(
            Proposal(
                id=f"interaction_{inter.a}_{inter.b}",
                category="interaction",
                title=_t(
                    f"「{inter.a}」×「{inter.b}」如何共同影响「{inter.value}」",
                    f"How {inter.a} × {inter.b} jointly affect {inter.value}",
                ),
                rationale=_t(
                    f"检测到显著交互作用（p={inter.p_value:.3g}，partial η²={inter.partial_eta2:.3f}）："
                    f"不同「{inter.a}」下「{inter.b}」的差异并不一致，只看主效应会漏掉这层结构{example_zh}。"
                    f"建议按两个维度交叉汇总，再画分组均值图定位具体组合。",
                    f"Significant interaction detected (p={inter.p_value:.3g}, partial η²={inter.partial_eta2:.3f}): "
                    f"the effect of {inter.b} differs across {inter.a}, so main effects alone are misleading{example_en}. "
                    "Cross-tabulate both dimensions and compare cell means.",
                ),
                steps=[
                    f"aggregate(group_by=['{inter.a}', '{inter.b}'], value_columns=['{inter.value}'], agg='mean')",
                    f"plot_grouped_means(value_column='{inter.value}', x_column='{inter.a}', group_column='{inter.b}')",
                    f"compare_groups(value_column='{inter.value}', group_column='{inter.a}')",
                ],
                charts=["grouped_means", "mean_ci"],
                priority=0.94 - i * 0.03,
                seconds=12,
                columns=[inter.a, inter.b, inter.value],
            )
        )

    # 5) relationships
    for i, corr in enumerate(profile.correlations[:2]):
        proposals.append(
            Proposal(
                id=f"rel_{corr.a}_{corr.b}",
                category="relationship",
                title=_t(f"分析「{corr.a}」与「{corr.b}」的关系", f"Relationship: {corr.a} vs {corr.b}"),
                rationale=_t(
                    f"两者相关系数 r={corr.value:.3f}（n={corr.n:,}）。建议画散点+拟合线，再做相关检验；"
                    f"若目标是预测，可进一步建立回归模型并检查残差。",
                    f"Correlation r={corr.value:.3f} (n={corr.n:,}). Plot a scatter with a fitted line, test the "
                    "association, then fit a regression if prediction is the goal.",
                ),
                steps=[
                    f"plot_scatter(x='{corr.a}', y='{corr.b}')",
                    f"test_relationship(x='{corr.a}', y='{corr.b}')",
                ],
                charts=["scatter"],
                priority=0.82 - i * 0.05,
                seconds=8,
                columns=[corr.a, corr.b],
            )
        )

    # 6) categorical association (e.g. region x gender)
    for i, assoc in enumerate(profile.associations[:2]):
        numeric_target = (target_numeric or numeric or [None])[0]
        steps = [
            f"test_relationship(x='{assoc.a}', y='{assoc.b}')",
            f"plot_categorical(column='{assoc.a}')",
        ]
        if numeric_target is not None:
            steps.insert(
                1,
                f"aggregate(group_by=['{assoc.a}', '{assoc.b}'], value_columns=['{numeric_target.name}'], agg='mean')",
            )
            steps.append(
                f"plot_mean_ci(value_column='{numeric_target.name}', group_column='{assoc.a}')"
            )
        proposals.append(
            Proposal(
                id=f"assoc_{assoc.a}_{assoc.b}",
                category="categorical",
                title=_t(f"「{assoc.a}」与「{assoc.b}」是否相互影响", f"Do {assoc.a} and {assoc.b} interact?"),
                rationale=_t(
                    f"两个分类变量的关联强度 Cramér's V={assoc.value:.3f}。建议做列联表卡方检验；"
                    f"如果同时有数值指标，再按两个维度交叉汇总，看组合差异。",
                    f"Cramér's V={assoc.value:.3f}. Run a chi-square test and cross-tabulate a numeric metric "
                    "to see which combinations differ.",
                ),
                steps=steps,
                charts=["bar", "mean_ci"],
                priority=0.78 - i * 0.04,
                seconds=9,
                columns=[assoc.a, assoc.b],
            )
        )

    # 7) distribution checks
    skewed = sorted(
        [c for c in numeric if c.skew is not None and abs(c.skew) > 1],
        key=lambda c: abs(c.skew or 0),
        reverse=True,
    )[:2]
    for i, col in enumerate(skewed):
        proposals.append(
            Proposal(
                id=f"dist_{col.name}",
                category="distribution",
                title=_t(f"检查「{col.name}」的分布形态", f"Inspect the distribution of {col.name}"),
                rationale=_t(
                    f"偏度 {col.skew:.2f}（|偏度|>1 说明明显偏态）。先看直方图与 Q-Q/P-P 图，判断是否需要对数变换，"
                    f"并决定后续用参数检验还是非参数检验。",
                    f"Skewness {col.skew:.2f} (|skew|>1 is clearly skewed). Check histogram, Q-Q and P-P plots, "
                    "decide whether a log transform is needed and which test family to use.",
                ),
                steps=[
                    f"plot_histogram(column='{col.name}')",
                    f"plot_qq(column='{col.name}')",
                    f"plot_pp(column='{col.name}')",
                    f"distribution_fit(column='{col.name}')",
                ],
                charts=["histogram", "qq", "pp"],
                priority=0.72 - i * 0.04,
                seconds=9,
                columns=[col.name],
            )
        )

    # 8) modeling
    if targets and numeric:
        target = targets[0]
        target_col = next((c for c in profile.columns if c.name == target), None)
        is_binary = target_col is not None and (target_col.unique == 2 or target_col.dtype == "boolean")
        steps = [f"train_tree(target='{target}')"]
        if is_binary:
            steps.insert(0, f"fit_regression(target='{target}', model_type='logit')")
            steps.append(f"plot_gain_lift(target='{target}')")
        else:
            steps.insert(0, f"fit_regression(target='{target}')")
            steps.append(f"plot_residual(target='{target}')")
        steps.append(f"plot_permutation_importance(target='{target}')")
        model_feature = next((c.name for c in numeric if c.name != target), None)
        if model_feature:
            steps.append(f"plot_pdp(target='{target}', feature='{model_feature}')")
        proposals.append(
            Proposal(
                id="model_tree",
                category="model",
                title=_t(f"预测「{target}」：回归 + 决策树", f"Model {target}: regression + tree"),
                rationale=_t(
                    f"「{target}」可作为目标变量。先用回归量化各因素的影响方向与大小，再用决策树寻找非线性和交互，"
                    f"并输出可读规则。",
                    f"'{target}' looks like a target. Use regression for direction/size of effects and a decision "
                    "tree for non-linearity, interactions and readable rules.",
                ),
                steps=steps,
                charts=["residual", "tree", "importance"],
                priority=0.9,
                seconds=20,
                columns=[target],
            )
        )
        if profile.rows >= 100 and len(numeric) >= 3:
            proposals.append(
                Proposal(
                    id="model_mlp",
                    category="model",
                    title=_t(f"用神经网络提升「{target}」的预测", f"Neural network for {target}"),
                    rationale=_t(
                        "神经网络可以拟合复杂的非线性关系，但需要更多样本且可解释性较弱。"
                        "建议先跑回归/决策树作为基线，再用 MLP 对比测试集表现。",
                        "An MLP can capture complex non-linearity, at the cost of interpretability and more data. "
                        "Compare it against the regression/tree baseline.",
                    ),
                    steps=[f"train_mlp(target='{target}')"],
                    charts=["loss", "confusion"],
                    priority=0.6,
                    seconds=30,
                    columns=[target],
                )
            )

    # 9) clustering
    if len(numeric) >= 4 and not targets:
        proposals.append(
            Proposal(
                id="cluster",
                category="cluster",
                title=_t("对样本做聚类分群", "Segment the sample with clustering"),
                rationale=_t(
                    f"有 {len(numeric)} 个可用的数值特征且没有明显目标变量，适合用 KMeans 分群，"
                    f"再用轮廓系数选择 k，最后描述每群的特征画像。",
                    f"{len(numeric)} numeric features and no obvious target: KMeans with silhouette-based k "
                    "selection, then profile each segment.",
                ),
                steps=["cluster()"],
                charts=["cluster"],
                priority=0.68,
                seconds=18,
            )
        )

    # 10) pair plot for a bird's-eye view
    if len(numeric) >= 4:
        pair_cols = [c.name for c in numeric[:4]]
        proposals.append(
            Proposal(
                id="pairplot",
                category="relationship",
                title=_t("变量全景：散点矩阵", "Pair plot: a bird's-eye view"),
                rationale=_t(
                    f"有 {len(numeric)} 个数值变量。先看两两散点矩阵，可以快速发现非线性、异常聚集"
                    f"和值得进一步建模的交互。",
                    f"{len(numeric)} numeric variables. A scatter matrix quickly reveals non-linearity, "
                    "clusters and promising interactions.",
                ),
                steps=[f"plot_pairplot(columns={pair_cols})", "correlation_matrix()"],
                charts=["pairplot", "heatmap"],
                priority=0.66,
                seconds=14,
                columns=pair_cols,
            )
        )

    # 11) PCA overview
    if len(numeric) >= 4:
        proposals.append(
            Proposal(
                id="pca",
                category="model",
                title=_t("降维看整体结构（PCA）", "See the overall structure with PCA"),
                rationale=_t(
                    "用 PCA 把多个数值特征压缩到二维，观察样本是否自然分群、哪些变量主导差异；"
                    "碎石图会告诉你前几个主成分解释了多少信息。",
                    "Compress numeric features into two dimensions to see natural groups and which variables "
                    "dominate; the scree plot shows how much variance the first components explain.",
                ),
                steps=["pca_analysis()"],
                charts=["scree", "biplot"],
                priority=0.63,
                seconds=15,
            )
        )

    # 12) flow between two categorical dimensions
    if len(cats) >= 2 and numeric:
        value = (target_numeric or numeric)[0]
        proposals.append(
            Proposal(
                id=f"sankey_{cats[0].name}_{cats[1].name}",
                category="categorical",
                title=_t(
                    f"「{cats[0].name}」→「{cats[1].name}」的流量构成",
                    f"Flow from {cats[0].name} to {cats[1].name}",
                ),
                rationale=_t(
                    f"用桑基图看「{cats[0].name}」到「{cats[1].name}」的「{value.name}」流向，"
                    f"能直观看到哪些组合贡献最大、哪些组合几乎为空。",
                    f"A Sankey diagram of {value.name} from {cats[0].name} to {cats[1].name} shows which "
                    "combinations contribute most and which are nearly empty.",
                ),
                steps=[
                    f"plot_sankey(source='{cats[0].name}', target='{cats[1].name}', value_column='{value.name}')"
                ],
                charts=["sankey"],
                priority=0.69,
                seconds=8,
                columns=[cats[0].name, cats[1].name, value.name],
            )
        )

    # dedupe + sort
    seen: set[str] = set()
    unique: list[Proposal] = []
    for proposal in sorted(proposals, key=lambda p: p.priority, reverse=True):
        if proposal.id in seen:
            continue
        seen.add(proposal.id)
        unique.append(proposal)
    return unique[:limit]


def build_insights(profile: DatasetProfile) -> dict[str, list[str]]:
    """Short, concrete observations shown before the user picks an analysis."""
    zh: list[str] = []
    en: list[str] = []

    zh.append(
        f"这份数据有 {profile.rows:,} 行、{profile.cols} 列，整体质量分 {profile.quality_score}/100。"
    )
    en.append(
        f"{profile.rows:,} rows × {profile.cols} columns, overall quality score {profile.quality_score}/100."
    )

    if profile.time_column:
        time_col = next((c for c in profile.columns if c.name == profile.time_column), None)
        span = f"（{time_col.date_min} 至 {time_col.date_max}）" if time_col and time_col.date_min else ""
        zh.append(f"检测到时间列「{profile.time_column}」{span}，可以做趋势、季节性与预测分析。")
        en.append(
            f"Time column '{profile.time_column}' detected{span}, enabling trend, seasonality and forecasting."
        )

    if profile.target_candidates:
        zh.append(f"可能的分析目标：{('、'.join(profile.target_candidates[:3]))}。")
        en.append(f"Likely target variables: {', '.join(profile.target_candidates[:3])}.")

    if profile.correlations:
        top = profile.correlations[0]
        zh.append(f"最强线性关系出现在「{top.a}」与「{top.b}」之间，r={top.value:.2f}（n={top.n:,}）。")
        en.append(f"Strongest linear relationship: {top.a} vs {top.b}, r={top.value:.2f} (n={top.n:,}).")

    if profile.associations:
        top = profile.associations[0]
        zh.append(
            f"分类变量中「{top.a}」与「{top.b}」关联最明显（Cramér's V={top.value:.2f}），"
            f"建议交叉分析看看组合差异。"
        )
        en.append(
            f"'{top.a}' and '{top.b}' show the strongest categorical association (Cramér's V={top.value:.2f}). "
            "A cross-tab analysis is worthwhile."
        )

    if profile.interactions:
        inter = profile.interactions[0]
        zh.append(
            f"检测到「{inter.a}」与「{inter.b}」对「{inter.value}」存在交互作用"
            f"（p={inter.p_value:.3g}，partial η²={inter.partial_eta2:.3f}），"
            f"说明两个维度的组合效果不是简单相加，值得做交叉分析。"
        )
        en.append(
            f"'{inter.a}' and '{inter.b}' interact on '{inter.value}' "
            f"(p={inter.p_value:.3g}, partial η²={inter.partial_eta2:.3f}); their joint effect is not additive."
        )

    missing_cols = [c for c in profile.columns if c.missing > 0.2]
    if missing_cols:
        names = "、".join(c.name for c in missing_cols[:3])
        zh.append(f"{len(missing_cols)} 列缺失率超过 20%（{names}），建模前需要处理。")
        en.append(f"{len(missing_cols)} columns have >20% missing values ({names}); handle before modeling.")

    if profile.duplicate_rows:
        zh.append(f"发现约 {profile.duplicate_rows:,} 行重复记录，建议先去重。")
        en.append(f"About {profile.duplicate_rows:,} duplicate rows detected; deduplicate first.")

    skewed = [c for c in profile.columns if c.skew is not None and abs(c.skew) > 1]
    if skewed:
        names = "、".join(c.name for c in skewed[:3])
        zh.append(f"「{names}」明显偏态（|偏度|>1），必要时做对数变换或改用非参数方法。")
        en.append(f"'{names}' is clearly skewed (|skew|>1); consider a log transform or non-parametric tests.")

    pii = [c for c in profile.columns if c.is_pii]
    if pii:
        zh.append(f"检测到 {len(pii)} 个隐私字段，已对外脱敏，只发送统计摘要。")
        en.append(f"{len(pii)} PII columns detected; they are masked and only aggregates are sent.")

    return {"zh": zh[:6], "en": en[:6]}
