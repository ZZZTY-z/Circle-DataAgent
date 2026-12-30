from __future__ import annotations

import hashlib
import json
import math
import re
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd

from .models import DatasetProfile, ToolResult, now_iso
from .profiling import round_sig

# Keys that should never reach a remote model.
BLOCKED_KEYS = {
    "raw",
    "raw_rows",
    "rows_full",
    "sample_rows",
    "full_data",
    "head_raw",
    "values",
    "dataframe",
}
STAT_KEYS = {"mean", "median", "std", "min", "max", "p", "stat", "value", "r", "count", "sum"}
# Keys whose subtrees carry observation-level / group-level values rather than
# aggregate statistics. Used to estimate how many data values reach the model.
VALUE_CONTAINER_KEYS = {
    "rows",
    "top",
    "top_values",
    "groups",
    "categories",
    "labels",
    "selected",
    "top_flows",
    "cell_means",
    "forecast_preview",
    "terms",
    "loadings",
    "importances",
    "coefficients",
    "features",
    "tables",
    # Round-10 rework2 G1: grouped-mean cells carry one label per x/group
    # combination; they are value-bearing like groups/categories.
    "cells",
    "highest_cell",
    "lowest_cell",
}
# Round-10 R10-02/R-04: keys that are part of the fixed wire schema.  They are
# structural identifiers, never raw data labels, so value aliases must not
# rewrite them.  Deliberately omit ambiguous short/generic words that are
# commonly real category labels (A/B/F/x/y, normal, ...): value-derived keys
# that are not listed here are still aliased by ``scrub_value_text``.
STRUCTURAL_KEYS = frozenset("""
_blocked _budget a above_threshold absolute_diff accuracy accuracy_minus_baseline
achieved_power actions actual adf_p adf_p_value adj_r2 aic alpha amplitude anova ap
ap_mean ap_std approximate architecture args args_sha256 artifact artifacts
assumptions auc auc_mean auc_std auto autocorrelation available_fields
average_max average_min average_precision b backtest_mape_pct balanced baseline
baseline_acc baseline_accuracy baseline_ap best_by_auc best_by_r2 best_f1 best_fit
best_k best_silhouette bin binary binary_level bp_p breusch_pagan_p brier
brier_score budget calibration calls categories category cell_means cells
cells_with_expected_lt_5 change_pct changes chars chart_id chart_rows
chart_sampled chi2 choices ci_high ci_low ci_margin class_weight classification
clean_report cleanup_warnings clip cluster cluster_sizes code coef coefficients
color color_by column column_fields columns columns_after columns_before
columns_referenced condition_number confidence confusion_matrix consent_approved
const content conversions cooks_threshold copy_file_path copy_location cost count
cramers_v cumulative_pct cv cv_r2_mean cv_r2_std d data_value_touched dataset
dataset_id days dedupe dedupe_after_fill delta depth description detail detected
df diagnostics diff diff_ci_95 difference differencing digest_sha256 direction
disclosure_withdrawn distinguishing_features distribution dof drift drop_constant
drop_high_missing drop_missing_rows drop_rows duplicate_handling duplicate_rows
duplicates duplicates_after duplicates_before durbin_watson effect effect_label
effect_size en end epochs error error_code estimate estimated_tokens ets excludes_zero
executed_tool_names explained_pct f1 f1_positive f1_weighted f_p_value factor_a
factor_b feature features fill_missing final_gap final_loss final_test_accuracy
final_train_accuracy findings first first_last first_mean first_n first_period
first_rate fits flag flags forecast forecast_preview freq function gain_at_10
gain_at_10pct gain_at_20 gain_at_20pct gain_at_50pct gap grant_id grid_max grid_min
group group_by group_column groups heavy_tail high_cardinality_columns highest_cell
horizon importance importances inertia input_tokens interaction_significant
intercept interpretation iqr issue_counts issues jarque_bera_p k_values kendall
key_metrics kind ks_p ks_stat kurtosis lag last last_mean last_n last_period
last_rate leaves letter levels_a levels_b lift_at_10pct limit links llm_calls
llr_p_value loadings logit lower_bound lowest_cell mad mae mannwhitney max
max_cooks_distance max_depth max_leverage max_vif mean meandiff median message
messages method metric metrics min min_cell min_count min_samples_leaf missing
missing_auto_categorical_fill missing_auto_drop_threshold_pct
missing_auto_numeric_fill missing_mode missing_pct missing_pct_after
missing_pct_before mode model models month monthly_means months n n_bins n_boot
n_estimators n_missing n_repeats n_test n_total n_train n_unique n_valid name
new_dataset new_dataset_id new_dataset_name normality normality_p note notes
numeric numeric_column observed_rate ok ols oob_score opacity operation options
order original_chars original_unchanged outlier_clip outlier_columns_considered
outlier_method outlier_mode outlier_quantile outlier_remove outliers output_tokens
overall_pct p25 p5 p50 p90 p95 p_adj p_value pairs parameters partial_eta2
payload_type pc1 pc1_pct pct peak_acf peak_day peak_lag peak_month peak_value
pearson pearson_r per_column period periods pii pii_columns_hit points_above_threshold
pos_recall positive_class positive_definition positive_label positive_rate posthoc
precision precision_positive predicted_mean predicted_positive_rate preview
privacy_level profile prompt pseudo_r2 q1 q3 quality_after quality_before
quality_gain quality_issues quality_score quantile quantiles quarter query_result
question r r2 r2_gap_train_minus_test r2_mean r2_std rate rates reason reason_code
recall recall_positive recursion_limit redacted regression relative_change
relative_lift remaining_issues removed_columns removed_rows request_id
required_n_per_group result_sha256 returned rmse robust roc_auc role row_count rows
rows_after rows_before rows_returned rule rule_evidence rules rules_preview run_id
sample_weight seasonal_amplitude seasonal_order seasonal_strength selected
selected_columns selected_count severe_count severity shapiro_p significant
significant_lags silhouette size skew skipped_target skipped_target_columns slope
small_sample_guard source span spearman split sql_hash ss standard_error start
stat statistic stats std std_err steps success success_column sum summary
superseded_copies_removed superseded_files_removed support_positive suppressed
suppressed_small_groups system_prompt_chars t table table_shape target target_power
target_protection target_type task term terms test text threshold
threshold_analysis time time_column time_limit title token tokens tool_call_limit
tool_calls tool_calls_remaining tool_calls_used tools top top_features top_flows
top_loadings_pc1 top_pairs top_suppressed top_values total total_cost total_rows
total_tokens total_value train_accuracy train_r2 train_sizes tree trend_strength
truncated ttest type unique upper_bound usage user_msg_chars user_msg_sha256
utilization_pct value value_cell_count value_column variant vif warn_count warnings
week welch where widest_ci_group width x_column year z_stat zh zscore
""".split())
# Wire keys whose string values are column names/paths, not cell values.
# They are only treated as identifiers outside value containers (rows/groups/...).
IDENTIFIER_KEYS = frozenset({
    "column", "columns", "target", "targets", "x_column", "y_column", "group_by",
    "value_column", "value_columns", "group_column", "features", "feature",
    "color_by", "time_column", "date_column", "cols", "selected_columns",
    "removed_columns", "outlier_columns_considered", "available_columns", "name",
})
# Fields whose string value is a data label outside a value container.
LABEL_KEYS = frozenset({
    "positive_label", "positive_class",
    # Round-10 rework2 G1: explicit label positions outside value containers.
    # Numeric group codes (0/1/101) must be aliased exactly like text labels.
    "widest_ci_group", "baseline", "variant",
})
# Raw values that look like numbers (codes, amounts, Likert values, ...).
# They are aliased in label positions (value containers, value-derived keys,
# LABEL_KEYS) but never by free-text substitution: a plain "r=1" or
# "p=0.25" must keep its statistic even when the data contains 1 / 0.25.
_NUMERIC_LABEL_RE = re.compile(r"^[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?$")
PLACEHOLDER_RE = re.compile(r"^(\[.*\]|c\d+|v\d+|cat_\d+|group_\d+)$")

PHONE_RE = re.compile(r"\b1[3-9]\d{9}\b")
IDCARD_RE = re.compile(r"\b\d{17}[\dXx]\b")
EMAIL_RE = re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.]+\b")
BANK_RE = re.compile(r"\b\d{16,19}\b")
AVATAR_URL_RE = re.compile(r"https?://\S*(?:avatar|head|face|portrait|photo|头像)\S*", re.I)


class AliasMap:
    """Maps real column names to wire-safe aliases and back."""

    def __init__(self) -> None:
        self.forward: dict[str, str] = {}
        self.backward: dict[str, str] = {}
        self._column_names: set[str] = set()
        self._value_forward: dict[str, str] = {}
        self._value_aliases: set[str] = set()
        self._value_pattern: re.Pattern[str] | None = None
        self._free_text_pattern: re.Pattern[str] | None = None
        self._next_value_alias = 1

    def add(self, real: str, alias: str) -> None:
        if real:
            # Remember every real column name (even when real == alias) so
            # value-label scrubbing never rewrites a structural identifier.
            self._column_names.add(real)
        if not real or real == alias:
            return
        self.forward[real] = alias
        self.backward[alias] = real

    def to_wire_name(self, name: str | None) -> str:
        if name is None:
            return ""
        return self.forward.get(name, name)

    def to_real_name(self, name: str) -> str:
        return self.backward.get(name, name)

    @property
    def empty(self) -> bool:
        return not self.forward

    def scrub_text(self, text: str) -> str:
        if not text:
            return text
        out = text
        for real in sorted(self.forward, key=len, reverse=True):
            if real and real in out:
                out = out.replace(real, self.forward[real])
        return out

    def add_value(self, real: str, alias: str) -> None:
        """One-way alias for a categorical *cell label* (never a column name)."""
        text = str(real)
        if not text or text in self._value_forward:
            return

        def fresh(blocked: str) -> str:
            # Never reuse a raw label (past or current) as an alias, and keep a
            # monotonic counter so a rejected candidate cannot loop forever.
            while True:
                candidate = f"cat_{self._next_value_alias}"
                self._next_value_alias += 1
                if candidate != blocked and candidate not in self._value_forward and candidate not in self._value_aliases:
                    return candidate

        # If a raw value happens to equal an alias already handed out (for
        # example raw "cat_1" appears after "A" became cat_1), move the old
        # value to a fresh alias first so raw labels and aliases stay disjoint.
        if text in self._value_aliases:
            old_raw = next(raw for raw, mapped in self._value_forward.items() if mapped == text)
            self._value_aliases.discard(text)
            replacement = fresh(text)
            self._value_forward[old_raw] = replacement
            self._value_aliases.add(replacement)
        mapped = fresh(text)
        self._value_aliases.add(mapped)
        self._value_forward[text] = mapped
        self._value_pattern = None
        self._free_text_pattern = None

    def scrub_value_text(self, text: str) -> str:
        """Replace aliased cell labels in one pass.

        Plain substring replacement is unsafe for short numeric/ASCII labels
        (for example a cell value ``1`` would corrupt ``L1`` or ``n=101``).
        Those labels need token boundaries.  Non-ASCII labels keep substring
        matching because Chinese labels are commonly embedded without spaces.
        A single regex pass also prevents a generated alias from being
        re-matched as another raw value.
        """
        if not text or not self._value_forward:
            return text
        if self._value_pattern is None:
            parts: list[str] = []
            for real in sorted(self._value_forward, key=len, reverse=True):
                escaped = re.escape(real)
                if real.isascii():
                    # Only other ASCII identifier characters suppress a match.
                    # Chinese characters are not word boundaries here: "组别A"
                    # must still be anonymised. Deliberately do not exempt "=":
                    # strings such as "组别=101" must be scrubbed too. Numeric
                    # wire fields remain numeric and are not changed by this.
                    # Round-10 R10-02 (A-03): "." is part of a numeric token.
                    # A numeric label "1" must not rewrite the statistic
                    # "AP=1.0" into "AP=cat_486.0".
                    parts.append(rf"(?<![A-Za-z0-9_.]){escaped}(?![A-Za-z0-9_.])")
                else:
                    parts.append(escaped)
            self._value_pattern = re.compile("|".join(parts))
        # Round-10 R10-02: column names are structural identifiers.  A real
        # label such as "流失" must not rewrite the column "是否流失".
        protected: list[str] = []
        masked = text
        if self._column_names:
            for name in sorted(self._column_names, key=len, reverse=True):
                if name and name in masked:
                    sentinel = f"\ue000{len(protected)}\ue001"
                    masked = masked.replace(name, sentinel)
                    protected.append(name)
        result = self._value_pattern.sub(lambda m: self._value_forward[m.group(0)], masked)
        for index, name in enumerate(protected):
            result = result.replace(f"\ue000{index}\ue001", name)
        return result

    def scrub_free_text(self, text: str) -> str:
        """Scrub labels inside prose/statistics without touching numeric codes.

        T7-F1: numeric cell codes (0/1 targets, counts, r=1, p=0, p=0.59,
        n=120) are indistinguishable from statistics in free text.  They are
        still anonymised in explicit label positions (value containers,
        positive_label/positive_class and value-derived keys) through
        ``scrub_label_text``; here only non-numeric labels are substituted.
        """
        if not text or not self._value_forward:
            return text
        pattern = self._free_text_pattern
        if pattern is None:
            parts: list[str] = []
            for real in sorted(self._value_forward, key=len, reverse=True):
                if _NUMERIC_LABEL_RE.fullmatch(real):
                    continue
                escaped = re.escape(real)
                if real.isascii():
                    parts.append(rf"(?<![A-Za-z0-9_.]){escaped}(?![A-Za-z0-9_.])")
                else:
                    parts.append(escaped)
            pattern = re.compile("|".join(parts) if parts else r"(?!x)x")
            self._free_text_pattern = pattern
        protected: list[str] = []
        masked = text
        if self._column_names:
            for name in sorted(self._column_names, key=len, reverse=True):
                if name and name in masked:
                    sentinel = f"\ue000{len(protected)}\ue001"
                    masked = masked.replace(name, sentinel)
                    protected.append(name)
        result = pattern.sub(lambda m: self._value_forward[m.group(0)], masked)
        for index, name in enumerate(protected):
            result = result.replace(f"\ue000{index}\ue001", name)
        return result

    def scrub_label_text(self, text: str) -> str:
        """Scrub an explicit label position (value container or label key).

        Numeric codes are matched only when the whole field is that label;
        free-text statistics are never rewritten (T7-F1).  Non-numeric
        labels keep the existing substring/token scrubbing.
        """
        if not text:
            return text
        mapped = self._value_forward.get(text)
        if mapped is not None and (text not in self._column_names or _NUMERIC_LABEL_RE.fullmatch(text)):
            return mapped
        return self.scrub_free_text(text)

    @property
    def has_value_aliases(self) -> bool:
        return bool(self._value_forward)

    def restore_text(self, text: str) -> str:
        if not text or not self.backward:
            return text
        out = text
        for alias in sorted(self.backward, key=len, reverse=True):
            out = re.sub(rf"(?<![\w]){re.escape(alias)}(?![\w])", self.backward[alias], out)
        return out


def build_alias_map(profile: DatasetProfile, level: str = "aggregate") -> AliasMap:
    """Alias PII columns at every level and all columns under ``strict``.

    Round-5 fix (P-1/P-2): the previous version silently promoted ``schema``
    to ``aggregate`` and therefore leaked PII column names in schema mode.
    """
    am = AliasMap()
    # Local import avoids the profiling -> consent -> privacy import cycle.
    from .consent import is_hard_protected

    for i, col in enumerate(profile.columns):
        am._column_names.add(col.name)
        # Canonical L0-L2 keeps semantic names for non-PII fields (needed for
        # L1 field meaning), while PII is always aliased. Legacy ``strict``
        # remains available to direct callers/tests.
        if level == "strict" or col.is_pii or is_hard_protected(col.name):
            am.add(col.name, f"f{i + 1}")
    return am


def _safe_scalar(value: Any) -> Any:
    if isinstance(value, float):
        if not math.isfinite(value):
            return None
        return round_sig(value, 4)
    return value


def audit_payload_metrics(payload: Any) -> dict[str, Any]:
    """Estimate which data values are present in a sanitised tool payload.

    ``value_cell_count`` counts scalar leaves inside value-bearing containers
    (rows/top/groups/...).  ``data_value_touched`` is true when at least one
    of those leaves is a real (non-placeholder, non-anonymised) value rather
    than an aggregate statistic or a withheld marker.
    """
    cells = 0
    touched = False

    def walk(node: Any, in_value: bool) -> None:
        nonlocal cells, touched
        if isinstance(node, dict):
            for key, item in node.items():
                walk(item, in_value or (str(key) in VALUE_CONTAINER_KEYS))
        elif isinstance(node, (list, tuple)):
            for item in node:
                walk(item, in_value)
        elif isinstance(node, bool) or node is None:
            return
        elif isinstance(node, (int, float)):
            if in_value:
                cells += 1
        elif isinstance(node, str):
            if in_value:
                cells += 1
                if not PLACEHOLDER_RE.match(node.strip()):
                    touched = True

    walk(payload, False)
    return {"value_cell_count": cells, "data_value_touched": touched}


class PrivacyBroker:
    """Sanitizes every payload before it leaves the machine."""

    def __init__(self, level: str = "aggregate", min_cell: int = 5, alias_map: AliasMap | None = None):
        # L0/L1/L2 are the new canonical standing disclosure tiers. The
        # legacy names remain internal renderer modes for old callers/tests;
        # unknown values fail closed to L0 instead of widening to aggregate.
        self.level = level if level in ("schema", "aggregate", "strict", "L0", "L1", "L2") else "L0"
        # Round-5 fix (P-5): hard floor of 5 even if settings are misconfigured.
        try:
            self.min_cell = max(5, int(min_cell or 5))
        except (TypeError, ValueError):
            self.min_cell = 5
        self.alias_map = alias_map or AliasMap()
        self.sent_chars = 0
        self.sent_payloads = 0
        self._labels_installed = False
        # R12-R4/P-06: label aliases are scoped to one concrete dataset
        # version.  Derive/clean/patch creates new values (and often new
        # columns); keeping the first alias table would expose the new raw
        # labels or resolve stale wire names against the old dataset.
        self._labels_identity: tuple[Any, ...] | None = None

    def install_label_aliases(
        self,
        df: Any,
        *,
        dataset_id: str | None = None,
        version: str | None = None,
        profile: Any = None,
        force: bool = False,
    ) -> None:
        """Alias categorical cell labels before any tool payload is emitted.

        Standing tiers L1/L2 expose structure and controlled statistics, not
        original category labels.  This boundary-level pass covers every tool
        which might echo a group name or a textual top value.  Numerical
        statistics are untouched.
        """
        if dataset_id is not None or version is not None:
            identity: tuple[Any, ...] = ("dataset", str(dataset_id or ""), str(version or ""))
        else:
            # Backwards-compatible direct callers: at least bind to the frame
            # object identity so a rebuilt DataFrame cannot silently reuse the
            # old label table.
            try:
                identity = (
                    "frame",
                    id(df),
                    tuple(str(c) for c in getattr(df, "columns", [])),
                    int(len(df)) if df is not None else -1,
                )
            except Exception:  # noqa: BLE001
                identity = ("frame", id(df))
        if self._labels_installed and not force and self._labels_identity == identity:
            return
        rebuilding = self._labels_identity is not None and self._labels_identity != identity
        if rebuilding or force:
            old = self.alias_map
            next_value_alias = int(getattr(old, "_next_value_alias", 1))
            if profile is not None:
                try:
                    fresh_map = build_alias_map(profile, self.level)
                except Exception:  # noqa: BLE001 - retain structural columns safely
                    fresh_map = None
            else:
                fresh_map = None
            if fresh_map is None:
                # Preserve structural column aliases only; discard all value
                # aliases so raw labels from the old snapshot can never be
                # mapped to (or used to resolve) the new snapshot.
                fresh_map = AliasMap()
                fresh_map.forward.update(old.forward)
                fresh_map.backward.update(old.backward)
                fresh_map._column_names.update(old._column_names)
            fresh_map._next_value_alias = next_value_alias
            self.alias_map = fresh_map
        self._labels_identity = identity
        self._labels_installed = True
        if self.level in ("schema", "L0") or df is None:
            return
        for name in df.columns:
            try:
                series = df[name]
                # Include numeric, boolean and datetime labels too: grouping
                # tools stringify group keys, and a numeric code such as 101
                # is still a raw cell value when it appears as a group label.
                values = series.dropna().astype(str).drop_duplicates().tolist()
            except Exception:
                continue
            for value in values:
                text = str(value)
                if not text:
                    continue
                self.alias_map.add_value(text, "")

    # ---------- outbound ----------
    def wire_payload(self, result: ToolResult) -> dict[str, Any]:
        payload: dict[str, Any] = {"summary": result.summary}
        if result.ok:
            payload.update(result.wire)
        else:
            payload = {"error": result.error or "tool failed"}
        cleaned = self.sanitize(payload)
        self.send(cleaned)
        return cleaned

    def sanitize(self, value: Any, depth: int = 0) -> Any:
        return self._sanitize(value, depth, identifier=False, in_container=False)

    def _sanitize(
        self, value: Any, depth: int, *, identifier: bool, in_container: bool, label: bool = False
    ) -> Any:
        if depth > 8:
            return None
        if value is None or isinstance(value, bool):
            return value
        if isinstance(value, (int,)):
            return value
        if isinstance(value, float):
            if not math.isfinite(value):
                return None
            return round_sig(value, 2 if self.level in ("strict", "L1") else 4)
        if isinstance(value, str):
            # Round-10 R10-02: column names / structural identifiers keep their
            # meaning; only data values (outside identifiers) are value-aliased.
            if identifier and not in_container:
                return self._scrub_identifier(value)
            if label or in_container:
                return self._scrub_label_string(value)
            return self._scrub_string(value)
        if isinstance(value, dict):
            if self._looks_small_sample(value):
                return {"suppressed": True, "reason": "small_sample"}
            out: dict[str, Any] = {}
            for key, item in value.items():
                key_text = str(key)
                if key_text in BLOCKED_KEYS:
                    continue
                if key_text in STRUCTURAL_KEYS:
                    # Fixed wire schema key: never value-alias it (R-04).
                    safe_key = self.alias_map.scrub_text(key_text)
                else:
                    # Value-derived key (e.g. keyed by a raw group label).
                    safe_key = self.alias_map.scrub_label_text(
                        self.alias_map.scrub_text(key_text)
                    )
                safe_key = self.alias_map.to_wire_name(safe_key)
                child_container = in_container or key_text in VALUE_CONTAINER_KEYS
                child_label = child_container or (
                    not in_container and key_text in LABEL_KEYS
                )
                child_identifier = (
                    not in_container
                    and key_text in IDENTIFIER_KEYS
                    and key_text not in VALUE_CONTAINER_KEYS
                )
                out[safe_key] = self._sanitize(
                    item,
                    depth + 1,
                    identifier=child_identifier,
                    in_container=child_container,
                    label=child_label,
                )
            return out
        if isinstance(value, (list, tuple)):
            items = [
                self._sanitize(
                    v, depth + 1, identifier=identifier, in_container=in_container, label=label
                )
                for v in list(value)[:12]
            ]
            if len(value) > 12:
                return {"items": items, "truncated": len(value)}
            return items
        if hasattr(value, "item"):
            try:
                return self._sanitize(
                    value.item(),
                    depth + 1,
                    identifier=identifier,
                    in_container=in_container,
                    label=label,
                )
            except (TypeError, ValueError):
                return None
        return self._scrub_string(str(value))

    def _scrub_identifier(self, text: str, max_len: int = 400) -> str:
        """Structural identifier (column name/path): column aliases only.

        No value-label substitution and no L1 decimal coarsening, so
        "是否流失" stays intact instead of becoming "是否cat_…".
        """
        return self.alias_map.scrub_text(text)[:max_len]

    def _looks_small_sample(self, value: dict) -> bool:
        """Suppress small-sample cells/entries.

        Round-5 fix (P-6): any dict whose ``n`` is an int below ``min_cell`` is
        suppressed; entry-level dicts using ``count`` (top values, grouped rows)
        are also suppressed when they look like value entries.
        """
        n = value.get("n")
        if isinstance(n, int) and not isinstance(n, bool) and n < self.min_cell:
            return True
        count = value.get("count")
        if isinstance(count, int) and not isinstance(count, bool) and count < self.min_cell:
            if any(k in value for k in ("value", "v", "cat", "group", "label", "top", "items")):
                return True
        return False

    def _scrub_string(self, text: str, max_len: int = 400) -> str:
        text = self.alias_map.scrub_text(text)
        text = self.alias_map.scrub_free_text(text)
        return self._finish_scrub(text, max_len)

    def _scrub_label_string(self, text: str, max_len: int = 400) -> str:
        """Explicit label position: numeric codes replace only exact labels."""
        text = self.alias_map.scrub_text(text)
        text = self.alias_map.scrub_label_text(text)
        return self._finish_scrub(text, max_len)

    def _finish_scrub(self, text: str, max_len: int) -> str:
        if self.level in ("strict", "L1"):
            text = re.sub(r"-?\d+\.\d+", "#", text)
        text = AVATAR_URL_RE.sub("[avatar-url]", text)
        text = PHONE_RE.sub("[phone]", text)
        text = IDCARD_RE.sub("[id]", text)
        text = EMAIL_RE.sub("[email]", text)
        text = BANK_RE.sub("[account]", text)
        return text[:max_len]

    def scrub_user_text(self, text: str) -> str:
        return self._scrub_string(text or "", max_len=8000)

    def wire_label(self, value: Any) -> str:
        """R10 rework2 G1: wire-safe form of an explicit data label.

        Summaries are free text, where numeric labels must not be rewritten
        globally (``r=1``/``p=0`` are statistics, T7-F1).  Tools that echo a
        known group/category/positive label therefore pass that value through
        this label-position scrubber first: numeric codes become ``cat_*``
        and text labels are anonymised/PII-masked, while the surrounding
        statistics are left untouched.
        """
        return self._scrub_label_string(str(value))

    def send(self, payload: Any) -> None:
        try:
            text = json.dumps(payload, ensure_ascii=False, default=str)
        except (TypeError, ValueError):
            text = str(payload)
        self.sent_chars += len(text)
        self.sent_payloads += 1

    @staticmethod
    def estimate_tokens(text: str) -> int:
        if not text:
            return 0
        cjk = len(re.findall(r"[\u4e00-\u9fff]", text))
        other = max(len(text) - cjk, 0)
        return int(cjk / 1.6 + other / 4) + 1

    def usage(self) -> dict[str, int]:
        return {
            "calls": self.sent_payloads,
            "chars": self.sent_chars,
            "estimated_tokens": self.estimate_tokens("x" * self.sent_chars),
        }


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


class AuditLog:
    """Append-only, hash-chained local record of everything that left the machine."""

    def __init__(self, root: Path):
        self.root = root
        self.root.mkdir(parents=True, exist_ok=True)
        self._cached_hash: tuple[str, str] | None = None  # (path, last record_hash)

    def _path(self) -> Path:
        return self.root / f"audit-{datetime.now().strftime('%Y%m%d')}.jsonl"

    def _prev_hash(self, path: Path) -> str:
        if self._cached_hash and self._cached_hash[0] == str(path):
            return self._cached_hash[1]
        last = ""
        if path.exists():
            try:
                for line in reversed(path.read_text(encoding="utf-8").splitlines()):
                    if not line.strip():
                        continue
                    try:
                        last = str(json.loads(line).get("record_hash") or "")
                    except json.JSONDecodeError:
                        last = ""
                    break
            except OSError:
                last = ""
        self._cached_hash = (str(path), last)
        return last

    def record(
        self,
        *,
        run_id: str,
        kind: str,
        tool: str | None = None,
        payload: Any = None,
        tokens: int = 0,
        level: str = "aggregate",
        extra: dict[str, Any] | None = None,
        payload_text: str | None = None,
    ) -> None:
        """Append an audit record.

        ``payload`` is the sanitised outbound object; ``payload_text`` may be
        passed instead when the outbound text is not a JSON object (system
        prompt / user message).  ``extra`` carries reproducibility fields such
        as ``digest_sha256``, ``sql_hash`` or ``data_value_touched``.
        """
        if payload_text is None and payload is not None:
            try:
                payload_text = json.dumps(payload, ensure_ascii=False, default=str)
            except (TypeError, ValueError):
                payload_text = str(payload)
        payload_text = payload_text or ""
        keys: list[str] = []
        if isinstance(payload, dict):
            keys = list(payload.keys())[:40]
        path = self._path()
        prev = self._prev_hash(path)
        entry: dict[str, Any] = {
            "ts": now_iso(),
            "run_id": run_id,
            "kind": kind,
            "tool": tool,
            "keys": keys,
            "chars": len(payload_text),
            "tokens": tokens,
            "privacy_level": level,
            "payload_sha256": _sha256(payload_text) if payload_text else None,
            "prev_hash": prev,
        }
        if extra:
            entry.update(extra)
        body = {k: v for k, v in entry.items() if k != "record_hash"}
        entry["record_hash"] = _sha256(json.dumps(body, ensure_ascii=False, sort_keys=True, default=str))
        try:
            with path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(entry, ensure_ascii=False, default=str) + "\n")
            self._cached_hash = (str(path), entry["record_hash"])
        except OSError:
            pass

    def recent(self, limit: int = 100) -> list[dict]:
        if not self._path().exists():
            return []
        lines = self._path().read_text(encoding="utf-8").splitlines()[-limit:]
        out: list[dict] = []
        for line in lines:
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                continue
        return out


def verify_audit_file(path: Path) -> tuple[bool, int, str]:
    """Verify the hash chain of an audit JSONL file.

    Returns ``(ok, record_count, first_error)``.  Records written before the
    round-5 hash-chain change have no ``record_hash`` and are reported as a
    broken chain (honest: they cannot be verified).
    """
    if not path.exists():
        return False, 0, "audit file missing"
    prev = ""
    count = 0
    for i, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            entry = json.loads(line)
        except json.JSONDecodeError as exc:
            return False, count, f"line {i}: invalid json ({exc})"
        count += 1
        if entry.get("prev_hash") != prev:
            return False, count, f"line {i}: prev_hash mismatch"
        stored = entry.get("record_hash")
        body = {k: v for k, v in entry.items() if k != "record_hash"}
        expected = _sha256(json.dumps(body, ensure_ascii=False, sort_keys=True, default=str))
        if stored != expected:
            return False, count, f"line {i}: record_hash mismatch"
        prev = stored or ""
    return True, count, ""
