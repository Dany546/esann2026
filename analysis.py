import json
from typing import List, Tuple, Union

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import statsmodels.api as sm
from scipy import stats
from tqdm import tqdm

def r_kde_adjusted(x, y:
    X = sm.add_constant(x)  # adds intercept
    # X = x
    model = sm.WLS(y, X)

    results = model.fit()

    # print(results.summary())
    p_slope = results.pvalues[-1]
    p_intercept = results.pvalues[0]
    # p_intercept, p_slope = 0, *results.pvalues
    r_weighted = np.sqrt(results.rsquared)
    slope = results.params[-1]
    intercept = results.params[0]

    return slope, intercept, p_intercept, p_slope, r_weighted

def custom_boxplot_stats(vals, name=""):
    """Compute custom stats for Matplotlib bxp()"""
    try:
        n = len(vals)
        if n == 1:
            return "single", vals[0]
        vals = vals[np.isnan(vals) == False]
        n = len(vals)
        if n == 0:
            return {
                "med": np.nan,
                "q1": np.nan,
                "q3": np.nan,
                "whislo": np.nan,
                "whishi": np.nan,
                "fliers": [],
            }
        elif n <= 3:
            vals = np.sort(vals)
            return {
                "med": np.median(vals),
                "q1": vals[0],
                "q3": vals[-1],
                "whislo": vals[0],
                "whishi": vals[-1],
                "fliers": [],
            }
        else:
            # fallback: median ± min/max
            vals = np.sort(vals)
            return {
                "med": np.median(vals),
                "q1": vals[1],
                "q3": vals[-2],
                "whislo": (vals[0] + vals[1]) / 2,
                "whishi": (vals[-2] + vals[-1]) / 2,
                "fliers": [vals[0], vals[-1]],
            }
    except Exception as err:
        print(name, vals)
        raise


def custom_boxplot_stats_robust(vals, name="", risk_level=0.05):
    """Compute custom stats for Matplotlib bxp()"""
    try:
        n = len(vals)
        if n == 1:
            return "single", vals[0]
        vals = vals[np.isnan(vals) == False]
        n = len(vals)
        if n == 0:
            return {
                "med": np.nan,
                "q1": np.nan,
                "q3": np.nan,
                "whislo": np.nan,
                "whishi": np.nan,
                "fliers": [],
            }
        else:
            vals = np.sort(vals)
            fliers = vals[vals <= risk_level]
            vals = vals[vals > risk_level]
            n = n - len(fliers)
            if n == 0:
                return {
                    "med": np.nan,
                    "q1": np.nan,
                    "q3": np.nan,
                    "whislo": np.nan,
                    "whishi": np.nan,
                    "fliers": fliers,
                }
            elif n <= 3:
                vals = np.sort(vals)
                return {
                    "med": np.median(vals),
                    "q1": vals[0],
                    "q3": vals[-1],
                    "whislo": vals[0],
                    "whishi": vals[-1],
                    "fliers": fliers,
                }
            else:
                # fallback: median ± min/max
                return {
                    "med": np.median(vals),
                    "q1": vals[1],
                    "q3": vals[-2],
                    "whislo": (vals[0] + vals[1]) / 2,
                    "whishi": (vals[-2] + vals[-1]) / 2,
                    "fliers": list(fliers) + [vals[-1]],
                }
    except Exception as err:
        print(name, vals)
        raise


def plot_corr(data, class_, fig, axs):
    headers = ["class", "correlation_type", "correlation", "model", "dataset", "x", "y"]
    df_long = pd.DataFrame(data, columns=headers).fillna(0)

    sdice = "sdice" in df_long.values[0][-1]
    axes = axs[1 if sdice else 0]
    axs[0, 0].set_ylabel("Spearman Correlation")
    axs[1, 0].set_ylabel("Spearman Correlation")
    for j in [0, 1]:
        axs[j, 1].set_yticks([0.2, 0.4, 0.6, 0.8, 1.0])
        for i in range(3):
            axs[j, i].set_ylim([-0.02, 1])
        for i in range(1, 3):
            axs[j, i].set_yticklabels([""] * len(axs[j, i].get_yticks()))
        axs[j, 0].set_title("Correlation")
        axs[j, 1].set_title("Dice")
        axs[j, -1].set_title("1 - AURC")

    for icorr, corr_type_name, corr_type in zip(
        [0, 1, 2],
        ["Spearman Correlation", "Dice", "Dice AUC"],
        ["spearman", "Dice", "dice_auc"],
    ):
        ax = axes[icorr]
        subset = df_long[df_long["correlation_type"] == corr_type]

        # --- Split data ---
        # is_dist = subset["x"].astype(str).str.contains("dist", case=False, na=False)
        box_subset = subset  # [~is_dist]

        # Define consistent color palette
        unique_datasets = box_subset["dataset"].unique()
        palette = plt.get_cmap("Set2").colors[: len(unique_datasets)]
        color_map = {ds: palette[i] for i, ds in enumerate(unique_datasets)}

        # Prepare bxp data for groups
        bxp_data = []
        positions = []
        colors = []
        labels = {"names": [], "position": []}
        scatter_points = []

        x_order = (
            {
                "OOD enc": "$\\mathcal{D}$",
                "MC": "MCDO",
                "TTA": "TTA",
                "DE": "DE",
            }
            if icorr > 0
            else {
                "OOD enc": "IR2",
                "MC": "MCDO",
                "TTA": "TTA",
                "DE": "DE",
            }
        )
        span = 0.04
        step = 0.6 * span / len(unique_datasets)
        pos = -span
        scatter_bin_count = 0
        scatter_labels = []
        for x_val, x_val_name in x_order.items():
            group = box_subset[
                (box_subset["x"] == x_val)
                & (box_subset["dataset"] == unique_datasets[0])
            ]["correlation"]
            BOX = False
            dp = -0.3 * span + step / 2
            if len(group) > 1:
                BOX = True
            pos += span
            labels["names"].append(x_val_name)
            labels["position"].append(pos if BOX else pos - span / 4)
            for ids, ds_val in enumerate(unique_datasets):
                group = box_subset[
                    (box_subset["x"] == x_val) & (box_subset["dataset"] == ds_val)
                ]["correlation"]
                assert ((len(group) > 1) and BOX) or (
                    not (len(group) > 1) and not BOX
                ), f"{box_subset[(box_subset['x'] == x_val)]}"
                if len(group) == 0:
                    print(x_val)
                    continue
                if BOX:
                    stats = custom_boxplot_stats(group.values, x_val_name)
                    stats["label"] = x_val
                    bxp_data.append(stats)
                    positions.append((pos + dp) * 10)
                    colors.append(color_map[ds_val])
                else:
                    if ids == 0:
                        pos -= span / 4
                        scatter_bin_count += 1
                        scatter_labels.append(x_val)
                    scatter_points.append(
                        (
                            pos,
                            group.values[0],
                            color_map[ds_val],
                            x_val,
                        )
                    )
                    if ids == len(unique_datasets) - 1:
                        pos -= span / 4
                dp += step
        ax.set_xlim(
            [labels["position"][0] * 10 - 0.15, labels["position"][-1] * 10 + 0.15]
        )
        for yy in [0.2, 0.4, 0.6, 0.8]:
            ax.axhline(
                yy,
                xmin=labels["position"][0] * 10 - 0.05,
                xmax=labels["position"][-1] * 10 + 0.05,
                color="gray",
                linestyle=":",
                alpha=0.3,
            )

        # Plot boxes
        if bxp_data:
            for color in [["white"] * len(colors), colors]:
                bxp_boxes = ax.bxp(
                    bxp_data,
                    positions=np.array(positions),
                    widths=0.9 * step * 10,
                    showfliers=True,
                    patch_artist=True,
                    medianprops=dict(
                        color="white" if color[0] == "white" else "black",
                        linewidth=1.5,
                        alpha=0.6,
                    ),
                    flierprops=dict(
                        marker="o",
                        markerfacecolor="white",
                        markeredgecolor="white" if color[0] == "white" else "gray",
                        markersize=3,
                        alpha=1 if color[0] == "white" else 0.6,
                    ),
                    boxprops=dict(
                        color="white" if color[0] == "white" else "black",
                        linewidth=1.0,
                        alpha=1 if color[0] == "white" else 0.6,
                    ),
                )
                for patch, color in zip(bxp_boxes["boxes"], color):
                    patch.set_facecolor(color)

        # Plot single-value groups as scatter
        for pos_val, val, color, _ in scatter_points:
            # spos_val = pos_val + pos + span * 0.375 + span * 0.125 * 1.2
            ax.scatter(
                pos_val * 10,
                val,
                color=color,
                edgecolor="black",
                zorder=3,
                s=40,
                label=unique_datasets[list(color_map.values()).index(color)],
            )
            print(val)
        if True:  # icorr > 0:
            ax.tick_params(axis="x", length=0, which="both")
            ax.set_xticks(np.array(labels["position"]) * 10)
            ax.set_xticklabels(
                [
                    "OOD",
                    "MCDO",
                    "TTA",
                    "DE",
                ]
            )
        if False:
            ax.tick_params(axis="x", length=0, which="both")
            # sep = [
            #     # (labels["position"][2] * 1.5 + labels["position"][3]) * 10 / 2.5,
            #     (labels["position"][1] + labels["position"][2]) * 5,
            #     (labels["position"][3] + labels["position"][4]) * 5,
            #     # (labels["position"][9] * 1.5 + labels["position"][10]) * 10 / 2.5,
            #     labels["position"][-1] * 10,
            # ]
            ax.set_xticks(
                []  # (labels["position"][0] + labels["position"][1]) * 5]
                + list(np.array(labels["position"][:]) * 10),
            )
            ax.set_xticklabels(
                [
                    "OOD",
                    "MCDO",
                    "TTA",
                    "DE",
                    # "MCDO",
                    # "TTA",
                    # "DE",
                ],
            )
            # ax2 = ax.twiny()
            # ax2.set_xlim(
            #     [labels["position"][0] * 10 - 0.25, labels["position"][-1] * 10 + 0.05]
            # )
            # ax2.set_xticks(
            #     [
            #         labels["position"][0] * 10,
            #         labels["position"][1] * 10,
            #         (labels["position"][2] + labels["position"][4]) * 5,
            #         # (labels["position"][5] + labels["position"][7]) * 5,
            #     ]
            # )
            # ax2.set_xticklabels(
            #     [
            #         "MSE",
            #         "Dice",
            #         "$\mathcal{D}$",
            #         # "$\mathcal{D}_{ij}$",
            #     ],
            #     rotation=0,
            #     ha="center",
            #     fontsize=10,
            # )
            # ax2.xaxis.set_ticks_position("top")
            # ax2.xaxis.set_label_position("top")
            # ax2.spines["top"].set_position(("outward", 0))
            # ax2.tick_params(axis="x", length=0, which="both")
            # ax2.spines["top"].set_visible(False)
        # ax.set_title(f"{class_} - {corr_type} Correlation")

        # Add legend for datasets
        handles, legend_labels = ax.get_legend_handles_labels()
        by_label = dict(zip(legend_labels, handles))
        if icorr == 2:  # and not sdice:
            ax.legend(
                by_label.values(),
                by_label.keys(),
                title="Dataset",
                bbox_to_anchor=(1.02, 1.02),
                loc="upper left",
                handletextpad=0.2,
                # fontsize=8.5,
                # title_fontsize=10,
            )
    if sdice or True:
        # fake_handle = plt.Line2D([0], [0], color="white", alpha=0)
        # caption = r"$\mathbf{Figure\ 2}$. $Left$: Comparison of the Uncertainty Quantification methods, using the surface Dice score (sDice) as segmentation quality metric. $Right$: sDice of the models. Models were trained with dropout levels ranging from 0 to 0.5. For MCDO uncertainty can be estimated for 5 models with non-zero dropout, and for all models for TTA and IR. For DE, the ensemble was built with 10 models trained from different initialized."
        # import textwrap

        plt.tight_layout()
        # chars_per_inch = 11.5  # tune this empirically
        # wrap_width = int(fig.get_size_inches()[0] * 0.92 * chars_per_inch)
        # caption = "\n".join(textwrap.wrap(caption, width=wrap_width))
        # plt.legend(
        #     handles=[fake_handle],
        #     labels=[caption],
        #     loc="lower left",
        #     bbox_to_anchor=(-0.1, -0.63),  # position below axes
        #     frameon=False,
        #     handlelength=0,
        #     handletextpad=0,
        #     fontsize=12,
        # )
        plt.subplots_adjust(wspace=0.03, hspace=0.35, bottom=0.18)
        plt.savefig(f"plots/{class_}.png")
        plt.close()
    return fig, axs


def append_metrics(data, class_, drop_level, dataset, name, x, y, val_df, suff):
    # Compute correlation metrics
    Y = y.replace(f"_{suff}", "")
    normalize = ("Global" in x) or ("MSE" in x) and (not "uncertainty" in x)
    if "dice" in x.lower():
        x = val_df[x].values[val_df[y].values < 1].clip(0, 1)
    else:
        x = val_df[x].values
    if "dice" in y.lower():
        y = val_df[y].values[val_df[y].values < 1].clip(0, 1)
    else:
        y = val_df[y].values
    if normalize:
        denom = val_df[f"Foreground_{suff}"].values
        denom = 128 * 128 * 96 if "Brats" in dataset else 160 * 160 * 128
        x = x / denom

    p = r_kde_adjusted(x, y)[-1]
    s, p_spearman = stats.spearmanr(x, y)

    # Compute all metrics
    metric_names = {
        "spearman": abs(s),
        "pearson": abs(p),
        "dice_auc": 1 - dice_auc(x, y),
        # "rocauc": rocauc(val_df, x, y),
    }
    assert metric_names["dice_auc"] > 0.1, f"{metric_names['dice_auc']}"

    # Append rows
    for metric_name, value in metric_names.items():
        data.append(
            [
                class_,
                metric_name,
                value,
                drop_level,
                dataset,
                name,
                Y,
            ]
        )
    print(Y, y.mean())
    data.append(
        [
            class_,
            "Dice",
            y.mean(),
            drop_level,
            dataset,
            name,
            Y,
        ]
    )
    return data


def precision_at_robust(
    x,
    y,
    direct: bool = False,
    prec: bool = False,
    invert: bool = False,
    quality_thresholds: Union[np.ndarray, List] = np.arange(0.4, 1.0, 0.05),
    q: float = 0.02,
    n_bootstrap_sampling: int = 500,
) -> Tuple[np.ndarray, np.ndarray, List]:
    X = np.array(x)
    Y = np.array(y)
    if not invert:
        # pass
        X = np.clip(X, 0, 1)
    else:
        X = X.max() - X + 1  # invet ranks of x and ensure the max value is 1
    mask = Y < 1  # patients without tumors, either correctly segmented as such or not
    Y = Y[mask]  # Remove
    X = X[mask]  # Remove
    idx = np.argsort(X)
    X = np.clip(X[idx], 0, 1)
    Y = np.clip(Y[idx], 0, 1)
    if invert:
        Y = 0.95 * Y / Y.max()
    B = len(X)  # len of dataset
    method = "worst"
    uq_thresholds = []
    precisions = []
    CI = []
    for THY in quality_thresholds:
        # compute threshold
        Y_LOW = Y < THY
        THx = None
        vals = X[Y_LOW][::-1]
        THx = 0.0 if len(vals) == 0 else vals[min(int(q * B), len(vals) - 1)]

        fn_q = [0.0, 0.0]
        tn_q = [0.0, 0.0]

        def get_precision(x, y):
            return (
                np.sum(y[(x > THx)] >= THY) / np.sum((y >= THY))
                if prec
                else np.sum(y[(x > THx)] >= THY) / B
            )

        if direct:
            precision = get_precision(X, Y)
            accepted = Y[(X > THx)]
            fnr = np.sum(accepted < THY) / B
            fn_q = [np.mean(accepted[accepted < THY])]
            tn_q = [np.mean(accepted[accepted >= THY])]
        else:
            precision = 1.0
            if np.isnan(THx):
                pass
            elif THx == 1:
                precision = 0.0
            else:
                # associated TPR estimate
                precision_curve = []
                fnr = []
                for _ in range(n_bootstrap_sampling):
                    idx = np.random.choice(np.arange(B), size=B, replace=True)
                    x = X[idx]
                    y = Y[idx]
                    if np.sum((y >= THY)) == 0:  # trivial case
                        precision_curve.append(0.0)
                        tn_q.append(0.0)
                    else:
                        precision_curve.append(get_precision(x, y))
                        accepted = y[(x > THx)]
                        fnr.append(np.sum(accepted < THY) / B)
                        tn_q.append(np.nan_to_num(accepted[accepted >= THY]).mean())
                    fn_q.append(np.mean(y[(x > THx)]))

                if method == "mean":
                    precision = np.array(precision_curve).mean()
                elif method == "worst":
                    precision = np.quantile(
                        np.array(precision_curve), 0.05, method="lower", axis=0
                    )  # minimal bound of precision for the 'robust recall' constraint
                    fn_q = [
                        np.quantile(np.array(fn_q), 0.05, method="lower", axis=0),
                        np.quantile(np.array(fn_q), 0.95, method="higher", axis=0),
                    ]
                    tn_q = [
                        np.quantile(np.array(tn_q), 0.05, method="lower", axis=0),
                        np.quantile(np.array(tn_q), 0.95, method="higher", axis=0),
                    ]
        uq_thresholds.append(THx)
        precisions.append(precision)
        CI.append([fn_q, tn_q])

    uq_thresholds = np.array(uq_thresholds)
    precisions = np.array(precisions)

    return uq_thresholds, precisions, CI


def get_tables(table: str, pref: str) -> pd.DataFrame:
    val_df = pd.DataFrame()
    for dataset in [table]:
        with open(
            f"{dir_path}{os.sep}{dataset}_Metrics_{pref}_validation.table.json", "r"
        ) as f:
            data = json.load(f)
        val_df2 = pd.DataFrame(data["data"], columns=data["columns"])
        val_df = pd.concat((val_df, val_df2), axis=0)

    return val_df


def dice_auc(x, y):
    y = np.clip(y, 0, 1)
    dice_curve = [np.mean(y)]
    coverage = [1]
    for q in np.sort(x[x > 0])[:-1]:  # uncertainty thresholds
        if len(x[x > q]) == 0:
            continue
        dice = 1 - np.mean(y[x > q])
        dice_curve.append(dice)
        coverage.append(np.mean(x > q))
    dice_curve.append(1)
    coverage.append(0)
    dice_curve = np.array(dice_curve[::-1])
    coverage = np.array(coverage[::-1])
    auc = np.trapz(dice_curve, coverage)
    assert auc > 0.1, f"{dice_curve} {coverage}"
    return auc


def plot_exemple_scatter():
    val_df = get_tables(f"ABDO1k", "49")

    x = f"tumor_paireddiceMCd_0.3_flip_seg_mean_49"
    val_df[x] = np.clip(val_df[x].values, 0, 1)
    y = f"tumor_dice_0.3_flip_seg_UQ_meanMC_49"
    val_df[y] = np.clip(val_df[y].values, 0, 1)

    ims = [16, 14]
    scale = 0.3
    plt.rcParams.update({"font.size": 8})
    for prec in [True, False]:
        fig, axes = plt.subplots(
            1, 1, figsize=(ims[0] * scale, ims[1] * scale), dpi=200
        )
        # Set pastel palette and context
        palette = "muted"
        sns.set_palette(palette)
        palette = sns.color_palette(palette)
        sns.set_style("white")
        sns.set_context("talk")
        x = f"tumor_paireddiceMCd_0.2_flip_seg_mean_49"
        y = f"tumor_dice_0.2_flip_seg_UQ_meanMC_49"
        val_df[y] = np.clip(val_df[y].values, 0, 1)
        val_df[x] = np.clip(val_df[x].values, 0, 1)
        plt.xlabel("Certainty", fontsize=12)
        plt.ylabel("Quality (Dice)", fontsize=12)

        # Define quadrant lines (using midpoints of data as example)
        y_mid = 0.7
        x_mid = y_mid
        a, b, c = precision_at_robust(
            val_df[x],
            val_df[y],
            q=0.05,
            quality_thresholds=[y_mid],
        )
        if prec:
            accepted = val_df[x] >= a[0]
            accepted_good = accepted & (val_df[y] >= y_mid)
            accepted_bad = accepted & (val_df[y] < y_mid)
            sns.scatterplot(
                val_df[[x, y]][accepted_good],
                x=x,
                y=y,
                s=10,
                color=palette[0],
                marker="X",
            )
            sns.scatterplot(
                val_df[[x, y]][~accepted],
                x=x,
                y=y,
                s=7,
                color="darkgrey",
                alpha=0.8,
                marker="X",
            )
            sns.scatterplot(
                val_df[[x, y]][accepted_bad],
                x=x,
                y=y,
                s=10,
                color="red",
                alpha=0.8,
                marker="X",
            )
        else:
            sns.scatterplot(
                val_df[[x, y]], x=x, y=y, s=10, color=palette[0], marker="X"
            )
        # Draw vertical and horizontal lines with different colors
        if prec:
            plt.axvline(
                x=a[0],
                color=palette[3],
                linestyle="--",
                linewidth=1,
            )
            plt.text(
                a[0] - 0.03,
                -0.05,
                "$\mathcal{U}^*$",
                fontsize=12,
                color="darkred",
            )
            plt.axhline(
                y=y_mid,
                color=palette[0],
                linestyle="--",
                linewidth=1,
            )
            plt.text(
                -0.05,
                y_mid - 0.015,
                "$\mathcal{Q}$",
                fontsize=12,
                color="darkgrey",
            )
            # Double-ended arrow next to vertical line
            plt.annotate(
                "",
                xy=(a[0] - 0.08, 1),  # bottom of arrow
                xytext=(a[0] + 0.08, 1),  # top of arrow
                arrowprops=dict(arrowstyle="<->", color=palette[3], linewidth=2),
            )
            plt.text(
                (a[0]) / 2 - 0.075,
                (y_mid + 1) / 2 - 0.05,
                "Uncertain\nCorrect",
                fontsize=12,
                color="darkgrey",
            )
            plt.text(
                (a[0]) / 2 - 0.075,
                (y_mid) / 2 - 0.05,
                "Uncertain\nIncorrect",
                fontsize=12,
                color="darkgrey",
            )
        else:
            plt.axvline(
                x=x_mid,
                color="darkgrey",
                linestyle=":",
                linewidth=2,
            )
            plt.axhline(
                y=y_mid,
                color="darkgrey",
                linestyle=":",
                linewidth=2,
            )

            # Annotate quadrants
            plt.text(
                (x_mid + 1) / 2 - 0.075,
                (y_mid + 1) / 2 - 0.05,
                "Certain\nCorrect",
                fontsize=12,
                color="darkgrey",
            )
            plt.text(
                (x_mid + 1) / 2 - 0.075,
                (y_mid) / 2 - 0.05,
                "Certain\nIncorrect",
                fontsize=12,
                color="darkgrey",
            )
            plt.text(
                (x_mid) / 2 - 0.075,
                (y_mid + 1) / 2 - 0.05,
                "Uncertain\nCorrect",
                fontsize=12,
                color="darkgrey",
            )
            plt.text(
                (x_mid) / 2 - 0.075,
                (y_mid) / 2 - 0.05,
                "Uncertain\nIncorrect",
                fontsize=12,
                color="darkgrey",
            )

        # Linear regression
        x, y = val_df[x], val_df[y]
        x = x[y < 1]
        y = y[y < 1]
        slope, intercept, r_value, p_value, std_err = linregress(x, y)

        # Optional legend
        axes.set_ylim([0, 1])
        axes.set_xlim([0, 1])
        axes.set_yticks([0, 1])
        axes.set_yticklabels(["0", "1"])
        axes.yaxis.set_label_position("right")
        axes.yaxis.tick_right()
        axes.set_xticks([0, 1])
        axes.set_xticklabels(["0", "1"])
        fig.tight_layout()
        plt.savefig(f"exemple_scatter_scatter_{prec}.png")


def plot_robust():
    bin_width = 0.08
    chunk_width = 0.4
    direct = False
    shift = [0, 1]  # , 3.5]
    tables = ["Brats", "LUNG", "ABDO1k", "pancreas"]
    val_tables = []
    for table in tables:
        val_df, _ = get_tables(f"{table}", "49")
        val_tables += [val_df]
    for metric in ["dice", "sdice"]:
        varr = [[[] for _ in range(5)] for _ in range(len(tables))]  # 4x5 array
        varr_pos = [[[] for _ in range(5)] for _ in range(len(tables))]  # 4x5 array
        qual = [0.7]  # , 0.8]  # np.arange(0.4, 0.9 + 0.025, 0.025)
        for agg in ["mean"]:
            fig, axes = plt.subplots(
                2,
                2,
                figsize=(16, 8),
                sharex=True,
                dpi=400,
                gridspec_kw={
                    "height_ratios": [1.5, 1],
                    "width_ratios": [1, 1],
                },
            )
            axes = np.array(axes)
            risk_levels = [0.03, 0.03]
            for i, risk_level in enumerate(risk_levels):  #
                if i == len(risk_levels) - 1:
                    qual = [0.8]
                ax = axes[0, i]
                ax.axhline(
                    y=risk_level,
                    color="red",
                    linestyle="--",
                    alpha=0.5,
                    linewidth=0.8,
                )
                if i == 0:
                    ax.text(
                        x=-0.0075,
                        y=risk_level - 0.00875,
                        s=f"$\\mathcal{{R}} = {risk_level:.2f}$    \nGain/risk $\geq$ 1",  # text, coordinates
                        va="center",
                        ha="right",  # if i == 0 else "left",
                        color="darkred",
                        rotation=0,  # alignment
                        transform=ax.get_yaxis_transform(),  # attach to Y axis, not data X
                        # fontsize=10,
                    )
                for i_prec, (prec, direct, entropy, entropy_type) in enumerate(
                    [
                        (False, False, True, "Global"),
                        (False, False, False, "Global"),
                    ]
                ):
                    ax = axes[0 if risk_level == 0.05 else 1]
                    if entropy and agg != "mean":
                        continue
                    methods = (
                        ["MCd", "flip", "DE"]
                        if agg == "mean"
                        else ["MCd", "flip", "DE", "ckpDE"]
                    )
                    if i_prec == 0:
                        methods = ["diff"]  # , "diff encoder", "diff uns"]
                    for idm, method in enumerate(methods):
                        for ind, dataset in tqdm(enumerate(tables), total=len(tables)):
                            val_df = val_tables[ind]
                            drop_levels = [] if method == "MCd" else [0.0]
                            colors = [plt.get_cmap("Set2").colors[0]]
                            if not method == "DE":
                                drop_levels += [0.1, 0.2, 0.3, 0.4, 0.5]
                                colors += plt.get_cmap("Set2").colors[1:6]
                            curves = [[], []]
                            # ax = None  #
                            # ax = axes[i_prec][idm]
                            for drop_level, color in zip(drop_levels, colors):
                                if method == "MCd":
                                    y = f"tumor_{metric}_{drop_level}_seg{'_dist' if prec else ''}_UQ_meanMC_49"
                                    x = f"tumor_paired{metric}MCd_{drop_level}_seg{'_dist' if prec else ''}_{agg}_49"
                                    if entropy:
                                        x = f"Global_MCd_{drop_level}_seg_49"
                                        vol = (
                                            160 * 160 * 128
                                            if not dataset == "Brats"
                                            else 128 * 128 * 96
                                        )
                                        vol = (
                                            vol
                                            * val_df[
                                                f"Foreground_{drop_level}_seg{'_dist' if prec else ''}_UQ_meanMC_49"
                                            ]
                                        )
                                        val_df[x] = 1 - (val_df[x] / vol)
                                elif method == "DE":
                                    y = f"tumor_{metric}__UQ_meanDE_{drop_level}_DE{'_dist' if prec else ''}_49"
                                    x = f"tumor_paired{metric}DE_{drop_level}_DE{'_dist' if prec else ''}_{agg}_49"
                                    if entropy:
                                        x = f"Global_DE_{drop_level}_DE_49"
                                        vol = (
                                            160 * 160 * 128
                                            if not dataset == "Brats"
                                            else 128 * 128 * 96
                                        )
                                        vol = (
                                            vol
                                            * val_df[
                                                f"Foreground__UQ_meanDE_{drop_level}_DE{'_dist' if prec else ''}_49"
                                            ]
                                        )
                                        val_df[x] = 1 - (val_df[x] / vol)
                                elif method == "ckpDE":
                                    y = f"tumor_{metric}__UQ_meanDE_{drop_level}_seg{'_dist' if prec else ''}_49"
                                    x = f"tumor_paired{metric}DE_{drop_level}_seg{'_dist' if prec else ''}_{agg}_49"
                                    if entropy:
                                        x = f"Global_DE_{drop_level}_seg_49"
                                        vol = (
                                            160 * 160 * 128
                                            if not dataset == "Brats"
                                            else 128 * 128 * 96
                                        )
                                        vol = (
                                            vol
                                            * val_df[
                                                f"Foreground__UQ_meanDE_{drop_level}_seg{'_dist' if prec else ''}_49"
                                            ]
                                        )
                                        val_df[x] = 1 - (val_df[x] / vol)
                                elif method == "flip":
                                    y = f"tumor_{metric}_{drop_level}_flip_seg{'_dist' if prec else ''}_UQ_meanMC_49"
                                    x = f"tumor_paired{metric}MCd_{drop_level}_flip_seg{'_dist' if prec else ''}_{agg}_49"
                                    if entropy:
                                        x = f"Global_MCd_{drop_level}_flip_seg_49"
                                        vol = (
                                            160 * 160 * 128
                                            if not dataset == "Brats"
                                            else 128 * 128 * 96
                                        )
                                        vol = (
                                            vol
                                            * val_df[
                                                f"Foreground_{drop_level}_flip_seg_{'dist_' if prec else ''}UQ_meanMC_49"
                                            ]
                                        )
                                        val_df[x] = 1 - (val_df[x] / vol)
                                elif "diff" in method:
                                    suff = "_encoder" if "encoder" in method else "_uns"
                                    use_suff = "encoder" in method or "uns" in method
                                    y = f"tumor_{metric}_{drop_level}_30{suff if use_suff else ''}"
                                    x = f"tumor_{metric}_diff_2_{drop_level}_30{suff if use_suff else ''}"
                                elif method == "naive":
                                    y = f"tumor_{metric}_{drop_level}_30"
                                    x = f"{entropy_type}_uncertainty_{drop_level}_30"
                                    if entropy or prec:
                                        continue

                                _, precs, CI = precision_at_robust(
                                    val_df[x].values.flatten(),
                                    val_df[y].values.flatten(),
                                    q=risk_level,
                                    direct=direct,
                                    prec=False,
                                    quality_thresholds=qual,
                                    invert=metric == "adpl",
                                )
                                CI = np.array(CI)
                                curves[0].append(precs)
                                curves[1].append(CI[:, 1, 0])
                            for ic in range(len(curves[0])):
                                for jc in range(len(curves[0][ic])):
                                    min_perf = curves[0][ic][jc] <= 0
                                    if min_perf:
                                        curves[1][ic][jc] = np.nan
                            for ic, curves in enumerate(curves):
                                ax = axes[ic, i]
                                xlim = np.arange(1, len(qual) + 1) / (len(qual) + 1)
                                if method == "DE":
                                    ax.scatter(
                                        chunk_width
                                        * (
                                            idm
                                            + shift[i_prec]
                                            + xlim[0] * 0.5 / 0.8
                                            + (xlim - xlim[0]) * 0.5 / 0.8
                                        )
                                        + (np.arange(4) - 2)[ind] / (4 * 32),
                                        curves,
                                        color=plt.get_cmap("Set2").colors[ind],
                                        s=10,
                                    )
                                else:
                                    SS = (
                                        0.5 * chunk_width / 0.8
                                        if "diff" in method and i_prec == 0
                                        else 0
                                    )
                                    for curve, pos in zip(
                                        np.array(curves).T,
                                        bin_width * (ind - 1.5)
                                        + chunk_width
                                        * (idm + shift[i_prec] + xlim / 0.8),
                                        # - SS,
                                    ):
                                        for boxcolor in [
                                            "white",
                                            plt.get_cmap("Set2").colors[ind],
                                        ]:
                                            bxp_boxes = ax.bxp(
                                                [
                                                    custom_boxplot_stats_robust(
                                                        curve,
                                                        risk_level=risk_level,
                                                    )
                                                ],
                                                positions=[pos],
                                                widths=0.9 * bin_width,
                                                showfliers=boxcolor != "white",
                                                patch_artist=True,
                                                medianprops=dict(
                                                    color="black",
                                                    linewidth=1.5
                                                    if boxcolor != "white"
                                                    else 0,
                                                    alpha=0.6
                                                    if boxcolor != "white"
                                                    else 0,
                                                ),
                                                flierprops=dict(
                                                    marker="o",
                                                    markerfacecolor="white",
                                                    markeredgecolor="gray",
                                                    markersize=1.5
                                                    if boxcolor != "white"
                                                    else 0,
                                                    alpha=0.6
                                                    if boxcolor != "white"
                                                    else 0,
                                                ),
                                                boxprops=dict(
                                                    linewidth=0.8
                                                    if boxcolor != "white"
                                                    else 0,
                                                    alpha=0.6
                                                    if boxcolor != "white"
                                                    else 1,
                                                ),
                                            )
                                            bxp_boxes["boxes"][0].set_facecolor(
                                                boxcolor
                                            )
                        for iax, ax in enumerate(axes[:, i]):
                            scale = chunk_width / 0.8
                            if iax == 0:
                                ax.set_ylim([0.0, 0.8])
                                ax.set_yticks(
                                    [
                                        0.0,
                                        0.125,
                                        0.25,
                                        0.375,
                                        0.5,
                                        0.625,
                                        0.75,
                                    ]
                                )
                                if i == 0:
                                    ax.set_yticklabels(
                                        [
                                            "",
                                            "",
                                            "0.25",
                                            "",
                                            "0.5",
                                            "",
                                            "0.75",
                                        ]
                                    )
                                else:
                                    ax.set_yticklabels([""] * 7)
                            elif iax == 1:
                                ax.set_ylim([0.695, 0.95])
                                ax.set_yticks([0.7, 0.75, 0.8, 0.85, 0.9, 0.95])
                                if i == 0:
                                    ax.set_yticklabels(
                                        [
                                            "0.7",
                                            "",
                                            "0.8",
                                            "",
                                            "0.9",
                                            "",
                                        ]
                                    )
                                else:
                                    ax.set_yticklabels(["", "", "", "", "", ""])

                            ax.set_xlim(
                                [
                                    0,
                                    ((4 - 0.5) * 0.8) * scale + 0.1,
                                ]
                            )
                            xlim = np.arange(1, len(qual) + 1) / (len(qual) + 1)
                            ticks = []
                            for sh in shift:
                                if sh == 0:
                                    ticks += [
                                        ((sh + y) * 0.8 + x) * scale
                                        for y in [0]
                                        for x in xlim
                                    ]
                                else:
                                    ticks += [
                                        (x + 0.8 * (idmm + sh)) * scale
                                        for idmm in range(2)
                                        for x in xlim
                                    ]
                                    ticks += [
                                        ((2 + sh) * 0.8 + 0.125 + x) * scale
                                        for x in (xlim - xlim[0]) / 2
                                    ]
                            ax.set_xticks([])
                            ax.set_xticklabels([])
                for ax in axes[0, :]:
                    ax = ax.twiny()
                    ax.tick_params(axis="x", length=0, which="both")
                    scale = chunk_width / 0.8
                    ax.set_xlim(
                        [
                            0,
                            ((4 - 0.5) * 0.8) * scale + 0.1,
                        ]
                    )
                    ticks = []
                    s = 1 / (len(qual) + 1)
                    for sh in shift:
                        if sh == 0:
                            ticks += [((sh + x) * chunk_width) for x in [0.5]]
                        else:
                            ticks += [
                                (chunk_width * (sh + idmm + 0.5)) for idmm in range(2)
                            ]
                            ticks += [((2.25 + sh + x) * chunk_width) for x in [0]]
                    ax.set_xticks(ticks)
                    ax.set_xticklabels(
                        [
                            "OOD",
                            "MCDO",
                            "TTA",
                            "DE",
                        ]
                    )

                for ax in axes.flatten():
                    ax.grid(True, axis="y", linestyle="--", alpha=0.3)

            axes[0, 0].set_ylabel("Gain", labelpad=10)
            axes[1, 0].set_ylabel("Dice$^\mathrm{accurate}_\mathrm{low}$", labelpad=10)
            colors = plt.get_cmap("Set2").colors[:4]
            legend_handles = [
                mpatches.Patch(color=colors[0], label="Brats"),
                mpatches.Patch(color=colors[1], label="LUNG"),
                mpatches.Patch(color=colors[2], label="ABDO1k"),
                mpatches.Patch(color=colors[3], label="Pancreas"),
            ]
            plt.legend(
                handles=legend_handles,
                loc="upper right",
                title="Dataset",
                bbox_to_anchor=(0.99, 0.985),
                handletextpad=0.3,
            )
            fig.subplots_adjust(hspace=0.03, wspace=0.03, right=0.8)
            plt.tight_layout()
            plt.savefig(f"{metric}_{risk_level}.png")


def plot_baselines():
    plt.close("all")
    fig, axes = plt.subplots(
        2,
        3,
        sharex=False,
        sharey=False,
        figsize=(20, 10),
        dpi=400,
        gridspec_kw={"width_ratios": [1, 1, 1], "height_ratios": [1, 1]},
    )
    for met1, met2, class_ in [
        ["dice", "dice", "tumor"],
        # ["sdice", "sdice", "tumor"],
    ]:
        met3 = "Dice" if not class_ == "tumor" else class_
        # Example: values from a loop
        data = []
        for dataset in ["Brats", "LUNG", "ABDO1k", "pancreas"]:
            drop_levels = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5]
            val_df, _ = get_tables(f"{dataset}", "49")
            for suff in [
                "_UQ_meanDE_0.0_DE_49",
                "_UQ_meanDE_0.0_DE_dist_49",
            ]:
                for y in [f"{class_}_{met1}_{suff}"]:
                    drop_level = "0.0"
                    for x, name in zip(
                        [
                            f"{met3}_paired{met2}DE_{drop_level}_DE_mean_49",
                            f"Global_DE_{drop_level}_DE_49",
                        ]
                        if "dist" not in suff
                        else [
                            f"{met3}_paired{met2}DE_{drop_level}_DE_dist_mean_49",
                        ],
                        ["DE", "DE H"] if "dist" not in suff else ["DE dist"],
                    ):
                        data = append_metrics(
                            data,
                            class_,
                            drop_level,
                            dataset,
                            name,
                            x,
                            y,
                            val_df,
                            suff,
                        )
            for drop_level in drop_levels:
                if drop_level > 0.0:
                    for suff in [
                        f"{drop_level}_seg_UQ_meanMC_49",
                        f"{drop_level}_seg_dist_UQ_meanMC_49",
                    ]:
                        for y in [f"{class_}_{met1}_{suff}"]:
                            for x, name in zip(
                                [
                                    f"{met3}_paired{met2}MCd_{drop_level}_seg_mean_49",
                                    f"Global_MCd_{drop_level}_seg_49",
                                ]
                                if "dist" not in suff
                                else [
                                    f"{met3}_paired{met2}MCd_{drop_level}_seg_dist_mean_49",
                                ],
                                ["MC", "MC H"] if "dist" not in suff else ["MC dist"],
                            ):
                                data = append_metrics(
                                    data,
                                    class_,
                                    drop_level,
                                    dataset,
                                    name,
                                    x,
                                    y,
                                    val_df,
                                    suff,
                                )
                for suff in [
                    f"{drop_level}_flip_seg_UQ_meanMC_49",
                    f"{drop_level}_flip_seg_dist_UQ_meanMC_49",
                ]:
                    for y in [f"{class_}_{met1}_{suff}"]:
                        for x, name in zip(
                            [
                                f"{met3}_paired{met2}MCd_{drop_level}_flip_seg_mean_49",
                                f"Global_MCd_{drop_level}_flip_seg_49",
                            ]
                            if "dist" not in suff
                            else [
                                f"{met3}_paired{met2}MCd_{drop_level}_flip_seg_dist_mean_49",
                            ],
                            ["TTA", "TTA H"] if "dist" not in suff else ["TTA dist"],
                        ):
                            data = append_metrics(
                                data,
                                class_,
                                drop_level,
                                dataset,
                                name,
                                x,
                                y,
                                val_df,
                                suff,
                            )
                for suff in [
                    f"_UQ_meanDE_{drop_level}_seg_49",
                    f"_UQ_meanDE_{drop_level}_seg_dist_49",
                ]:
                    for y in [f"{class_}_{met1}_{suff}"]:
                        for x, name in zip(
                            [
                                f"{met3}_paired{met2}DE_{drop_level}_seg_mean_49",
                                f"DE_{drop_level}_seg_49",
                            ]
                            if "dist" not in suff
                            else [
                                f"{met3}_paired{met2}DE_{drop_level}_seg_dist_mean_49",
                            ],
                            ["ckpDE", "ckpDE H"]
                            if "dist" not in suff
                            else ["ckpDE dist"],
                        ):
                            data = append_metrics(
                                data,
                                class_,
                                drop_level,
                                dataset,
                                name,
                                x,
                                y,
                                val_df,
                                suff,
                            )
                suff = f"{drop_level}_30"
                for y in [f"{class_}_{met1}_{suff}"]:
                    for x, name in zip(
                        [
                            f"{met3}_{met1}_diff_2_{drop_level}_30",
                            f"MSE_0_{drop_level}_30",
                            f"Global_uncertainty_{drop_level}_30",
                            f"Global_uncertainty_{drop_level}_30_2",
                            f"Global_entropy_union_diff_2_{drop_level}_30",
                        ],
                        ["OOD", "MSE", "Naive", "Naive 2", "entropy"],
                    ):
                        data = append_metrics(
                            data,
                            class_,
                            drop_level,
                            dataset,
                            name,
                            x,
                            y,
                            val_df,
                            suff,
                        )
                suff = f"{drop_level}_flip_seg_UQ_meanMC_49"  #
                suff = f"{drop_level}_30"
                for y in [f"{class_}_{met1}_{suff}"]:
                    for x, name in zip(
                        [
                            f"{met3}_{met1}_diff_2_{drop_level}_30",
                            f"MSE_0_{drop_level}_30",
                        ],
                        [
                            "OOD enc",
                            "MSE enc",
                        ],
                    ):
                        data = append_metrics(
                            data,
                            class_,
                            drop_level,
                            dataset,
                            name,
                            x,
                            y,
                            val_df,
                            f"{drop_level}_30",
                        )
                suff = f"{drop_level}_30"
                for y in [f"{class_}_{met1}_{suff}"]:
                    for x, name in zip(
                        [
                            f"{met3}_{met1}_diff_2_{drop_level}_30",
                            f"MSE_0_{drop_level}_30",
                        ],
                        [
                            "OOD uns",
                            "MSE uns",
                        ],
                    ):
                        data = append_metrics(
                            data,
                            class_,
                            drop_level,
                            dataset,
                            name,
                            x,
                            y,
                            val_df,
                            f"{drop_level}_30",
                        )
        with open(f"{class_}_{met1}.json", "w") as f:
            json.dump(data, f)
        fig, axes = plot_corr(data, f"{class_}_{met1}", fig, axes)
