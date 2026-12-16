from __future__ import annotations

from typing import Any

# Muted, low-saturation palette. Deliberately less "primary colors" than the
# Plotly defaults so the charts sit calmly inside the warm UI.
PALETTE = [
    "#6F8FD3",
    "#82A596",
    "#D9A47C",
    "#C28FA7",
    "#9C9EC2",
    "#D7BF8C",
    "#8AB4C4",
    "#B98A7C",
    "#A9B4C2",
    "#8E7CC3",
]

FONT_FAMILY = (
    '"Segoe UI Variable Text", "Segoe UI", "Microsoft YaHei UI", '
    '"Microsoft YaHei", "PingFang SC", sans-serif'
)
INK = "#3B404A"
MUTED = "#8F95A3"
GRID = "rgba(58, 63, 74, 0.07)"
PAPER = "rgba(0,0,0,0)"
BORDER = "#ECE8E0"


def base_layout(
    title: str = "",
    *,
    x_title: str | None = None,
    y_title: str | None = None,
    height: int = 380,
    showlegend: bool = False,
    **overrides: Any,
) -> dict[str, Any]:
    # The chart card already renders the title and caption. Keeping the canvas
    # title-free removes the duplicated "Python plot" look and gives the data
    # more breathing room.
    layout: dict[str, Any] = {
        "template": "plotly_white",
        "paper_bgcolor": PAPER,
        "plot_bgcolor": PAPER,
        "font": {"family": FONT_FAMILY, "size": 12, "color": INK},
        "colorway": PALETTE,
        "margin": {"l": 58, "r": 30, "t": 40, "b": 52},
        "height": height,
        "hovermode": "closest",
        "hoverlabel": {
            "bgcolor": "rgba(255,255,255,0.97)",
            "bordercolor": BORDER,
            "font": {"color": INK, "family": FONT_FAMILY, "size": 12},
        },
        "xaxis": {
            "showgrid": False,
            "showline": False,
            "zeroline": False,
            "ticks": "",
            "ticklen": 0,
            "tickfont": {"size": 10.5, "color": MUTED},
            "title": {
                "text": x_title or "",
                "font": {"size": 11, "color": MUTED},
                "standoff": 10,
            },
            "automargin": True,
            "separatethousands": True,
            "exponentformat": "SI",
        },
        "yaxis": {
            "showgrid": True,
            "gridcolor": GRID,
            "gridwidth": 1,
            "griddash": "dot",
            "showline": False,
            "zeroline": False,
            "ticks": "",
            "ticklen": 0,
            "tickfont": {"size": 10.5, "color": MUTED},
            "title": {
                "text": y_title or "",
                "font": {"size": 11, "color": MUTED},
                "standoff": 10,
            },
            "automargin": True,
            "separatethousands": True,
            "exponentformat": "SI",
        },
        "showlegend": showlegend,
        "legend": {
            "orientation": "h",
            "yanchor": "bottom",
            "y": 1.02,
            "x": 0,
            "font": {"size": 10.5, "color": MUTED},
            "itemsizing": "constant",
            "bgcolor": "rgba(0,0,0,0)",
        },
    }
    layout.update(overrides)
    return layout


def apply(fig, **kwargs):
    fig.update_layout(**base_layout(**kwargs))
    fig.update_xaxes(automargin=True)
    fig.update_yaxes(automargin=True)
    return fig
