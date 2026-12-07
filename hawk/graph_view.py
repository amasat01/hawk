# Copyright 2026 Alessandro Masat
# SPDX-License-Identifier: Apache-2.0

"""Drawing a built graph with matplotlib: :func:`plot`, the picture beside the text of ``show``.

The layout is the library's own description of the graph: a node sits in the column of its schedule level, and below the
nodes of its level that come before it in recording order. matplotlib is an optional extra, imported when a graph is drawn.
"""

from __future__ import annotations

from types import MappingProxyType

from .errors import HawkError

_EDGE_STYLES = MappingProxyType(
    {
        "RAW": "-",
        "WAR": "--",
        "WAW": "--",
        "WAIT": "-",
        "JOIN": "-",
        "ORDER": ":",
    }
)
_EDGE_WIDTHS = MappingProxyType({"WAIT": 2.2})
_COLUMN_GAP = 2.0
_NODE_BOX = MappingProxyType(
    {"boxstyle": "round,pad=0.3", "facecolor": "white", "edgecolor": "black"}
)


def plot(pipeline, ax=None, *, edge_labels: bool = True, show_schedule: bool = True):
    """Draw the built graph ``pipeline`` into ``ax`` and return the figure that holds it.

    Each node is a labelled box (gid ``node``) placed at its level, each edge an arrow (a patch) styled by its kind, and, with
    ``edge_labels``, the plane an edge carries is written on it (gid ``edge-label``). With ``show_schedule`` the columns are
    named by level. Without ``ax`` a new figure is made, outside pyplot's state.
    """
    try:
        from matplotlib.figure import Figure
        from matplotlib.patches import FancyArrowPatch
    except ModuleNotFoundError as error:
        raise HawkError(
            "Graph.plot: matplotlib is not installed; install it, or print the graph with show() or to_dot()"
        ) from error
    labels, edges, levels = (
        pipeline.node_labels(),
        pipeline.edges(),
        pipeline.schedule(),
    )
    if ax is None:
        ax = Figure(
            figsize=(
                2.2 * max(len(levels), 1),
                1.0 + 0.7 * max((len(level) for level in levels), default=1),
            )
        ).subplots()
    position = {
        node: (_COLUMN_GAP * column, -row)
        for column, level in enumerate(levels)
        for row, node in enumerate(level)
    }
    for node in range(len(labels)):
        x, y = position[node]
        ax.text(
            x,
            y,
            f"{node} {labels[node]}",
            ha="center",
            va="center",
            bbox=dict(_NODE_BOX),
            gid="node",
            zorder=3,
        )
    for edge in edges:
        (x0, y0), (x1, y1) = position[edge.src], position[edge.dst]
        ax.add_patch(
            FancyArrowPatch(
                (x0, y0),
                (x1, y1),
                arrowstyle="-|>",
                linestyle=_EDGE_STYLES[edge.kind],
                linewidth=_EDGE_WIDTHS.get(edge.kind, 1.0),
                shrinkA=14,
                shrinkB=14,
                mutation_scale=10,
            )
        )
        if edge_labels and edge.plane:
            ax.text(
                (x0 + x1) / 2,
                (y0 + y1) / 2,
                edge.plane,
                ha="center",
                va="bottom",
                fontsize=8,
                gid="edge-label",
            )
    ax.set_xlim(-1.0, _COLUMN_GAP * max(len(levels) - 1, 0) + 1.0)
    ax.set_ylim(-max((len(level) for level in levels), default=1), 1.0)
    ax.set_yticks([])
    if show_schedule:
        ax.set_xticks(
            [_COLUMN_GAP * column for column in range(len(levels))],
            [f"level {column}" for column in range(len(levels))],
        )
    else:
        ax.set_xticks([])
    return ax.figure
