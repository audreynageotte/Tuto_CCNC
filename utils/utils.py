"""
Utilities for Part 1 - Graph basics.

Contains:
  * Network device classes (Router, Switch, Server, Firewall)
  * The reference network the participants must rebuild
  * Plotting helpers (target illustration, user graph, side-by-side)
  * A checker comparing the user's graph to the target
  * A quiz on basic graph notions (degree, adjacency matrix, features...)
"""

from __future__ import annotations

from typing import Any, Callable, Hashable, Iterable, Optional

import numpy as np

import matplotlib.pyplot as plt
from matplotlib.axes import Axes
from matplotlib.lines import Line2D
import networkx as nx


# =====================================================================
# 1. NETWORK DEVICES
# =====================================================================

class Device:
    """Base class for every network equipment (= a node of the graph).

    Class attributes (shared by all devices of the same type):
        device_type: Human-readable type of the equipment.
        color: Colour used to draw the node.
        marker: Matplotlib marker used to draw the node.
        layer: Vertical level of the node in the hierarchical layout.
    """

    device_type: str = "device"
    color: str = "#999999"
    marker: str = "o"
    layer: int = 0

    def __init__(self, name: str, cpu_load: float = 0.0) -> None:
        """Create a device.

        Args:
            name: Unique name of the device, used as the node identifier.
            cpu_load: CPU load between 0 and 1, used later as a node feature.
        """
        self.name = name
        self.cpu_load = cpu_load

    def __repr__(self) -> str:
        """Return a short representation, e.g. ``Router('R1')``."""
        return f"{self.__class__.__name__}('{self.name}')"


class Firewall(Device):
    """Firewall: entry point of the network (top layer)."""

    device_type = "firewall"
    color = "#d62728"
    marker = "h"
    layer = 3


class Router(Device):
    """Core router: routes traffic between the firewall and the switches."""

    device_type = "router"
    color = "#1f77b4"
    marker = "o"
    layer = 2


class Switch(Device):
    """Access switch: connects servers to the core routers."""

    device_type = "switch"
    color = "#2ca02c"
    marker = "s"
    layer = 1


class Server(Device):
    """Server: end host at the bottom of the hierarchy."""

    device_type = "server"
    color = "#ff7f0e"
    marker = "D"
    layer = 0


DEVICE_CLASSES: list[type[Device]] = [Firewall, Router, Switch, Server]

# (node_a, node_b, latency in ms)
_TARGET_LINKS: list[tuple[str, str, int]] = [
    ("FW1", "R1", 2), ("FW1", "R2", 2),
    ("R1", "R2", 1),
    ("R1", "SW1", 3), ("R2", "SW1", 4), ("R2", "SW2", 3),
    ("SW1", "SRV1", 1),
    ("SW2", "SRV2", 1), ("SW2", "SRV3", 2),
]

# =====================================================================
# 2. REFERENCE NETWORK (the one to rebuild)
# =====================================================================

def _target_devices() -> list[Device]:
    """Return the list of devices of the reference network.

    Returns:
        One instance per equipment of the target network.
    """
    return [
        Firewall("FW1", cpu_load=0.30),
        Router("R1", cpu_load=0.55), Router("R2", cpu_load=0.40),
        Switch("SW1", cpu_load=0.20), Switch("SW2", cpu_load=0.35),
        Server("SRV1", cpu_load=0.70), Server("SRV2", cpu_load=0.10), Server("SRV3", cpu_load=0.50),
    ]


def get_target_network(with_links: bool = True) -> nx.Graph:
    """Build the reference graph (the solution of the exercise).

    Params:
        with_links: If False, only the nodes are added to the graph (no edges).

    Returns:
        Undirected graph whose nodes are device names holding a ``device``
        attribute, and whose edges hold a ``latency`` attribute (ms).
    """
    G = nx.Graph()
    for dev in _target_devices():
        G.add_node(dev.name, device=dev)

    if with_links:
        for a, b, lat in _TARGET_LINKS:
            G.add_edge(a, b, latency=lat)

    return G


# =====================================================================
# 3. PLOTTING
# =====================================================================

def _get_device(G: nx.Graph, n: Hashable) -> Device:
    """Return the device stored on a node, or a generic one if missing.

    Args:
        G: Graph containing the node.
        n: Node identifier.

    Returns:
        The ``device`` attribute of the node if it is a ``Device``,
        otherwise a generic ``Device`` named after the node.
    """
    dev = G.nodes[n].get("device")
    return dev if isinstance(dev, Device) else Device(str(n))


def _hierarchical_layout(G: nx.Graph) -> dict[Hashable, tuple[float, float]]:
    """Place nodes on horizontal levels according to their device type.

    Args:
        G: Graph to lay out.

    Returns:
        Mapping node -> (x, y) position, nodes of a same layer being
        centred and sorted by name.
    """
    levels: dict[int, list[Hashable]] = {}
    for n in G.nodes:
        levels.setdefault(_get_device(G, n).layer, []).append(n)
    pos: dict[Hashable, tuple[float, float]] = {}
    for layer, nodes in levels.items():
        nodes = sorted(nodes, key=str)
        k = len(nodes)
        for i, n in enumerate(nodes):
            pos[n] = ((i - (k - 1) / 2) * 2.0, layer * 2.0)
    return pos


def draw_network(
    G: nx.Graph,
    title: str = "My network",
    ax: Optional[Axes] = None,
    show_latency: bool = True,
) -> None:
    """Draw a network graph with one colour / shape per device type.

    Args:
        G: Graph to draw (directed or undirected). Nodes should hold a
            ``device`` attribute; edges may hold a ``latency`` attribute.
        title: Title displayed above the figure.
        ax: Matplotlib axes to draw on. If None, a new figure is created
            and shown.
        show_latency: Whether to display the latency label on each edge.
    """
    own_fig = ax is None
    if own_fig:
        _, ax = plt.subplots(figsize=(10, 6))

    pos = _hierarchical_layout(G) if G.number_of_nodes() else {}

    if G.number_of_edges():
        edge_kw = dict(arrows=True, arrowsize=18, node_size=900) if G.is_directed() else {}
        nx.draw_networkx_edges(G, pos, ax=ax, width=2, edge_color="#555555", **edge_kw)
        if show_latency:
            labels = {(u, v): f"{d['latency']} ms"
                      for u, v, d in G.edges(data=True) if "latency" in d}
            nx.draw_networkx_edge_labels(G, pos, edge_labels=labels, ax=ax, font_size=8)

    for cls in DEVICE_CLASSES + [Device]:
        nodes = [n for n in G.nodes if type(_get_device(G, n)) is cls]
        if nodes:
            nx.draw_networkx_nodes(G, pos, nodelist=nodes, ax=ax, node_size=900,
                                   node_color=cls.color, node_shape=cls.marker,
                                   edgecolors="black")
    nx.draw_networkx_labels(G, pos, ax=ax, font_size=8, font_weight="bold",
                            font_color="white")

    legend = [Line2D([0], [0], marker=c.marker, color="w", markerfacecolor=c.color,
                     markeredgecolor="black", markersize=12, label=c.device_type)
              for c in DEVICE_CLASSES]
    ax.legend(handles=legend, loc="upper left", frameon=False)
    ax.set_title(f"{title}  ({G.number_of_nodes()} nodes, {G.number_of_edges()} edges)")
    ax.axis("off")
    ax.margins(0.15)
    if own_fig:
        plt.show()


def show_target_network() -> None:
    """Display the illustration of the network to rebuild."""
    draw_network(get_target_network(), title="Target network")


def compare_with_target(G: nx.Graph) -> None:
    """Draw the user's graph next to the target network.

    Args:
        G: Graph built by the participant.
    """
    _, axes = plt.subplots(1, 2, figsize=(18, 6))
    draw_network(get_target_network(), title="Target", ax=axes[0])
    draw_network(G, title="Your network", ax=axes[1])
    plt.show()


# =====================================================================
# 4. CHECKER
# =====================================================================

def _as_undirected_edges(edges: Iterable[tuple[Hashable, Hashable]]) -> set[frozenset]:
    """Convert edges to a set of unordered pairs, so that (a, b) == (b, a).

    Args:
        edges: Iterable of (u, v) edges.

    Returns:
        Set of frozensets {u, v}.
    """
    return {frozenset(e) for e in edges}


def check_network(G: nx.Graph) -> bool:
    """Compare the user's graph with the target and print feedback.

    Checks the nodes, the device type stored on each node, the links and
    their latency, and prints every difference found.

    Args:
        G: Graph built by the participant.

    Returns:
        True if the graph matches the target, False otherwise.
    """
    T = get_target_network()
    ok = True

    missing_nodes = set(T.nodes) - set(G.nodes)
    extra_nodes = set(G.nodes) - set(T.nodes)
    if missing_nodes:
        ok = False
        print(f"✖ Missing nodes : {sorted(missing_nodes)}")
    if extra_nodes:
        ok = False
        print(f"✖ Unexpected nodes : {sorted(extra_nodes, key=str)}")

    for n in set(T.nodes) & set(G.nodes):
        expected = type(T.nodes[n]["device"])
        got = G.nodes[n].get("device")
        if not isinstance(got, expected):
            ok = False
            print(f"✖ Node {n} should hold a {expected.__name__} object "
                  f"in attribute 'device' (got {got!r})")

    missing_edges = _as_undirected_edges(T.edges) - _as_undirected_edges(G.edges)
    extra_edges = _as_undirected_edges(G.edges) - _as_undirected_edges(T.edges)
    if missing_edges:
        ok = False
        print(f"✖ Missing links : {sorted(tuple(sorted(e)) for e in missing_edges)}")
    if extra_edges:
        ok = False
        print(f"✖ Unexpected links : {sorted(tuple(sorted(e, key=str)) for e in extra_edges)}")

    for u, v, d in T.edges(data=True):
        if G.has_edge(u, v) and G.edges[u, v].get("latency") != d["latency"]:
            ok = False
            print(f"✖ Wrong latency on {u}-{v}: expected {d['latency']} ms, "
                  f"got {G.edges[u, v].get('latency')}")

    if ok:
        print("✓ Well done! Your network matches the target.")
    return ok


# =====================================================================
# 5. QUIZ ON GRAPH BASICS
# =====================================================================

FEATURE_TYPES: list[str] = ["firewall", "router", "switch", "server"]


def _normalize(answer: Any) -> Any:
    """Normalize an answer so that equivalent forms compare equal.

    Strings are stripped and upper-cased, lists / tuples / sets of strings
    become sets, other sequences become tuples of ints/floats.

    Args:
        answer: Raw answer typed by the participant.

    Returns:
        A normalized, comparable version of the answer.
    """
    if isinstance(answer, str):
        return answer.strip().upper()
    if isinstance(answer, (set, frozenset)):
        return {_normalize(a) for a in answer}
    if isinstance(answer, (list, tuple, np.ndarray)):
        items = list(np.asarray(answer).ravel()) if isinstance(answer, np.ndarray) else list(answer)
        if items and all(isinstance(a, str) for a in items):
            return {_normalize(a) for a in items}
        return tuple(float(a) for a in items)
    if isinstance(answer, (bool, np.bool_)):
        return bool(answer)
    if isinstance(answer, (int, float, np.integer, np.floating)):
        return float(answer)
    return answer


def _build_quiz() -> dict[str, tuple[Any, Callable[[Any], str], str]]:
    """Build the quiz questions from the target network.

    Expected answers are computed from the reference graph, so the quiz
    stays consistent if the target network changes.

    Returns:
        Mapping question id -> (expected answer, function building the
        success explanation, hint shown on a wrong answer).
    """
    T = get_target_network()
    nodes = list(T.nodes)
    A = nx.to_numpy_array(T, nodelist=nodes, weight=None)
    deg = dict(T.degree())
    top = max(deg, key=deg.get)
    i, j = nodes.index("R1"), nodes.index("SW2")
    router_vec = [1.0 if t == "router" else 0.0 for t in FEATURE_TYPES]
    hops = nx.shortest_path_length(T, "SRV1", "SRV3")
    T_fail = T.copy()
    T_fail.remove_node("R2")
    alive = sum(1 for n in T_fail if _get_device(T, n).device_type == "server"
                and nx.has_path(T_fail, "FW1", n))

    return {
        "q1": (deg["SW2"],
               lambda a: f"SW2 is linked to {sorted(T.neighbors('SW2'))}: "
                         f"{deg['SW2']} links, so its degree is {deg['SW2']}.",
               "The degree of a node is its number of links. Count the edges touching SW2."),
        "q2": (T.number_of_edges(),
               lambda a: f"There are {T.number_of_edges()} links between "
                         f"{T.number_of_nodes()} devices.",
               "Count the lines in the target drawing (or use G.number_of_edges())."),
        "q3": (top,
               lambda a: f"{top} has {deg[top]} links: it is the most connected device, "
                         "and therefore a critical point of the network.",
               "Compute the degree of each device and take the largest one."),
        "q4": (set(T.neighbors("SW1")),
               lambda a: f"The neighbours of SW1 are the devices directly linked to it: "
                         f"{sorted(T.neighbors('SW1'))}.",
               "Neighbours are the devices at the other end of each link of SW1."),
        "q5": (A.shape,
               lambda a: f"A is {A.shape[0]} x {A.shape[1]}: one row and one column "
                         "per node, whatever the number of edges.",
               "The adjacency matrix has one row AND one column per node."),
        "q6": (A[i, j],
               lambda a: f"A[{i}, {j}] = {int(A[i, j])}: R1 and SW2 are not directly "
                         "linked (traffic must go through R2).",
               f"Row {i} is R1, column {j} is SW2. Are they directly linked?"),
        "q7": (bool((A == A.T).all()),
               lambda a: "Yes: the graph is undirected, so if i is linked to j, "
                         "j is linked to i, and A[i, j] = A[j, i].",
               "Think about it: in an undirected graph, is the link R1-R2 "
                         "the same as R2-R1?"),
        "q8": (A.sum(),
               lambda a: f"The sum is {int(A.sum())} = 2 x {T.number_of_edges()} edges: "
                         "each edge appears twice in A (A[i, j] and A[j, i]). "
                         "Summing a row gives the degree of the node.",
               "Each row sums to the degree of the node... and each edge is counted "
               "from both of its ends."),
        "q9": ((T.number_of_nodes(), len(FEATURE_TYPES) + 1),
               lambda a: f"X is {T.number_of_nodes()} x {len(FEATURE_TYPES) + 1}: one row "
                         f"per node, {len(FEATURE_TYPES)} one-hot columns for the device "
                         "type + 1 column for the CPU load.",
               "One row per node; count the columns: one-hot type + CPU load."),
        "q10": (tuple(router_vec),
                lambda a: f"A router is encoded as {[int(v) for v in router_vec]}: a single 1 "
                          f"at the position of 'router' in {FEATURE_TYPES}.",
                f"One-hot encoding: a single 1 at the position of 'router' in {FEATURE_TYPES}, "
                "0 elsewhere."),
        "q11": (hops,
                lambda a: f"{hops} hops: " + " -> ".join(nx.shortest_path(T, 'SRV1', 'SRV3'))
                          + ". This is the shortest path length (unweighted).",
                "Follow the links from SRV1 to SRV3 and count the edges, not the nodes."),
        "q12": (alive,
                lambda a: f"Only {alive} server(s) can still reach FW1: SW2 is linked to R2 "
                          "only, so SRV2 and SRV3 become isolated. R2 is a single point of "
                          "failure for them.",
                "Remove R2 from the drawing and check which servers still have a path to FW1."),
    }


def check_answer(question: str, answer: Any) -> bool:
    """Check the participant's answer to a quiz question and explain it.

    Args:
        question: Question id, e.g. ``"q1"``.
        answer: The participant's answer (number, string, list, tuple...).

    Returns:
        True if the answer is correct, False otherwise.
    """
    quiz = _build_quiz()
    if question not in quiz:
        raise ValueError(f"Unknown question '{question}'. Available: {list(quiz)}")
    if answer is None or answer is ...:
        print("✍️ Type your answer first!")
        return False

    expected, explain, hint = quiz[question]
    if isinstance(expected, bool) and isinstance(answer, str):
        answer = answer.strip().lower() in {"yes", "y", "true"}
    correct = _normalize(answer) == _normalize(expected)
    if correct:
        print(f"✓ Exactly! {explain(answer)}")
    else:
        print(f"✖ Not quite. Hint: {hint}")
    return correct
