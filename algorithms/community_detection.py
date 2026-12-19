# algorithms/community_detection.py
import networkx as nx
from algorithms import progress


def label_propagation(graph, seed=None):
    """
    Apply the label propagation community detection algorithm.

    :param graph: NetworkX graph
    :param seed: Ignored; this algorithm takes no seed in networkx 3.6.
        Determinism is provided by seeding the global RNGs (random/numpy)
        before calling, which the headless runner does.
    :return: List of lists, where each sublist contains the nodes in a cluster
    """
    progress.info("Applying label_propagation_communities...")
    communities = nx.community.label_propagation_communities(graph)
    return [list(community) for community in communities]


def asyn_lpa_communities(graph, seed=None):
    """
    Apply the asynchronous label propagation algorithm.

    :param graph: NetworkX graph
    :param seed: Optional seed for reproducible results (headless mode).
    :return: List of lists, where each sublist contains the nodes in a cluster
    """
    progress.info("Applying asyn_lpa_communities...")
    communities = nx.community.asyn_lpa_communities(graph, weight="weight", seed=seed)
    return [list(community) for community in communities]


def girvan_newman(graph, seed=None):
    """
    Apply the Girvan-Newman community detection algorithm.

    :param graph: NetworkX graph
    :param seed: Ignored; this algorithm is deterministic.
    :return: List of lists, where each sublist contains the nodes in a cluster.
        networkx yields successive partitions (tuples of node sets) as edges
        are removed; the first partition (the 2-way split) is returned, as
        cluster lists must contain node indices, not sets.
    """
    progress.info("Applying girvan_newman...")
    first_partition = next(nx.community.girvan_newman(graph))
    return [list(community) for community in first_partition]


def louvain(graph, seed=None):
    """
    Apply the Louvain community detection algorithm.

    :param graph: NetworkX graph
    :param seed: Optional seed for reproducible results (headless mode).
    :return: List of lists, where each sublist contains the nodes in a cluster
    """
    progress.info("Applying louvain...")
    communities = nx.community.louvain_communities(graph, weight="weight", seed=seed)
    return [list(community) for community in communities]


def modularity(graph, seed=None):
    """
    Apply the modularity community detection algorithm.

    :param graph: NetworkX graph
    :param seed: Ignored; this algorithm is deterministic.
    :return: List of lists, where each sublist contains the nodes in a cluster
    """
    progress.info("Applying modularity...")
    communities = nx.community.modularity_max.greedy_modularity_communities(graph)
    return [list(community) for community in communities]


def kernighan_lin(graph, seed=None):
    """
    Apply the Kernighan-Lin community detection algorithm.

    :param graph: NetworkX graph
    :param seed: Optional seed for reproducible results (headless mode).
    :return: List of lists, where each sublist contains the nodes in a cluster
    """
    progress.info("Applying kernighan_lin bipartitions...")
    communities = nx.community.kernighan_lin_bisection(graph, seed=seed)
    return [list(community) for community in communities]
