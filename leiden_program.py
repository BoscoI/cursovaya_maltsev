import networkx as nx
from networkx.algorithms.community import modularity
import matplotlib.pyplot as plt
import random
import time

try:
    import igraph as ig
    import leidenalg as la
    LEIDEN_AVAILABLE = True
except ImportError:
    LEIDEN_AVAILABLE = False
    print("Установите: pip install igraph leidenalg")

def generate_large_graph(n_nodes=1000, avg_degree=8, seed=42):
    random.seed(seed)
    m_edges = int(n_nodes * avg_degree / 2)
    G = nx.gnm_random_graph(n_nodes, m_edges, seed=seed)
    for i in range(0, n_nodes, 100):
        subset = list(range(i, min(i + 100, n_nodes)))
        for u in subset:
            for v in subset:
                if u != v and random.random() < 0.15:
                    G.add_edge(u, v)
    return G

def run_leiden(G, seed=42):
    if not LEIDEN_AVAILABLE:
        raise RuntimeError("Нет igraph/leidenalg")
    print("Запуск Leiden...")
    t0 = time.perf_counter()
    g = ig.Graph(n=G.number_of_nodes(), edges=list(G.edges()))
    part = la.find_partition(g, la.ModularityVertexPartition, seed=seed)
    communities = [set(c) for c in part]
    elapsed = time.perf_counter() - t0

    partition = {}
    for cid, comm in enumerate(communities):
        for node in comm:
            partition[node] = cid

    mod = modularity(G, communities)
    disconnected = sum(1 for c in communities if len(c) > 1 and not nx.is_connected(G.subgraph(c)))

    print(f"Кластеров: {len(communities)}, Q={mod:.4f}, несвязных: {disconnected}, время: {elapsed:.4f} с")
    return partition, mod, elapsed

def visualize_graph(G, partition, mod_score):
    pos = nx.spring_layout(G, seed=42)
    cmap = plt.get_cmap('viridis', max(partition.values()) + 1)
    plt.figure(figsize=(12, 12))
    nx.draw_networkx_nodes(G, pos, nodelist=list(partition.keys()),
                           node_size=30, cmap=cmap,
                           node_color=list(partition.values()))
    nx.draw_networkx_edges(G, pos, alpha=0.1)
    plt.title(f"Кластеризация графа (Leiden)\nМодулярность: {mod_score:.4f}", fontsize=15)
    plt.axis('off')
    plt.show()

if __name__ == "__main__":
    G = generate_large_graph(n_nodes=1000, avg_degree=8)
    print(f"Граф: {G.number_of_nodes()} вершин, {G.number_of_edges()} ребер")
    partition, mod_score, _ = run_leiden(G, seed=42)
    visualize_graph(G, partition, mod_score)