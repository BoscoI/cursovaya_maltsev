from flask import Flask, request, jsonify, render_template
import networkx as nx
from networkx.algorithms.community import louvain_communities, asyn_lpa_communities, modularity
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import io
import base64
import random
import time

# Пытаемся импортировать библиотеки для Leiden
try:
    import igraph as ig
    import leidenalg as la
    LEIDEN_AVAILABLE = True
except ImportError:
    LEIDEN_AVAILABLE = False

app = Flask(__name__)

@app.route('/')
def index():
    return render_template('index.html')

def generate_graph(n_nodes, avg_degree):
    random.seed(42)
    m_edges = int(n_nodes * avg_degree / 2)
    G = nx.gnm_random_graph(n_nodes, m_edges, seed=42)
    for i in range(0, n_nodes, 100):
        subset = list(range(i, min(i + 100, n_nodes)))
        for u in subset:
            for v in subset:
                if u != v and random.random() < 0.15:
                    G.add_edge(u, v)
    return G

@app.route('/api/cluster', methods=['POST'])
def cluster_api():
    data = request.json
    n_nodes = data.get('nodes', 1000)
    avg_degree = data.get('degree', 8)
    algorithm = data.get('algorithm', 'louvain')
    
    if n_nodes < 10 or avg_degree < 2:
        return jsonify({"error": "Некорректные параметры (минимум 10 вершин и степень 2)"}), 400

    try:
        start_time = time.time()
        G = generate_graph(n_nodes, avg_degree)
        
        communities = []
        
        # --- ВЫБОР АЛГОРИТМА ---
        if algorithm == 'louvain':
            communities = louvain_communities(G, seed=42)
            title = "Louvain"
            
        elif algorithm == 'lpa':
            communities = list(asyn_lpa_communities(G, seed=42))
            title = "Label Propagation (LPA)"
            
        elif algorithm == 'leiden':
            if not LEIDEN_AVAILABLE:
                return jsonify({"error": "Библиотеки igraph и leidenalg не установлены. Установите их: pip install igraph leidenalg"}), 500
            
            # Конвертация графа NetworkX в граф igraph
            g_ig = ig.Graph(n=G.number_of_nodes(), edges=list(G.edges()))
            part = la.find_partition(g_ig, la.ModularityVertexPartition, seed=42)
            communities = [set(c) for c in part]
            title = "Leiden"
        else:
            return jsonify({"error": "Неизвестный алгоритм"}), 400

        # Подготовка данных для визуализации
        partition = {}
        for cluster_id, community in enumerate(communities):
            for node in community:
                partition[node] = cluster_id
                
        mod_score = modularity(G, communities)
        
        # Визуализация
        plt.figure(figsize=(10, 10))
        try:
            pos = nx.spring_layout(G, seed=42)
        except:
            pos = nx.circular_layout(G)
            
        cmap = plt.get_cmap('viridis', max(partition.values()) + 1)
        
        nx.draw_networkx_nodes(G, pos, nodelist=list(partition.keys()), 
                               node_size=30, cmap=cmap, node_color=list(partition.values()))
        nx.draw_networkx_edges(G, pos, alpha=0.1)
        plt.title(f"Кластеризация графа ({title})\nМодулярность: {mod_score:.4f}", fontsize=15)
        plt.axis('off')
        
        buf = io.BytesIO()
        plt.savefig(buf, format='png', bbox_inches='tight')
        buf.seek(0)
        image_base64 = base64.b64encode(buf.read()).decode('utf-8')
        plt.close()
        
        end_time = time.time()
        
        return jsonify({
            "clusters": len(communities),
            "modularity": mod_score,
            "time": end_time - start_time,
            "image": image_base64,
            "algorithm_name": title
        })

    except Exception as e:
        return jsonify({"error": str(e)}), 500

if __name__ == '__main__':
    print("Сервер запущен. Откройте в браузере: http://127.0.0.1:5000")
    app.run(debug=True, port=5000)