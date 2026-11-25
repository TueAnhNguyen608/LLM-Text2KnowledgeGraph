import os
import json
import argparse
import networkx as nx
import matplotlib.pyplot as plt


def parse_serialized_triples(text: str) -> list[tuple[str, str, str]]:
    text = text.replace("[EOS]", "").replace("[BOS]", "").replace("[PAD]", "")
    triples = []
    for part in text.split("[SEP]"):
        segs = [s.strip() for s in part.strip().split("|")]
        if len(segs) == 3 and all(segs):
            triples.append((segs[0], segs[1], segs[2]))
    return triples


def build_knowledge_graph(serialized_texts: list[str]) -> nx.DiGraph:
    """Hợp nhất các bộ ba (Subject, Predicate, Object) thành đồ thị tri thức có hướng."""
    G = nx.DiGraph()
    for text in serialized_texts:
        for subj, pred, obj in parse_serialized_triples(text):
            G.add_node(subj, label=subj)
            G.add_node(obj, label=obj)
            if G.has_edge(subj, obj):
                existing = G[subj][obj]["relation"]
                if pred not in existing.split(" / "):
                    G[subj][obj]["relation"] = f"{existing} / {pred}"
            else:
                G.add_edge(subj, obj, relation=pred)
    return G


def summarize_kg(G: nx.DiGraph) -> dict:
    degrees = sorted(G.degree(), key=lambda x: x[1], reverse=True)
    return {
        "num_entities": G.number_of_nodes(),
        "num_relations": G.number_of_edges(),
        "density": round(nx.density(G), 6),
        "weakly_connected_components": nx.number_weakly_connected_components(G) if G.number_of_nodes() > 0 else 0,
        "top_hub_entities": [{"entity": n, "degree": d} for n, d in degrees[:10]],
    }


def export_and_visualize_kg(G: nx.DiGraph, out_dir: str = "runs/kg_output", max_nodes: int = 35):
    os.makedirs(out_dir, exist_ok=True)

    # 1. Xuất định dạng chuẩn GraphML và JSON
    nx.write_graphml(G, os.path.join(out_dir, "knowledge_graph.graphml"))
    stats = summarize_kg(G)
    kg_json = {
        "stats": stats,
        "nodes": [{"id": n} for n in G.nodes()],
        "edges": [{"source": u, "relation": d["relation"], "target": v} for u, v, d in G.edges(data=True)],
    }
    with open(os.path.join(out_dir, "knowledge_graph.json"), "w", encoding="utf-8") as f:
        json.dump(kg_json, f, indent=2, ensure_ascii=False)

    # 2. Vẽ đồ thị con trực quan (cụm liên thông lớn nhất) để chèn vào báo cáo
    if G.number_of_nodes() == 0:
        return stats

    largest_cc = max(nx.weakly_connected_components(G), key=len)
    sub_nodes = list(largest_cc)[:max_nodes]
    subG = G.subgraph(sub_nodes)

    plt.figure(figsize=(14, 10), dpi=300)
    pos = nx.spring_layout(subG, k=1.5, seed=42)
    nx.draw_networkx_nodes(subG, pos, node_size=1300, node_color="#AED6F1", edgecolors="#1B4F72", linewidths=1.5)
    nx.draw_networkx_labels(subG, pos, font_size=8, font_weight="bold")
    nx.draw_networkx_edges(subG, pos, arrows=True, arrowsize=18, edge_color="#566573", width=1.3)

    edge_labels = nx.get_edge_attributes(subG, "relation")
    nx.draw_networkx_edge_labels(subG, pos, edge_labels=edge_labels, font_size=7, font_color="#922B21")

    plt.title("Constructed Knowledge Graph (Largest Connected Subgraph)", fontsize=13, fontweight="bold")
    plt.axis("off")
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "knowledge_graph.png"))
    plt.close()
    return stats


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_jsonl", type=str, default="runs/full/predictions.jsonl")
    parser.add_argument("--field", type=str, default="pred_serialized")
    parser.add_argument("--out_dir", type=str, default="runs/kg_output")
    parser.add_argument("--limit", type=int, default=150)
    args = parser.parse_args()

    if not os.path.exists(args.input_jsonl):
        args.input_jsonl = "data/processed/test.jsonl"
        args.field = "target_serialized"

    with open(args.input_jsonl, "r", encoding="utf-8") as f:
        texts = [json.loads(line)[args.field] for line in f][: args.limit]

    kg = build_knowledge_graph(texts)
    stats = export_and_visualize_kg(kg, out_dir=args.out_dir)
    print(f"Đã xuất đồ thị KG tại {args.out_dir}:")
    print(json.dumps(stats, indent=2, ensure_ascii=False))