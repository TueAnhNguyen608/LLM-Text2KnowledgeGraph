import os
import json
import argparse
import networkx as nx
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


# Map các relation đồng nghĩa mô hình hay sinh lệch (đã bỏ length/author để tránh giảm F1 ở MeanOfTransportation/WrittenWork)
RELATION_MAP = {
    "duration": "runtime",
    "composer": "musicComposer",
    "field": "professionalField",
    "fieldOfStudy": "professionalField",
}


def clean_label(text: str) -> str:
    text = text.replace("[EOS]", "").replace("[BOS]", "").replace("[PAD]", "").replace("[UNK]", " ")
    return " ".join(text.split())


def normalize_value(text: str) -> str:
    s = clean_label(str(text))
    # Chỉ chuẩn hóa dấu trừ Unicode (−) thành dấu trừ ASCII (-)
    # Giữ nguyên đơn vị trong ngoặc đơn để khớp với gold_triples của MeanOfTransportation/Company
    s = s.replace("−", "-")
    return s


def normalize_relation(pred: str) -> str:
    p = clean_label(str(pred))
    return RELATION_MAP.get(p, p)


def parse_serialized_triples(text: str) -> list[tuple[str, str, str]]:
    text = text.replace("[EOS]", "").replace("[BOS]", "").replace("[PAD]", "")
    triples = []
    for part in text.split("[SEP]"):
        segs = [s.strip() for s in part.strip().split("|")]
        if len(segs) == 3 and all(segs):
            subj = normalize_value(segs[0])
            pred = normalize_relation(segs[1])
            obj = normalize_value(segs[2])
            if subj and pred and obj:
                triples.append((subj, pred, obj))
    return triples


def build_knowledge_graph(serialized_texts: list[str]) -> nx.DiGraph:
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


def export_and_visualize_kg(G: nx.DiGraph, out_dir: str = "runs/kg_output", max_nodes: int = 25):
    os.makedirs(out_dir, exist_ok=True)

    nx.write_graphml(G, os.path.join(out_dir, "knowledge_graph.graphml"))
    stats = summarize_kg(G)
    kg_json = {
        "stats": stats,
        "nodes": [{"id": n} for n in G.nodes()],
        "edges": [{"source": u, "relation": d["relation"], "target": v} for u, v, d in G.edges(data=True)],
    }
    with open(os.path.join(out_dir, "knowledge_graph.json"), "w", encoding="utf-8") as f:
        json.dump(kg_json, f, indent=2, ensure_ascii=False)

    if G.number_of_nodes() == 0:
        return stats

    undirected = G.to_undirected()
    hub_node = max(undirected.degree(), key=lambda x: x[1])[0]
    sub_nodes = list(nx.bfs_tree(undirected, hub_node, depth_limit=3).nodes())[:max_nodes]
    subG = G.subgraph(sub_nodes)

    plt.figure(figsize=(14, 10), dpi=300)
    pos = nx.spring_layout(subG, k=2.2, iterations=100, seed=42)

    nx.draw_networkx_nodes(subG, pos, node_size=1600, node_color="#D6EAF8", edgecolors="#1B4F72", linewidths=1.8)
    nx.draw_networkx_labels(subG, pos, font_size=8.5, font_weight="bold", font_color="#17202A")
    nx.draw_networkx_edges(
        subG, pos, arrows=True, arrowsize=18, edge_color="#5D6D7E", width=1.4,
        connectionstyle="arc3,rad=0.08", min_source_margin=18, min_target_margin=18
    )

    edge_labels = nx.get_edge_attributes(subG, "relation")
    nx.draw_networkx_edge_labels(
        subG, pos, edge_labels=edge_labels, font_size=7.5, font_color="#922B21",
        bbox=dict(boxstyle="round,pad=0.15", facecolor="white", edgecolor="none", alpha=0.85)
    )

    plt.title("Constructed Knowledge Graph (Connected Subgraph around Hub Entity)", fontsize=13, fontweight="bold", pad=12)
    plt.axis("off")
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "knowledge_graph.png"), bbox_inches="tight")
    plt.close()
    return stats


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_jsonl", type=str, default="runs/qwen_full/predictions.jsonl")
    parser.add_argument("--field", type=str, default="pred_serialized")
    parser.add_argument("--out_dir", type=str, default="runs/kg_output")
    parser.add_argument("--limit", type=int, default=150)
    args = parser.parse_args()

    texts = []
    with open(args.input_jsonl, "r", encoding="utf-8") as f:
        for line in list(f)[: args.limit]:
            row = json.loads(line)
            triples = row.get("pred_triples")
            if isinstance(triples, list) and len(triples) > 0:
                serialized = " [SEP] ".join(
                    f"{t[0]} | {t[1]} | {t[2]}"
                    for t in triples
                    if isinstance(t, (list, tuple)) and len(t) == 3
                )
                texts.append(serialized)
            else:
                val = row.get(args.field) or row.get("pred_serialized") or row.get("pred", "")
                if isinstance(val, str):
                    texts.append(val)

    kg = build_knowledge_graph(texts)
    stats = export_and_visualize_kg(kg, out_dir=args.out_dir)
    print(json.dumps(stats, indent=2, ensure_ascii=False))