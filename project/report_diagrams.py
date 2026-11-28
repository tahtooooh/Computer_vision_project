"""Generate the report's vector diagrams and their editable diagrams.net source."""
from pathlib import Path
from xml.etree.ElementTree import Element, SubElement, indent, ElementTree

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

import config as cfg

COLORS = {"blue": ("#e8f1f8", "#295474"), "green": ("#e4f3ee", "#226452"),
          "warm": ("#f9eee2", "#925831"), "grey": ("#f0f3f5", "#526677")}

CHARTS = [
    ("protocole", "Parcours des données", 860, 310, [
        ("a", 10, 35, 150, 65, "Mendeley A\n60 patients", "blue"),
        ("b", 10, 220, 150, 65, "ISBI B", "grey"),
        ("split", 210, 35, 155, 65, "Répartition\npar patient", "blue"),
        ("train", 395, 15, 132, 54, "Train A\n42 patients", "blue"),
        ("val", 395, 88, 132, 54, "Val A\n9 patients", "blue"),
        ("test", 395, 161, 132, 54, "Test A\n9 patients", "grey"),
        ("fit", 573, 15, 134, 54, "Apprentissage", "green"),
        ("cal", 573, 88, 134, 54, "Choix et gel\ndes réglages", "green"),
        ("eval", 703, 201, 147, 73, "Évaluation\navec réglages figés", "warm")
    ], [("a", "split", None), ("split", "train", None), ("split", "val", None), ("split", "test", None),
        ("train", "fit", None), ("val", "cal", None), ("fit", "cal", None),
        ("cal", "eval", None), ("test", "eval", None), ("b", "eval", None)]),
    ("collaboration", "Collaboration des tâches", 860, 294, [
        ("in", 10, 111, 122, 61, "Coupe FLAIR\n256 × 256", "blue"),
        ("cls", 184, 15, 137, 60, "Classifieur\nProbabilité", "blue"),
        ("cam", 184, 111, 137, 61, "Grad-CAM\nConcentration", "blue"),
        ("seg", 184, 209, 137, 60, "U-Net\nCarte de probabilité", "blue"),
        ("pista", 385, 15, 202, 65, "Piste A\nTrier les désaccords", "green"),
        ("pistb", 385, 189, 202, 80, "Piste B\nRéexaminer un masque vide", "green"),
        ("review", 651, 15, 198, 65, "Coupes à revoir\nBudget de 10 %", "warm"),
        ("output", 651, 189, 198, 80, "Masque final\nConserver ou compléter", "warm"),
    ], [("in", "cls", None), ("in", "seg", None), ("cls", "cam", None),
        ("cls", "pista", None), ("seg", "pista", (354, 48)), ("cam", "pistb", None),
        ("cls", "pistb", (369, 55)), ("seg", "pistb", None), ("pista", "review", None),
        ("pistb", "output", None)])
]


def port_points(layout, source, target, bend):
    x, y, w, h, *_ = layout[source]
    u, v, p, q, *_ = layout[target]
    if abs((x+w/2)-(u+p/2)) < 50:
        return [(x+w/2, y+h), (u+p/2, v)]
    return [(x+w, y+h/2)] + ([bend] if bend else []) + [(u, v+q/2)]


def generate(folder: Path):
    diagram = Element("mxfile", {"host": "app.diagrams.net", "type": "device"})
    for key, title, width, height, nodes, edges in CHARTS:
        fig, ax = plt.subplots(figsize=(width/100, height/100))
        fig.subplots_adjust(left=0, right=1, bottom=0, top=1)
        ax.set(xlim=(0, width), ylim=(height, 0))
        ax.axis("off")
        sheet = SubElement(diagram, "diagram", {"name": title, "id": key})
        graph = SubElement(sheet, "mxGraphModel", {"grid": "1", "gridSize": "10", "page": "1",
                                                   "pageWidth": "900", "pageHeight": "380"})
        tree = SubElement(graph, "root")
        SubElement(tree, "mxCell", {"id": "0"})
        SubElement(tree, "mxCell", {"id": "1", "parent": "0"})
        layout = {node: rest for node, *rest in nodes}
        for i, (source, target, bend) in enumerate(edges):
            points = port_points(layout, source, target, bend)
            for start, end in zip(points[:-2], points[1:-1]):
                ax.plot((start[0], end[0]), (start[1], end[1]), color="#77899a", lw=1.15, zorder=1)
            ax.add_patch(FancyArrowPatch(points[-2], points[-1], arrowstyle="-|>", mutation_scale=10,
                                         color="#77899a", linewidth=1.15, zorder=1))
            vertical = abs(points[0][0] - points[-1][0]) < 1
            ports = ("exitX=0.5;exitY=1;entryX=0.5;entryY=0;" if vertical
                     else "exitX=1;exitY=0.5;entryX=0;entryY=0.5;")
            edge = SubElement(tree, "mxCell", {"id": f"edge{i}", "edge": "1", "parent": "1",
                                              "source": source, "target": target,
                                              "style": f"endArrow=block;endFill=1;strokeColor=#77899a;{ports}"})
            geo = SubElement(edge, "mxGeometry", {"relative": "1", "as": "geometry"})
            if bend:
                points_xml = SubElement(geo, "Array", {"as": "points"})
                SubElement(points_xml, "mxPoint", {"x": str(bend[0]), "y": str(bend[1])})
        for node, x, y, w, h, label, palette in nodes:
            fill, stroke = COLORS[palette]
            ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=8",
                                        linewidth=1.1, facecolor=fill, edgecolor=stroke, zorder=2))
            ax.text(x+w/2, y+h/2, label, ha="center", va="center", color="#233645",
                    fontsize=10, linespacing=1.35, fontfamily="DejaVu Sans", zorder=3)
            style = (f"rounded=1;whiteSpace=wrap;html=1;fillColor={fill};strokeColor={stroke};"
                     "fontColor=#233645;fontSize=13;")
            cell = SubElement(tree, "mxCell", {"id": node, "value": label.replace("\n", "<br>"),
                                               "style": style, "vertex": "1", "parent": "1"})
            SubElement(cell, "mxGeometry", {k: str(v) for k, v in
                       dict(x=x, y=y, width=w, height=h, **{"as": "geometry"}).items()})
        fig.savefig(folder / f"{key}.pdf")
        plt.close(fig)
    indent(diagram)
    ElementTree(diagram).write(folder / "schemas.drawio", encoding="utf-8", xml_declaration=True)


if __name__ == "__main__":
    target = cfg.ROOT.parent / "rapport" / "figures"
    target.mkdir(parents=True, exist_ok=True)
    generate(target)
