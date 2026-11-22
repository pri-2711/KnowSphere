"""Knowledge map visual language: node shapes per type (types.js) and the scripts the map needs (index.html)."""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import pytest

WEB = Path(__file__).resolve().parent.parent / "src" / "web"
CONCEPT_FIRST_TYPES = ["concept", "method", "process", "principle", "entity", "artifact", "standard"]
GLINER_TYPES = ["document", "engineering concept", "method", "organization", "process", "system component"]
CYTOSCAPE_SHAPES = {"ellipse", "triangle", "diamond", "hexagon", "round-rectangle", "pentagon", "tag", "rectangle",
                    "octagon", "star", "barrel", "rhomboid", "vee", "heptagon", "concave-hexagon"}


def _shapes() -> dict:
    node = shutil.which("node")
    if node is None:
        pytest.skip("Node.js is not installed")
    script = (WEB / "types.js").read_text(encoding="utf-8") + f"""
const T = globalThis.KnowledgeTypes;
const types = {json.dumps(sorted(set(CONCEPT_FIRST_TYPES + GLINER_TYPES)) + ["Brand New Type", "  Method  "])};
console.log(JSON.stringify({{shapes: Object.fromEntries(types.map(t => [t, T.shape(t)])),
                             icons: Object.fromEntries(types.map(t => [t, T.shapeIcon(t)])),
                             legend: T.legend(["process", "artifact"], {{process: 3}})}}));
"""
    result = subprocess.run([node, "-e", script], capture_output=True, text=True, check=True)
    return json.loads(result.stdout)


def test_every_concept_type_has_a_shape_and_the_governed_types_are_told_apart() -> None:
    data = _shapes()
    shapes = data["shapes"]
    assert all(shape in CYTOSCAPE_SHAPES for shape in shapes.values()), shapes
    # The concept-first types without a colour in the colour specification are grey: the shape tells them apart.
    assert len({shapes[t] for t in CONCEPT_FIRST_TYPES}) == len(CONCEPT_FIRST_TYPES)
    assert shapes["Brand New Type"] == "ellipse" and shapes["  Method  "] == shapes["method"]
    assert shapes["standard"] == shapes["document"] and shapes["artifact"] == shapes["system component"]


def test_no_rounded_polygon_shapes_which_crash_cytoscape_3_30_2() -> None:
    """A curved edge whose control point falls inside a "round-triangle/-diamond/-hexagon" node throws in
    Cytoscape 3.30.2 ("reading 'corners'") and stopped the layout of the real ECLSS governed graph."""
    shapes = _shapes()["shapes"]
    assert not [s for s in shapes.values() if s.startswith("round-") and s != "round-rectangle"]


def test_legend_draws_each_type_with_its_shape_and_count() -> None:
    data = _shapes()
    assert data["legend"].count("<li>") == 2 and '<span class="legend-count">3</span>' in data["legend"]
    assert all("<svg" in icon and "fill=" in icon for icon in data["icons"].values())


def test_the_map_loads_fcose_after_cytoscape_and_the_view_before_the_explorer() -> None:
    page = (WEB / "index.html").read_text(encoding="utf-8")
    order = ["vendor/cytoscape.min.js", "vendor/layout-base.js", "vendor/cose-base.js", "vendor/cytoscape-fcose.js",
             "types.js", "graph-view.js", "explorer.js", "app.js"]
    positions = [page.index(f"/static/{name}") for name in order]
    assert positions == sorted(positions)
    for name in ("layout-base.js", "cose-base.js", "cytoscape-fcose.js"):
        assert (WEB / "vendor" / name).stat().st_size > 10_000
    for element in ("legend-panel", "display-panel", "filter-relation", "filter-layout", "graph-tip", "graph-relayout",
                    "map-project-select", "graph-filters", "graph-layout"):
        assert f'id="{element}"' in page, element
