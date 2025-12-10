"""Render a player appearance JSON file to SVG and PNG outputs."""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Tuple

from PIL import Image, ImageDraw


Color = Tuple[int, int, int, int]


@dataclass
class Shape:
    """Axis-aligned rectangle extracted from the appearance JSON."""

    name: str
    width: float
    height: float
    cx: float
    cy: float
    z: float
    color: Color
    order: int


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Render the player appearance JSON into SVG and PNG files.",
    )
    parser.add_argument("json", type=Path, help="Path to the player appearance JSON file.")
    parser.add_argument("--svg", type=Path, help="Output SVG path. Defaults to alongside the JSON.")
    parser.add_argument("--png", type=Path, help="Output PNG path. Defaults to alongside the JSON.")
    parser.add_argument(
        "--pixels-per-unit",
        type=float,
        default=320.0,
        help="How many pixels to allocate per world unit when rasterizing.",
    )
    parser.add_argument(
        "--padding",
        type=float,
        default=0.08,
        help="Extra padding (world units) to add around the sprite for both outputs.",
    )
    parser.add_argument(
        "--state",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="Override a state entry (e.g. --state eye=right). Can be repeated.",
    )
    parser.add_argument(
        "--eye",
        dest="eye_state",
        help="Shortcut for --state eye=<value>.",
    )
    parser.add_argument(
        "--background",
        default="transparent",
        help="Background color. Use 'transparent' or a hex/palette entry.",
    )
    return parser.parse_args()


def load_definition(path: Path) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def build_state_selection(defn: Mapping[str, Any], cli_states: Iterable[str], eye_override: str | None) -> Dict[str, str]:
    defined_states = defn.get("states", {}) or {}
    current: Dict[str, str] = {}
    for key, state_def in defined_states.items():
        options = list(state_def.get("options") or [])
        if not options:
            continue
        default = state_def.get("default", options[0])
        current[key] = str(default)

    if eye_override:
        current["eye"] = eye_override

    for token in cli_states:
        if "=" not in token:
            raise ValueError(f"Invalid --state value '{token}', expected KEY=VALUE.")
        key, value = token.split("=", 1)
        key = key.strip()
        value = value.strip()
        if not key:
            raise ValueError(f"Invalid state override '{token}'.")
        current[key] = value

    # Validate against declared options when present.
    for key, value in list(current.items()):
        allowed = defined_states.get(key, {}).get("options")
        if allowed and value not in allowed:
            raise ValueError(f"State '{key}' must be one of {allowed}, got '{value}'.")
    return current


def resolve_color(value: Any, palette: Mapping[str, Any]) -> Color:
    if isinstance(value, str):
        if value.lower() == "transparent":
            return (0, 0, 0, 0)
        if value in palette:
            return resolve_color(palette[value], palette)
        token = value.lstrip("#")
        if len(token) not in (6, 8):
            raise ValueError(f"Color '{value}' must be a 6 or 8 digit hex string.")
        r = int(token[0:2], 16)
        g = int(token[2:4], 16)
        b = int(token[4:6], 16)
        a = 255 if len(token) == 6 else int(token[6:8], 16)
        return (r, g, b, a)

    if isinstance(value, (list, tuple)):
        if len(value) not in (3, 4):
            raise ValueError(f"Color {value} must have 3 (RGB) or 4 (RGBA) entries.")
        r, g, b = (int(value[0]), int(value[1]), int(value[2]))
        a = 255 if len(value) == 3 else int(value[3])
        return (r, g, b, a)

    raise ValueError(f"Unrecognized color format: {value!r}")


def part_is_active(part: Mapping[str, Any], states: Mapping[str, str]) -> bool:
    required = part.get("states")
    if not required:
        return True
    for key, expected in required.items():
        active = states.get(key)
        options = expected if isinstance(expected, list) else [expected]
        if active not in options:
            return False
    return True


def parse_vec(name: str, values: Any) -> Tuple[float, float]:
    if not isinstance(values, (list, tuple)) or len(values) != 2:
        raise ValueError(f"'{name}' must be a 2-element list.")
    return float(values[0]), float(values[1])


def collect_shapes(defn: Mapping[str, Any], states: Mapping[str, str]) -> List[Shape]:
    palette = defn.get("palette", {})
    shapes: List[Shape] = []
    parts = defn.get("parts", [])
    if not isinstance(parts, list):
        raise ValueError("'parts' must be a list.")

    for idx, part in enumerate(parts):
        if not part_is_active(part, states):
            continue
        if part.get("type") != "rect":
            raise ValueError(f"Unsupported part type '{part.get('type')}', only 'rect' is handled.")
        color = resolve_color(part["color"], palette)
        width, height = parse_vec("size", part["size"])
        cx, cy = parse_vec("position", part["position"])
        z = float(part.get("z", 0.0))
        shapes.append(
            Shape(
                name=str(part.get("id", f"part_{idx}")),
                width=width,
                height=height,
                cx=cx,
                cy=cy,
                z=z,
                color=color,
                order=idx,
            )
        )
    if not shapes:
        raise ValueError("No visible parts found for the selected states.")
    return shapes


def bounding_box(shapes: Iterable[Shape]) -> Tuple[float, float, float, float]:
    min_x = min(s.cx - s.width / 2 for s in shapes)
    max_x = max(s.cx + s.width / 2 for s in shapes)
    min_y = min(s.cy - s.height / 2 for s in shapes)
    max_y = max(s.cy + s.height / 2 for s in shapes)
    return (min_x, min_y, max_x, max_y)


def shape_to_rect_units(shape: Shape, offset_x: float, offset_y: float, height_units: float) -> Tuple[float, float, float, float]:
    x0 = shape.cx - (shape.width / 2) + offset_x
    x1 = shape.cx + (shape.width / 2) + offset_x
    top = shape.cy + (shape.height / 2) + offset_y
    bottom = shape.cy - (shape.height / 2) + offset_y
    y0 = height_units - top
    y1 = height_units - bottom
    return x0, y0, x1, y1


def write_svg(
    path: Path,
    shapes: List[Shape],
    bounds: Tuple[float, float, float, float],
    padding: float,
    states: Mapping[str, str],
    source_name: str,
) -> None:
    min_x, min_y, max_x, max_y = bounds
    width_units = (max_x - min_x) + padding * 2
    height_units = (max_y - min_y) + padding * 2
    offset_x = -min_x + padding
    offset_y = -min_y + padding

    lines: List[str] = []
    lines.append(
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width_units:.4f} {height_units:.4f}" '
        f'width="{width_units:.4f}" height="{height_units:.4f}">'
    )
    lines.append(
        f'  <desc>Generated from {source_name} with states {json.dumps(states, separators=(",", ":"))}</desc>'
    )

    for shape in sorted(shapes, key=lambda s: (s.z, s.order)):
        x0, y0, x1, y1 = shape_to_rect_units(shape, offset_x, offset_y, height_units)
        r, g, b, a = shape.color
        fill = f"#{r:02x}{g:02x}{b:02x}"
        opacity = a / 255
        lines.append(
            f'  <rect x="{x0:.4f}" y="{y0:.4f}" width="{shape.width:.4f}" height="{shape.height:.4f}" '
            f'fill="{fill}" fill-opacity="{opacity:.3f}" />'
        )

    lines.append("</svg>")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_png(
    path: Path,
    shapes: List[Shape],
    bounds: Tuple[float, float, float, float],
    padding: float,
    pixels_per_unit: float,
    background: Color,
) -> None:
    min_x, min_y, max_x, max_y = bounds
    width_units = (max_x - min_x) + padding * 2
    height_units = (max_y - min_y) + padding * 2
    offset_x = -min_x + padding
    offset_y = -min_y + padding

    width_px = max(1, math.ceil(width_units * pixels_per_unit))
    height_px = max(1, math.ceil(height_units * pixels_per_unit))

    image = Image.new("RGBA", (width_px, height_px), background)
    draw = ImageDraw.Draw(image)

    for shape in sorted(shapes, key=lambda s: (s.z, s.order)):
        x0, y0, x1, y1 = shape_to_rect_units(shape, offset_x, offset_y, height_units)
        px0 = int(round(x0 * pixels_per_unit))
        py0 = int(round(y0 * pixels_per_unit))
        px1 = int(round(x1 * pixels_per_unit))
        py1 = int(round(y1 * pixels_per_unit))
        draw.rectangle([px0, py0, px1, py1], fill=shape.color)

    path.parent.mkdir(parents=True, exist_ok=True)
    image.save(path)


def main() -> None:
    args = parse_args()
    definition = load_definition(args.json)
    states = build_state_selection(definition, args.state, args.eye_state)
    shapes = collect_shapes(definition, states)
    bounds = bounding_box(shapes)
    background = resolve_color(args.background, definition.get("palette", {}))

    svg_path = args.svg or args.json.with_suffix(".svg")
    png_path = args.png or args.json.with_suffix(".png")

    write_svg(svg_path, shapes, bounds, args.padding, states, args.json.name)
    write_png(png_path, shapes, bounds, args.padding, args.pixels_per_unit, background)
    print(f"SVG written to {svg_path}")
    print(f"PNG written to {png_path}")
    print(f"States: {states}")


if __name__ == "__main__":
    main()
