# HoughTransform

Hough-based detection for NovaVision. Every detection is checked against the
edge map, so results stay reliable on noisy, broken and partial edges.

## Executors

| Executor | Finds |
| --- | --- |
| Line Detection | Straight lines |
| Circle Detection | Circles |
| Noise-Robust Detection | Lines and circles in noisy images |
| Broken Line Detection | Dashed lines and dashed circle rims |
| Partial Edge Detection | Lines and circle arcs hidden behind other objects |
| Ellipse Detection | Ellipses |
| Shape Detection | Triangle, square, rectangle, quadrilateral (any other four-sided shape), pentagon, hexagon, heptagon, octagon, circle, ellipse |

Each executor opens with its own settings pre-filled (defaults are in
`src/models/PackageModel.py`). Sizes are percentages of the shorter image side.

## Output

An annotated image and a list of detections with `classLabel`
(`line`, `circle`, `ellipse` or the shape name; shape names are `triangle`, `square`,
`rectangle`, `quadrilateral`, `pentagon`, `hexagon`, `heptagon`, `octagon`, `circle` and `ellipse`).

## Tips for textured images

Bricks, tyres and similar textures produce many short edges, so the defaults
(tuned for clean images) can return too many or too few lines. Raise
Min Line Length until only the lines you want remain. Settings that worked on
the images we tried:

| Image | Executor | Settings |
| --- | --- | --- |
| Brick wall, light mortar | Line Detection | Edge Sensitivity 100, Min Line Length 10, Max Gap 1.5 |
| Brick wall, light mortar (rows only) | Partial Edge Detection | Min Line Length 20 |
| Brick wall or paving, dark mortar | Broken Line Detection | Edge Sensitivity 150, Min Line Length 20 |
| Tyre tread grooves | Line, Partial Edge | Min Line Length 40 |
| Tyre tread grooves | Broken Line Detection | Min Line Length 60 |

## Known limitations

- Short joints, such as the vertical joints between bricks, are lost once Min Line
  Length is high enough to remove texture noise. No setting finds both.
- Ellipses with a half-axis below about 5 % of the shorter image side are
  skipped on purpose; lower Min Axis if you need them.
- Images larger than 1280 px are scaled down before detection.

## Layout

```
src/executors/   one small file per executor
src/models/      PackageModel.py
src/utils/       vision_ops.py (algorithms), response.py
```