"""Render the development scores as a standalone GitHub-friendly SVG."""
from analysis import HERE, history

out = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 960 404" role="img">',
       '<title>QAT development scores for the fast and launch actors</title>',
       '<rect width="960" height="404" fill="#f6f8fa" rx="12"/>',
       '<g font-family="system-ui, sans-serif">']


def label(x, y, msg, color="#526779", size=15, weight=400, anchor="start"):
    out.append(f'<text x="{x}" y="{y}" fill="{color}" font-size="{size}" '
               f'font-weight="{weight}" text-anchor="{anchor}">{msg}</text>')


def line(x1, y1, x2, y2, color="#d8e1e7"):
    out.append(f'<path d="M{x1} {y1} L{x2} {y2}" stroke="{color}"/>')


label(32, 40, "Matching the FP32 driver", "#102c40", 24, 700)
label(32, 68, "Development score = RMSE + 0.25 × MAE    /    Lower is better")
label(926, 40, "100 EPOCHS", "#526779", 14, 650, "end")
for i, (actor, color) in enumerate([("fast", "#006c70"), ("launch", "#7244b3")]):
    x0 = 82 + i * 469
    values, epoch = history(actor)
    label(x0, 112, actor.title() + " actor", color, 19, 650)
    label(x0 + 374, 112, f"Selected epoch {epoch}", "#213b50", 15, 500, "end")
    out.append(f'<rect x="{x0+225}" y="130" width="150" height="184" fill="#e5ebf1"/>')
    for j in (2, 4, 6, 8):
        y = 314 - (j - 2) * 26.285714
        label(x0 - 10, y + 5, f"{j/100:.2f}", anchor="end", size=13)
        line(x0, y, x0 + 375, y)
    for j in range(0, 101, 20):
        label(x0 + j*3.75, 337, str(j), anchor="middle", size=13)
    assert all(.02 <= v <= .09 for v in values)
    points = [(x0 + j*3.75, 314 - (v - .02)*(184 / .07)) for j,v in enumerate(values)]
    data = " ".join(f"{x:.1f},{y:.1f}" for x,y in points)
    out.append(f'<polyline points="{data}" stroke="{color}" fill="none" stroke-linejoin="round" stroke-width="2.3"/>')
    x,y = points[epoch]
    out.append(f'<circle cx="{x}" cy="{y}" r="5" fill="{color}" stroke="white" stroke-width="2"/>')
line(32,355,926,355)
label(32, 383, "Epoch 0 = initial quantization. Shading marks the phase with frozen weight codes after epoch 60.", size=15)
out.append("</g></svg>")
(HERE / "assets" / "development.svg").write_text("\n".join(out) + "\n",encoding="utf-8")
