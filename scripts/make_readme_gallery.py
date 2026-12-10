"""Gallery of README.md: one figure from each lecture, taken from the executed notebooks.

The figures are not redrawn here: they are copied out of the notebooks, so the gallery always
shows what the lectures show.  Output: docs/images/gallery_NN.png, and the figure of Lecture 12
that compares the finite-volume solver with the exact start-up solution, docs/images/checks_12.png.

Run from the repository root:  python scripts/make_readme_gallery.py
"""
import base64
import glob
import json
import os

root = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
# lecture number -> which figure of the notebook to use (0 = first)
choice = {0: 3, 1: 2, 2: 0, 3: 1, 4: 0, 5: 1, 6: 2, 7: 2, 8: 1, 9: 1, 10: 1, 11: 2, 12: 0, 13: 3, 14: 2, 15: 2, 16: 3, 17: 1}


def figures(pattern):
    path = glob.glob(os.path.join(root, pattern))[0]
    with open(path, encoding="utf-8") as handle:
        notebook = json.load(handle)
    return [output["data"]["image/png"] for cell in notebook["cells"] for output in cell.get("outputs", [])
            if "image/png" in output.get("data", {})]


os.makedirs(os.path.join(root, "docs", "images"), exist_ok=True)
for lecture, index in choice.items():
    images = figures(os.path.join("notebooks", "*", f"{lecture:02d}_*.ipynb"))
    out = os.path.join(root, "docs", "images", f"gallery_{lecture:02d}.png")
    with open(out, "wb") as handle:
        handle.write(base64.b64decode(images[index]))
    print(f"lecture {lecture:02d}: figure {index + 1} of {len(images)} -> {os.path.normpath(out)}")

with open(os.path.join(root, "docs", "images", "checks_12.png"), "wb") as handle:
    handle.write(base64.b64decode(figures(os.path.join("notebooks", "*", "12_*.ipynb"))[1]))
print("lecture 12: second figure -> docs/images/checks_12.png")
