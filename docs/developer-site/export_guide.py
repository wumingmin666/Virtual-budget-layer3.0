"""Bundle the static developer guide for offline sharing. Standard library only."""

import argparse
import base64
import re
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

DIST = Path(__file__).resolve().parent / "dist"


def asset(name: str, mime: str) -> str:
    data = base64.b64encode((DIST / name).read_bytes()).decode("ascii")
    return f"data:{mime};base64,{data}"


def render() -> str:
    html = (DIST / "index.html").read_text(encoding="utf-8")
    logo = asset("brand.svg", "image/svg+xml")
    html = html.replace('href="./brand.svg"', f'href="{logo}"')
    html = html.replace('src="brand.svg"', f'src="{logo}"')
    for link, name in re.findall(r'(<link rel="stylesheet" href="\./([\w.-]+)">)', html):
        css = (DIST / name).read_text(encoding="utf-8")
        css = re.sub(
            r"url\(\./([\w.-]+\.woff2)\)",
            lambda m: f"url({asset(m[1], 'font/woff2')})",
            css,
        )
        html = html.replace(link, f"<style>\n{css}\n</style>")

    # Inline scripts cannot defer. Preserve their order after the DOM exists.
    scripts = []
    for tag, name in re.findall(r'(<script defer src="\./([\w.-]+)"></script>)', html):
        js = (DIST / name).read_text(encoding="utf-8")
        scripts.append("<script>\n" + js.replace("</script", r"<\/script") + "\n</script>")
        html = html.replace(tag, "")
    for license_file in sorted(DIST.glob("*-LICENSE.txt")):
        license_text = license_file.read_text(encoding="utf-8")
        scripts.append(f'<script type="text/plain">\n{license_text}\n</script>')
    return html.replace("</body>", "\n".join(scripts) + "\n</body>")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DIST.parents[2] / "dist")
    output = parser.parse_args().output
    output.mkdir(parents=True, exist_ok=True)
    destination = output / "VBL-Runtime-Guide.html"
    destination.write_text(render(), encoding="utf-8")
    print(destination)

    archive = destination.with_name("VBL-Runtime-Site.zip")
    with ZipFile(archive, "w", compression=ZIP_DEFLATED) as bundle:
        for path in sorted(DIST.rglob("*")):
            if path.is_file():
                bundle.write(path, path.relative_to(DIST))
    print(archive)
