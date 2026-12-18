import sys

import pytest

from scripts import build_publication as publication

pytestmark = pytest.mark.skipif(sys.version_info < (3, 11), reason="release uses tomllib")


def test_version_and_citation(tmp_path, monkeypatch):
    monkeypatch.setattr(publication, "ROOT", tmp_path)
    (tmp_path / "pyproject.toml").write_text('[project]\nversion="1.2.3rc1"\nlicense="MIT"\n')
    citation = tmp_path / "CITATION.cff"
    citation.write_text('version: "1.2.3rc1"\nlicense: MIT\n')
    assert publication.check_tag("v1.2.3rc1") == "1.2.3rc1"
    for tag in ("v1.2.3", "1.2.3rc1", "v1.2.3rc1/other"):
        with pytest.raises(SystemExit, match="Expected tag"):
            publication.check_tag(tag)
    citation.write_text('version: "1.2.2"\nlicense: MIT\n')
    with pytest.raises(SystemExit, match="CITATION"):
        publication.check_tag("v1.2.3rc1")


def test_export_to_staging_directory(tmp_path):
    import subprocess
    from zipfile import ZipFile

    script = publication.SITE / "export_guide.py"
    out = tmp_path / "exports"
    subprocess.run([sys.executable, script, "--output", out], check=True)
    assert "<html" in (out / "VBL-Runtime-Guide.html").read_text()
    with ZipFile(out / "VBL-Runtime-Site.zip") as archive:
        assert archive.testzip() is None
        assert archive.read("examples.js") == (publication.SITE / "dist/examples.js").read_bytes()
