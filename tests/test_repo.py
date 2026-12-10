"""Public-repo checks: README paths exist, licence and credits present, no secrets or personal paths."""
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TEXT_EXTS = {".py", ".md", ".csv", ".json", ".txt", ".ino", ".h", ".cpp", ".example", ".ipynb", ".yaml", ".yml", ""}
SKIP_DIRS = {".venv", ".git", "__pycache__", ".pytest_cache", "raw"}


def text_files():
    for p in ROOT.rglob("*"):
        if p.is_file() and not (set(p.relative_to(ROOT).parts) & SKIP_DIRS) and p.suffix.lower() in TEXT_EXTS:
            if p.name in {".DS_Store"}:
                continue
            yield p


def test_readme_paths_exist():
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    paths = set(re.findall(r"`((?:vision|simulator|firmware|models|notebooks|data|captures|video|tests)/[\w./-]+)`", readme))
    paths |= set(re.findall(r"\]\(((?:firmware|DATASET|LICENSE)[\w./-]*)\)", readme))
    assert paths, "README should reference repo files"
    generated = {"captures/video/own_*.png", "data/raw/"}  # made by the scripts / git-ignored download
    missing = [p for p in paths if p not in generated and "*" not in p and not (ROOT / p).exists()]
    assert not missing, f"README mentions missing files: {missing}"


def test_licence_and_credit():
    lic = (ROOT / "LICENSE").read_text(encoding="utf-8")
    assert lic.startswith("MIT License") and "CC BY 4.0" in lic
    assert "CC BY 4.0" in (ROOT / "DATASET_CREDIT.md").read_text(encoding="utf-8")


def test_secrets_are_ignored():
    ignore = (ROOT / ".gitignore").read_text(encoding="utf-8").splitlines()
    for rule in (".env", "firmware/**/secrets.h", ".venv/", "data/raw/"):
        assert rule in ignore, rule


def test_no_personal_paths_or_keys():
    bad = re.compile(r"[A-Z]:\\\\?Mithuna|/Users/[a-z]|/home/[a-z]+/|rf_[A-Za-z0-9]{20,}|"
                     r"(api[_-]?key|password)\s*=\s*['\"][A-Za-z0-9]{12,}['\"]", re.I)
    hits = []
    for p in text_files():
        if p.name == "test_repo.py":
            continue
        for i, line in enumerate(p.read_text(encoding="utf-8", errors="ignore").splitlines(), 1):
            if bad.search(line):
                hits.append(f"{p.relative_to(ROOT)}:{i}")
    assert not hits, hits
