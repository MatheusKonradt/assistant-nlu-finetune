"""The folder rules of CLAUDE.md ("Naming rules"): shared/ imports no model folder, a model folder imports no other model folder,
and no module has a model prefix in its name."""

import pathlib
import re

SRC = pathlib.Path(__file__).resolve().parents[1] / "src" / "nlu"
MODELS = ["joint", "time"]
IMPORT = re.compile(r"^\s*(?:from|import)\s+nlu\.(\w+)", re.M)


def imported_folders(folder: str) -> set[str]:
    return {m for f in (SRC / folder).rglob("*.py") for m in IMPORT.findall(f.read_text(encoding="utf-8"))}


def test_shared_imports_no_model_folder():
    assert imported_folders("shared") <= {"shared"}


def test_a_model_folder_imports_only_itself_and_shared():
    for model in MODELS:
        assert imported_folders(model) <= {model, "shared"}, model


def test_no_module_name_has_a_model_prefix():
    for f in SRC.rglob("*.py"):
        assert not any(f.name.startswith(f"{m}_") for m in MODELS), f
