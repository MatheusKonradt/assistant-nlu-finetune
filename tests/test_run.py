"""nlu.run: the text and JSON output, with no model (a fake Result and a missing time model)."""

from datetime import datetime
from zoneinfo import ZoneInfo

from nlu.joint.pipeline import Result
from nlu.run import main, result_dict, show
from nlu.time.runtime import TimeRuntime

NOW = datetime(2026, 11, 25, 16, 0, tzinfo=ZoneInfo("America/Sao_Paulo"))


def test_one_command_with_slots_and_a_missing_time_model(tmp_path):
    text = "me lembra de pagar a luz amanhã"
    r = Result("set_reminder", 0.99, [("TASK", 13, 24), ("TIME", 25, 31)], [], device="cpu", ms={"model": 3.0, "total": 4.0})
    d = result_dict(text, r, NOW, TimeRuntime(str(tmp_path)))
    assert d["status"] == "classified"
    assert [(s["type"], s["text"]) for s in d["slots"]] == [("TASK", "pagar a luz"), ("TIME", "amanhã")]
    assert d["times"][0]["time"] is None and "no time model" in d["times"][0]["error"]
    out = show(d)
    assert "set_reminder" in out and "'pagar a luz'" in out and "no time model" in out


def test_several_commands_are_listed_one_by_one(tmp_path):
    text = "adiciona arroz e tira o leite"
    r = Result("other", 0.9, [], [], commands=[("add_items", [("ITEM", 9, 14)], []), ("remove_items", [("ITEM", 24, 29)], [])], device="cpu")
    d = result_dict(text, r, NOW, TimeRuntime(str(tmp_path)))
    assert d["status"] == "fallback"
    assert [c["intent"] for c in d["commands"]] == ["add_items", "remove_items"]
    assert [c["slots"][0]["text"] for c in d["commands"]] == ["arroz", "leite"]
    assert "command 2: remove_items" in show(d)


def test_no_model_folder_is_an_error(tmp_path, capsys):
    assert main(["--model-dir", str(tmp_path), "oi"]) == 1
    assert "no model" in capsys.readouterr().err
