"""The labels of the joint model: intents, slot types, BIO labels, split labels. No model code, no imports of numpy or torch."""

SLOTS = ["ITEM", "QTY", "LIST", "TIME", "TASK", "NOTE"]
INTENTS = ["add_items", "remove_items", "show_list", "set_reminder", "create_note", "other"]
# Slot types that each intent can have. The slot model runs after the intent, so it may only answer with these:
# a reminder is TASK + TIME ("comprar pão" is one task, with no ITEM inside it), a note is one NOTE.
INTENT_SLOTS = {
    "add_items": ["ITEM", "QTY", "LIST"], "remove_items": ["ITEM", "QTY", "LIST"], "show_list": ["ITEM", "LIST"],
    "set_reminder": ["TASK", "TIME"], "create_note": ["NOTE"], "other": [],
}
SPLIT_LABELS = ["O", "B-CMD"]  # the split model marks the first word of every command
LABELS = ["O"] + [f"{p}-{s}" for s in SLOTS for p in "BI"]

def allowed(intent: str) -> list[bool]:
    """One flag per label: may the slot model answer with it for this intent?"""
    return [label == "O" or label[2:] in INTENT_SLOTS[intent] for label in LABELS]
