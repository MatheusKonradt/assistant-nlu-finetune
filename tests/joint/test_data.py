"""Run: python3 -I -m unittest -v   (no model, no download)"""

import re
import unittest
from collections import Counter

from nlu.joint.data import FRAMES, POOLS, REAL, fold, generate, splits
from nlu.joint.labels import INTENTS, LABELS
from nlu.joint.metrics import score
from nlu.shared.words import bio, decode, locate, show, words


class Labels(unittest.TestCase):
    def test_bio_and_decode_round_trip(self):
        text = "adicione 2 kg de batata e leite na lista de compras"
        spans = locate(text, [("QTY", "2 kg"), ("ITEM", "batata"), ("ITEM", "leite"), ("LIST", "compras")])
        labels = bio(text, spans)
        self.assertEqual(labels, ["O", "B-QTY", "I-QTY", "O", "B-ITEM", "O", "B-ITEM", "O", "O", "O", "B-LIST"])
        self.assertEqual(decode(text, labels), spans)

    def test_two_neighbor_spans_of_one_type_stay_apart(self):
        text = "ovos leite"
        spans = locate(text, [("ITEM", "ovos"), ("ITEM", "leite")])
        self.assertEqual(decode(text, bio(text, spans)), spans)

    def test_decode_turns_a_stray_I_into_a_span(self):
        text = "põe leite aqui"
        self.assertEqual(show(text, decode(text, ["O", "I-ITEM", "O"])), "ITEM=leite")

    def test_decode_starts_a_new_span_when_the_type_changes(self):
        text = "amanhã ligar"
        self.assertEqual(decode(text, ["B-TIME", "I-TASK"]), [("TIME", 0, 6), ("TASK", 7, 12)])

    def test_span_that_cuts_a_word_is_an_error(self):
        with self.assertRaises(ValueError):
            bio("leite", [("ITEM", 0, 3)])

    def test_punctuation_is_its_own_word(self):
        self.assertEqual([w for w, _, _ in words("lista: leite, ovos?")], ["lista", ":", "leite", ",", "ovos", "?"])

    def test_locate_reports_a_missing_value(self):
        with self.assertRaises(ValueError):
            locate("coloca leite", [("ITEM", "ovos")])


class Metrics(unittest.TestCase):
    def test_score(self):
        g = [[("ITEM", 0, 4), ("LIST", 9, 15)], [("TIME", 0, 3)]]
        p = [[("ITEM", 0, 4), ("LIST", 9, 14)], [("TIME", 0, 3)]]
        s = score(g, p)
        self.assertEqual(s["sentence_exact"], 0.5)
        self.assertAlmostEqual(s["all"]["p"], 2 / 3)
        self.assertAlmostEqual(s["all"]["r"], 2 / 3)
        self.assertEqual(s["by_type"]["LIST"]["f1"], 0.0)  # an edge that is one char off is wrong
        self.assertEqual(s["by_type"]["TIME"]["f1"], 1.0)


class Data(unittest.TestCase):
    def test_every_label_is_valid_and_every_span_matches_its_text(self):
        for text, spans, _ in generate(500, "train", 1) + REAL:
            for label in bio(text, spans):
                self.assertIn(label, LABELS)

    def test_generation_is_repeatable_and_unique(self):
        a = generate(300, "train", 5)
        self.assertEqual(a, generate(300, "train", 5))
        self.assertEqual(len({fold(t) for t, _, _ in a}), len(a))

    def test_new_pool_shares_no_entity_with_the_train_pool(self):
        for key in ("items", "quant", "times", "tasks", "notes", "lists"):
            self.assertFalse(set(POOLS["train"][key]) & set(POOLS["new"][key]), key)

    def test_test_sets_do_not_repeat_a_training_sentence(self):
        train, new, real = splits()
        train_keys = {fold(t) for t, _, _ in train}
        self.assertGreater(len(train), 2900)
        self.assertFalse(train_keys & {fold(t) for t, _, _ in real})
        self.assertFalse(train_keys & {fold(t) for t, _, _ in new})
        self.assertFalse({fold(t) for t, _, _ in new} & {fold(t) for t, _, _ in real})

    def test_every_intent_has_enough_training_sentences(self):
        train, new, real = splits()
        for rows in (train, new):
            counts = Counter(i for _, _, i in rows)
            self.assertEqual(set(counts), set(INTENTS))
        self.assertGreater(min(Counter(i for _, _, i in train).values()), 150)
        self.assertEqual(set(Counter(i for _, _, i in real)), set(INTENTS))

    def test_other_has_no_slots_and_includes_two_commands_in_one_sentence(self):
        train, _, _ = splits()
        other = [(t, s) for t, s, i in train if i == "other"]
        self.assertTrue(all(s == [] for _, s in other))
        self.assertTrue(any("e também" in t or ", depois" in t for t, _ in other))

    def test_real_set_has_every_intent_and_slot_type(self):
        self.assertEqual({i for _, _, i in REAL}, set(FRAMES))
        self.assertEqual({k for _, spans, _ in REAL for k, _, _ in spans}, {"ITEM", "QTY", "LIST", "TIME", "TASK", "NOTE"})

    def test_the_example_sentence_is_in_the_real_set(self):
        self.assertIn("adicione massa na lista de compras", [t for t, _, _ in REAL])


class IntentSlots(unittest.TestCase):
    """The slot model runs after the intent, so it may only answer with the slot types of that intent."""

    def test_a_reminder_has_a_task_and_a_time_and_nothing_else(self):
        from nlu.joint.labels import allowed
        self.assertEqual({l for l, ok in zip(LABELS, allowed("set_reminder")) if ok}, {"O", "B-TASK", "I-TASK", "B-TIME", "I-TIME"})

    def test_other_allows_only_O(self):
        from nlu.joint.labels import allowed
        self.assertEqual({l for l, ok in zip(LABELS, allowed("other")) if ok}, {"O"})

    def test_every_slot_type_belongs_to_some_intent(self):
        from nlu.joint.labels import INTENT_SLOTS, SLOTS
        self.assertEqual({k for ks in INTENT_SLOTS.values() for k in ks}, set(SLOTS))

    def test_every_labeled_span_in_the_data_is_allowed_for_its_intent(self):
        from nlu.joint.labels import INTENT_SLOTS
        train, new, real = splits()
        for text, spans, intent in train + new + real:
            for kind, _, _ in spans:
                self.assertIn(kind, INTENT_SLOTS[intent], f"{intent}: {text}")


ARTICLES = ("o", "a", "os", "as")


class Articles(unittest.TestCase):
    """"tira o leite da lista": the article is a word of its own. It is not part of the item, and it is not an item."""

    def test_the_article_agrees_with_the_item(self):
        from nlu.joint.data import article
        got = {i: article(i) for i in ("leite", "banana", "ovos", "alface", "ração", "carne", "água sanitária", "papel higiênico", "maçã")}
        self.assertEqual(got, {"leite": "o", "banana": "a", "ovos": "os", "alface": "a", "ração": "a", "carne": "a",
                               "água sanitária": "a", "papel higiênico": "o", "maçã": "a"})

    def test_many_training_sentences_have_an_article_before_an_item_and_it_is_labeled_O(self):
        train, _, _ = splits()
        with_items = [(t, s) for t, s, i in train if i != "other" and any(k == "ITEM" for k, _, _ in s)]
        with_article = 0
        for text, spans in with_items:
            labels = bio(text, spans)
            for (w, _, _), label, prev in zip(words(text)[1:], labels[1:], words(text)):
                if label == "B-ITEM" and prev[0] in ARTICLES:
                    with_article += 1
                    break
        self.assertGreater(with_article / len(with_items), 0.15)

    def test_an_item_span_never_starts_with_an_article(self):
        for text, spans, _ in splits()[0] + splits()[1]:
            for k, a, b in spans:
                if k == "ITEM":
                    self.assertNotIn(text[a:b].split()[0], ARTICLES, text)

    def test_de_plus_an_article_is_contracted(self):
        for text, _, _ in splits()[0] + splits()[1]:
            for bad in (" de o ", " de a ", " de os ", " de as "):
                self.assertNotIn(bad, f" {text} ")


class Coverage(unittest.TestCase):
    """Cases that the model got wrong because the training data did not show them."""

    def test_a_note_often_starts_with_an_article_and_the_span_keeps_it(self):
        train, _, _ = splits()
        notes = [text[a:b] for text, spans, i in train if i == "create_note" for k, a, b in spans if k == "NOTE"]
        self.assertGreater(sum(n.split()[0] in ARTICLES for n in notes) / len(notes), 0.25)

    def test_a_reminder_often_starts_with_its_time(self):
        train, _, _ = splits()
        reminders = [spans for _, spans, i in train if i == "set_reminder"]
        first = sum(any(k == "TIME" and a == 0 for k, a, _ in spans) for spans in reminders)
        self.assertGreater(first / len(reminders), 0.1)

    def test_times_of_the_form_daqui_a_and_dentro_de(self):
        train, _, _ = splits()
        times = {text[a:b] for text, spans, _ in train for k, a, b in spans if k == "TIME"}
        self.assertGreaterEqual(len([t for t in times if t.startswith(("daqui a", "dentro de"))]), 5)

    def test_quantities_come_in_many_digit_and_unit_forms(self):
        train, _, _ = splits()
        qty = {text[a:b] for text, spans, _ in train for k, a, b in spans if k == "QTY"}
        self.assertGreaterEqual(len([q for q in qty if re.fullmatch(r"\d+ [^\W\d]+", q) and not q.endswith((" kg", " g"))]), 6)

    def test_a_fifth_of_the_add_sentences_have_a_quantity(self):
        train, _, _ = splits()  # only add_items has a quantity, so that is the base (it was about 10% before the fix)
        add = [spans for _, spans, i in train if i == "add_items"]
        self.assertGreater(sum(any(k == "QTY" for k, _, _ in spans) for spans in add) / len(add), 0.2)

class ReminderWithoutTask(unittest.TestCase):
    """"me alerta em 15 minutos": a reminder can have only a time. The task is empty."""

    def _reminders(self):
        train, _, _ = splits()
        return [(text, [k for k, _, _ in spans]) for text, spans, i in train if i == "set_reminder"]

    def test_some_reminders_have_only_a_time(self):
        reminders = self._reminders()
        self.assertGreater(len([1 for _, kinds in reminders if kinds == ["TIME"]]) / len(reminders), 0.1)

    def test_the_reminder_verbs_alerta_avisa_and_chama_come_with_and_without_a_task(self):
        reminders = self._reminders()
        for verb in ("alerta", "avisa", "chama"):
            self.assertGreater(len([1 for t, k in reminders if f"me {verb} " in t and k == ["TIME"]]), 3, f"{verb} without a task")
            self.assertGreater(len([1 for t, k in reminders if f"me {verb} " in t and "TASK" in k]), 3, f"{verb} with a task")


class Negatives(unittest.TestCase):
    """"me chama de João" and "me avisa quando o jogo começar" use the reminder verbs, but they are not reminders."""

    def _other(self):
        train, _, _ = splits()
        return [text for text, _, i in train if i == "other"]

    def test_other_has_sentences_with_me_chama_de_a_name(self):
        self.assertGreaterEqual(len([t for t in self._other() if "me chama de " in t or "me chamar de " in t]), 10)

    def test_other_has_event_based_requests_with_quando_and_se(self):
        self.assertGreaterEqual(len([t for t in self._other() if re.search(r"me (avisa|alerta|chama) (quando|se) ", t)]), 20)


class Rules(unittest.TestCase):
    """Rules on top of the two models: apply_rules(text, intent, spans) gives (intent, spans, missing)."""

    def test_a_reminder_with_no_slot_is_other(self):
        from nlu.joint.rules import apply_rules
        self.assertEqual(apply_rules("me chama de João", "set_reminder", []), ("other", [], []))

    def test_a_reminder_with_a_task_and_no_time_asks_for_the_time(self):
        from nlu.joint.rules import apply_rules
        spans = [("TASK", 12, 23)]
        self.assertEqual(apply_rules("me lembra de comprar pão", "set_reminder", spans), ("set_reminder", spans, ["TIME"]))

    def test_a_reminder_with_only_a_time_is_complete(self):
        from nlu.joint.rules import apply_rules
        spans = [("TIME", 9, 23)]
        self.assertEqual(apply_rules("me alerta em 15 minutos", "set_reminder", spans), ("set_reminder", spans, []))

    def test_a_reminder_with_a_task_and_a_time_is_complete(self):
        from nlu.joint.rules import apply_rules
        spans = [("TASK", 12, 23), ("TIME", 24, 35)]
        self.assertEqual(apply_rules("me lembra de comprar pão amanhã cedo", "set_reminder", spans)[2], [])

    def test_a_note_is_everything_after_the_trigger_even_when_the_model_cut_it(self):
        from nlu.joint.rules import apply_rules
        cases = [
            ("cria uma nota: reunião mudou para quinta", "reunião mudou para quinta"),
            ("cola um post-it com o número do encanador", "o número do encanador"),
            ("anota no quadro que a reunião mudou pra quinta", "a reunião mudou pra quinta"),
            ("deixa uma nota no quadro: o gás acabou", "o gás acabou"),
            ("nota: o aniversário da vovó é dia 12", "o aniversário da vovó é dia 12"),
            ("escreve no mural: trocar o filtro de água", "trocar o filtro de água"),
            ("anota no quadro ideias para a festa", "ideias para a festa"),
            ("novo post-it com senha do wifi", "senha do wifi"),
            ("anota que o gás acabou", "o gás acabou"),
            ("Cria uma Nota: Ligar pro João  ", "Ligar pro João"),
        ]
        for text, note in cases:
            second_word = text.index(note.split()[1])  # a wrong model span: it lost the first word of the note
            _, spans, missing = apply_rules(text, "create_note", [("NOTE", second_word, len(text))])
            self.assertEqual([(k, text[a:b]) for k, a, b in spans], [("NOTE", note)], text)
            self.assertEqual(missing, [])

    def test_a_note_with_no_text_asks_for_the_text(self):
        from nlu.joint.rules import apply_rules
        for text in ("cria uma nota", "cria uma nota:", "cola um post-it   "):
            self.assertEqual(apply_rules(text, "create_note", []), ("create_note", [], ["NOTE"]), text)

    def test_without_a_trigger_the_note_is_the_model_span_made_whole(self):
        from nlu.joint.rules import apply_rules
        spans = [("NOTE", 0, 2), ("NOTE", 3, 9)]
        self.assertEqual(apply_rules("o gás acabou", "create_note", spans), ("create_note", [("NOTE", 0, 9)], []))

    def test_the_other_intents_are_left_alone(self):
        from nlu.joint.rules import apply_rules
        spans = [("ITEM", 9, 14)]
        self.assertEqual(apply_rules("adiciona leite na lista", "add_items", spans), ("add_items", spans, []))
        self.assertEqual(apply_rules("que horas são", "other", []), ("other", [], []))


class Cut(unittest.TestCase):
    """The split model marks the first word of each command. cut() turns the marks into parts."""

    def _parts(self, text, starts):
        from nlu.joint.rules import cut
        return [text[a:b] for a, b in cut(text, starts)]

    def test_cut_at_the_marks_and_drop_the_joiners(self):
        t = "adiciona leite na lista e tira o pão"
        self.assertEqual(self._parts(t, [0, t.index("tira")]), ["adiciona leite na lista", "tira o pão"])
        t = "remove café da lista, depois adiciona chá na lista"
        self.assertEqual(self._parts(t, [0, t.index("adiciona")]), ["remove café da lista", "adiciona chá na lista"])
        t = "põe sal na lista, apaga pimenta da lista e me lembra amanhã"
        self.assertEqual(self._parts(t, [0, t.index("apaga"), t.index("me lembra")]), ["põe sal na lista", "apaga pimenta da lista", "me lembra amanhã"])

    def test_a_mark_on_the_joiner_still_gives_a_clean_part(self):
        t = "adiciona leite e tira o pão"
        self.assertEqual(self._parts(t, [0, t.index(" e tira") + 1]), ["adiciona leite", "tira o pão"])

    def test_a_depois_that_starts_a_time_is_kept(self):
        t = "adiciona leite e depois de amanhã me lembra de pagar a conta"
        self.assertEqual(self._parts(t, [0, t.index("depois")]), ["adiciona leite", "depois de amanhã me lembra de pagar a conta"])

    def test_text_before_the_first_mark_is_dropped_and_no_marks_gives_no_parts(self):
        self.assertEqual(self._parts("oi, adiciona leite", [4]), ["adiciona leite"])
        self.assertEqual(self._parts("que horas são", []), [])


class SplitCommands(unittest.TestCase):
    def test_two_parts_run_one_by_one_and_the_spans_move_to_the_whole_sentence(self):
        from nlu.joint.rules import split_commands
        t = "adiciona leite e tira o pão"
        runs = {"adiciona leite": ("add_items", [("ITEM", 9, 14)], []), "tira o pão": ("remove_items", [("ITEM", 7, 10)], [])}
        got = split_commands(t, [0, t.index("tira")], lambda part: runs[part])
        self.assertEqual(got, [("add_items", [("ITEM", 9, 14)], []), ("remove_items", [("ITEM", 24, 27)], [])])
        self.assertEqual(t[24:27], "pão")

    def test_fewer_than_two_parts_gives_none(self):
        from nlu.joint.rules import split_commands
        self.assertIsNone(split_commands("adiciona leite", [0], lambda part: ("add_items", [], [])))
        self.assertIsNone(split_commands("que horas são", [], lambda part: ("other", [], [])))

    def test_a_part_that_is_other_gives_none_so_the_bigger_model_gets_the_sentence(self):
        from nlu.joint.rules import split_commands
        t = "adiciona leite e toca jazz"
        run = lambda part: ("add_items", [], []) if part.startswith("adiciona") else ("other", [], [])
        self.assertIsNone(split_commands(t, [0, t.index("toca")], run))

    def test_split_score(self):
        from nlu.joint.metrics import split_score
        s = split_score([[0, 10], [0], []], [[0, 10], [0, 5], []])
        self.assertAlmostEqual(s["exact"], 2 / 3)
        self.assertEqual((s["multi_precision"], s["multi_recall"]), (0.5, 1.0))  # one false multi


class SplitData(unittest.TestCase):
    def test_cmd_is_the_first_word_of_every_command_and_nothing_else(self):
        from nlu.joint.data import split_sets
        train, _, _ = split_sets()
        for text, spans, kind in train:
            labels = bio(text, spans)
            self.assertNotIn("I-CMD", labels, text)
            n = labels.count("B-CMD")
            if kind == "none":
                self.assertEqual(n, 0, text)
            elif kind == "single":
                self.assertEqual((n, labels[0]), (1, "B-CMD"), text)
            else:
                self.assertIn(n, (2, 3), text)
                self.assertEqual(labels[0], "B-CMD", text)

    def test_the_split_training_set_has_multi_single_and_no_command_sentences_and_some_with_three_commands(self):
        from nlu.joint.data import split_sets
        train, _, _ = split_sets()
        kinds = Counter(k for _, _, k in train)
        self.assertEqual(set(kinds), {"multi", "single", "none"})
        self.assertGreater(min(kinds.values()), 500)
        self.assertTrue(any(len(s) == 3 for _, s, k in train if k == "multi"))

    def test_the_intent_data_has_sentences_with_three_commands_in_other(self):
        import random

        from nlu.joint.data import _multi
        text, spans = _multi("train", random.Random(1), 3)
        self.assertEqual(len(spans), 3)
        for _, a, b in spans:
            self.assertEqual(text[a:b], words(text[a:])[0][0])  # each mark is a whole word

    def test_no_split_test_sentence_is_in_the_training_set_and_the_pools_are_unseen(self):
        from nlu.joint.data import REAL_MULTI, split_sets
        train, new, real = split_sets()
        keys = {fold(t) for t, _, _ in train}
        for rows in (new, real, [(t, s, None) for t, s, _ in REAL_MULTI]):
            self.assertFalse(keys & {fold(t) for t, _, _ in rows})

    def test_no_multi_sentence_has_a_question_mark_before_its_last_command(self):
        from nlu.joint.data import split_sets
        train, _, _ = split_sets()
        for text, spans, kind in train:
            if kind == "multi":
                self.assertNotIn("?", text[:spans[-1][1]], text)

    def test_the_hand_written_split_sets(self):
        from nlu.joint.data import REAL_MULTI, REAL_SPLIT
        kinds = Counter(k for _, _, k in REAL_SPLIT)
        self.assertEqual(set(kinds), {"multi", "single", "none"})
        self.assertGreaterEqual(kinds["multi"], 12)
        for text, spans, kind in REAL_SPLIT:
            self.assertEqual(bio(text, spans).count("B-CMD"), {"none": 0, "single": 1}.get(kind, len(spans)), text)
        self.assertGreaterEqual(len(REAL_MULTI), 40)
        self.assertTrue(any(len(c) == 3 for _, _, c in REAL_MULTI))
        for text, spans, commands in REAL_MULTI:
            self.assertEqual(len(spans), len(commands), text)
            self.assertEqual(bio(text, spans).count("B-CMD"), len(commands), text)


class Golden(unittest.TestCase):
    """models/golden.py writes the fixture that the JavaScript port is tested against. The list of sentences needs no model."""

    def test_the_golden_sentences_have_the_kinds_that_the_port_must_handle(self):
        import unicodedata

        from nlu.joint.golden import sentences
        rows = sentences()
        texts = [r["text"] for r in rows]
        self.assertEqual(len(texts), len(set(texts)))
        self.assertEqual(Counter(r["set"] for r in rows)["generated"], 200)
        self.assertEqual({r["set"] for r in rows}, {"real", "split", "multi", "generated", "special"})
        self.assertGreaterEqual(len([t for t in texts if any(ord(c) > 127 for c in t)]), 5)
        self.assertTrue(any(unicodedata.normalize("NFD", t) == t and any(unicodedata.combining(c) for c in t) for t in texts), "a decomposed accent")
        self.assertTrue(any(ord(c) > 0x1F000 for t in texts for c in t), "an emoji")
        self.assertTrue(any("\u00a0" in t for t in texts), "a non-breaking space")
        self.assertTrue(any(len(t.split()) > 70 for t in texts), "a text that is cut at 64 word pieces")


class JointData(unittest.TestCase):
    """The data of the joint model (one body, three heads): one set of rows, each with the labels that are known. None = unknown, the loss skips it."""

    def _rows(self):
        from nlu.joint.data import joint_train
        return joint_train()

    def test_every_row_has_the_labels_of_its_kind(self):
        from nlu.joint.labels import INTENT_SLOTS
        for r in self._rows():
            if r["slots"] is not None:  # a single command: the intent, its slots, and the first word as the command start
                self.assertIn(r["intent"], INTENT_SLOTS)
                self.assertNotEqual(r["intent"], "other", r["text"])
                self.assertTrue(all(k in INTENT_SLOTS[r["intent"]] for k, _, _ in r["slots"]), r["text"])
                self.assertEqual(len(r["cmd"]), 1, r["text"])
                self.assertEqual(r["cmd"][0][1], words(r["text"])[0][1], r["text"])
            else:  # several commands, or no command: the intent is other and the slots are unknown
                self.assertEqual(r["intent"], "other", r["text"])
                self.assertIsNotNone(r["cmd"])
                self.assertIn(len(r["cmd"]), (0, 2, 3), r["text"])
            for kind, a, b in r["cmd"]:
                self.assertEqual(kind, "CMD")
                bio(r["text"], r["cmd"])  # every span is whole words

    def test_the_three_kinds_are_there_with_enough_rows(self):
        rows = self._rows()
        self.assertGreater(len(rows), 3000)
        kinds = Counter("single" if r["slots"] is not None else "multi" if r["cmd"] else "none" for r in rows)
        self.assertEqual(set(kinds), {"single", "multi", "none"})
        self.assertGreater(min(kinds.values()), 400)
        self.assertEqual(set(r["intent"] for r in rows), set(INTENTS))

    def test_no_test_sentence_is_in_the_joint_training_data(self):
        from nlu.joint.data import REAL, REAL_MULTI, REAL_SPLIT, split_sets, splits
        train = {fold(r["text"]) for r in self._rows()}
        tests = [REAL, REAL_SPLIT, [(t, 0, 0) for t, _, _ in REAL_MULTI], splits()[1], split_sets()[1]]
        for rows in tests:
            self.assertFalse(train & {fold(t) for t, _, _ in rows})


if __name__ == "__main__":
    unittest.main()
