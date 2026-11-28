from src.demo.rewrite import build_messages, map_question, normalize, parse_reply

CHOICES = [{"row": 10, "question": "Is there a road?"}, {"row": 11, "question": "How many buildings are there?"},
           {"row": 12, "question": "What is the area covered by grass?"}]


class Fake:
    def __init__(self, reply="2", fail=False):
        self.reply, self.fail, self.messages = reply, fail, []

    def complete(self, messages):
        self.messages.append(messages)
        if self.fail:
            raise RuntimeError("LLM request failed: offline")
        return self.reply, 5


def test_exact_questions_need_no_llm():
    client = Fake()
    mapping = map_question("  how many BUILDINGS are there ", CHOICES, client, 200)
    assert (mapping.row, mapping.how) == (11, "exact") and not client.messages
    assert map_question("Is there a road", CHOICES, None, 200).row == 10  # offline too
    assert normalize("Is there  a road?") == "is there a road"


def test_the_llm_picks_a_listed_question_and_code_checks_it():
    client = Fake("2")
    mapping = map_question("count the houses please", CHOICES, client, 200)
    assert (mapping.row, mapping.question, mapping.how) == (11, "How many buildings are there?", "llm")
    sent = client.messages[0][1]["content"]
    assert "1. Is there a road?" in sent and "3. What is the area covered by grass?" in sent
    assert "User's question: count the houses please" in sent


def test_no_match_bad_replies_and_no_llm_choose_nothing():
    assert map_question("is there a lake?", CHOICES, Fake("0"), 200).how == "none"
    for reply in ("7", "two", "2 or 3", ""):
        mapping = map_question("count houses", CHOICES, Fake(reply), 200)
        assert (mapping.row, mapping.how) == (None, "invalid"), reply
    assert map_question("count houses", CHOICES, None, 200).how == "unavailable"
    assert map_question("count houses", CHOICES, Fake(fail=True), 200).how == "unavailable"
    assert map_question("   ", CHOICES, Fake(), 200).how == "invalid"
    assert map_question("x" * 300, CHOICES, Fake(), 200).how == "invalid"


def test_parse_reply_accepts_only_a_number_on_the_list():
    assert parse_reply(" 3 ", 3) == 3 and parse_reply("3.", 3) == 3 and parse_reply("0", 3) == 0
    assert parse_reply("4", 3) is None and parse_reply("#3", 3) is None


def test_messages_number_the_list_from_one():
    messages = build_messages("q", ["a?", "b?"])
    assert messages[0]["role"] == "system" and "1. a?\n2. b?" in messages[1]["content"]
