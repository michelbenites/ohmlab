import pytest

from ohmlab.errors import NetlistError
from ohmlab.tokenizer import include_name, split_line, tokenize


def kinds(tokens):
    return [(t.kind, t.text) for t in tokens]


def test_split_line_words_and_symbols():
    tokens = split_line("V1 in 0 SIN(0, 1 1k) ac=2", 2)
    assert kinds(tokens) == [
        ("word", "v1"), ("word", "in"), ("word", "0"), ("word", "sin"), ("lparen", "("),
        ("word", "0"), ("word", "1"), ("word", "1k"), ("rparen", ")"),
        ("word", "ac"), ("equals", "="), ("word", "2"),
    ]


def test_split_line_expression():
    assert kinds(split_line("R1 a b {R * 2}", 3))[-1] == ("expr", "r * 2")


def test_split_line_errors():
    with pytest.raises(NetlistError, match="line 4: missing '}'"):
        split_line("R1 a b {1+2", 4)
    with pytest.raises(NetlistError, match="unexpected '}'"):
        split_line("R1 a b 1}", 4)


def test_tokenize_title_comments_and_continuation():
    title, lines = tokenize("My Title\n* comment\nR1 a b 1k ; inline\n+ tc1=0.1\n\nC1 b 0 1u\n.end\nR9 x y 1\n")
    assert title == "My Title"
    assert [line.number for line in lines] == [3, 6]
    assert kinds(lines[0].tokens)[-3:] == [("word", "tc1"), ("equals", "="), ("word", "0.1")]
    assert len(lines) == 2


def test_tokenize_empty_or_blank_title():
    with pytest.raises(NetlistError, match="title"):
        tokenize("")
    with pytest.raises(NetlistError, match="line 1"):
        tokenize("   \nR1 a 0 1\n")


def test_continuation_needs_a_line():
    with pytest.raises(NetlistError, match="line 2: continuation"):
        tokenize("title\n+ 1k\n")


def test_line_must_start_with_word():
    with pytest.raises(NetlistError, match="can not start with '='"):
        tokenize("title\n= 3\n")


def test_include_uses_loader_and_file_line_numbers():
    files = {"lib.cir": "* lib\nR2 b 0 2k\n"}

    def loader(name, where):
        return files[name]

    title, lines = tokenize("t\nR1 a b 1k\n.include lib.cir\nV1 a 0 1\n", loader)
    assert [line.number for line in lines[:2]] == [2, "lib.cir:2"]
    files["lib.cir"] = "R3 b 0 {\n"
    with pytest.raises(NetlistError, match="line lib.cir:1: missing"):
        tokenize("t\n.include lib.cir\n", loader)


def test_include_errors():
    with pytest.raises(NetlistError, match="only works when the netlist is read from a file"):
        tokenize("t\n.include x.cir\n")
    with pytest.raises(NetlistError, match="nested too deep"):
        tokenize("t\n.include self.cir\n", lambda name, where: ".include self.cir\n")
    with pytest.raises(NetlistError, match="needs a file name"):
        include_name(".include", 2)


def test_include_name_keeps_case_and_quotes():
    assert include_name('.include "Models/Diode.lib"', 3) == "Models/Diode.lib"
