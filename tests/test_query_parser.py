from src.query_parser import QueryParser, Vocabulary


def test_vocabulary_comes_from_the_data(rows):
    vocab = Vocabulary.from_rows(rows)
    assert "kubernetes" in vocab.skills
    assert "pune" in vocab.locations
    assert "product manager" in vocab.titles


def test_typos_are_tolerated(parser):
    f = parser.parse("Find remtoe prodct manager jobs with kubernets experience")
    assert f.work_modes == ("remote",)
    assert f.titles == ("product manager",)
    assert f.skills == ("kubernetes",)


def test_closest_title_wins(parser):
    # "project manager" is also above the threshold, but "product manager" is closer.
    assert parser.parse("product manager roles").titles == ("product manager",)
    assert parser.parse("project manager roles").titles == ("project manager",)


def test_short_skills_need_an_exact_match(parser):
    assert "sql" in parser.parse("jobs with sql").skills
    # "aws" must not be found inside unrelated words.
    assert parser.parse("jobs with laws and awards").skills == ()


def test_new_skill_in_data_is_picked_up_without_code_changes(rows):
    rows[0]["Skills Required"] += ", LangChain"
    parser = QueryParser(Vocabulary.from_rows(rows))
    assert "langchain" in parser.parse("langchain jobs").skills


def test_work_mode_synonyms(parser):
    assert parser.parse("wfh jobs").work_modes == ("remote",)
    assert parser.parse("on-site design jobs").work_modes == ("onsite",)


def test_query_without_filter_words(parser):
    assert parser.parse("something interesting to work on").is_empty()
