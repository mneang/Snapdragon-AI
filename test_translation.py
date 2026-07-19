"""
Unit tests for translation engine utility functions, routing logic,
and fixed phrases handling.

These tests cover the pure-logic functions without requiring ONNX models
or large model downloads, making them fast and suitable for CI.

Run with: pytest test_translation.py -v
"""

import re
import pytest


# ---------------------------------------------------------------------------
# translation_engine utility functions
# ---------------------------------------------------------------------------

from translation_engine import (
    flatten,
    trim_repeating_pattern,
    postprocess_translation,
    deduplicate_similar_sentences,
    regex_clean,
    remove_all_repeated_phrases,
    clean_repetitions,
    clean_pivot_text,
    is_valid_chinese,
    is_valid_english,
    remove_repeated_tail,
    contains_hangul,
    remove_duplicate_adjacent,
)


class TestFlatten:
    def test_flat_list_unchanged(self):
        assert flatten([1, 2, 3]) == [1, 2, 3]

    def test_nested_list(self):
        assert flatten([[1, 2], [3, [4, 5]]]) == [1, 2, 3, 4, 5]

    def test_empty_list(self):
        assert flatten([]) == []

    def test_deeply_nested(self):
        assert flatten([[[[1]]]]) == [1]


class TestTrimRepeatingPattern:
    def test_no_repetition(self):
        tokens = [1, 2, 3, 4, 5]
        assert trim_repeating_pattern(tokens) == [1, 2, 3, 4, 5]

    def test_repetition_at_end(self):
        tokens = [1, 2, 3, 4, 3, 4, 3, 4]
        result = trim_repeating_pattern(tokens, pattern_length=2, min_repeats=3)
        assert result == [1, 2]

    def test_insufficient_repeats(self):
        tokens = [1, 2, 3, 4, 3, 4]
        result = trim_repeating_pattern(tokens, pattern_length=2, min_repeats=3)
        assert result == [1, 2, 3, 4, 3, 4]

    def test_empty_tokens(self):
        assert trim_repeating_pattern([]) == []


class TestPostprocessTranslation:
    def test_single_period(self):
        assert postprocess_translation("Hello.") == "Hello."

    def test_multiple_periods(self):
        assert postprocess_translation("Hello...") == "Hello."

    def test_multiple_exclamations(self):
        assert postprocess_translation("Wow!!!") == "Wow!"

    def test_multiple_questions(self):
        assert postprocess_translation("Really???") == "Really?"

    def test_mixed_punctuation_at_end(self):
        result = postprocess_translation("Hello!!?")
        assert result.endswith("?") or result.endswith("!")

    def test_no_trailing_punctuation(self):
        assert postprocess_translation("Hello") == "Hello"


class TestRegexClean:
    def test_no_repetition(self):
        assert regex_clean("Hello world") == "Hello world"

    def test_consecutive_phrase_repetition(self):
        result = regex_clean("the cat the cat the cat")
        assert result == "the cat the cat"

    def test_case_insensitive(self):
        result = regex_clean("hello world Hello World hello world")
        assert "hello world" in result.lower()


class TestRemoveAllRepeatedPhrases:
    def test_no_repetition(self):
        assert remove_all_repeated_phrases("hello world test") == "hello world test"

    def test_immediate_ngram_repetition(self):
        result = remove_all_repeated_phrases("a b c a b c a b c", n=3)
        assert result == "a b c"

    def test_single_phrase(self):
        assert remove_all_repeated_phrases("only one phrase here") == "only one phrase here"


class TestCleanRepetitions:
    def test_iterative_cleaning(self):
        result = clean_repetitions("x y z x y z x y z")
        assert result == "x y z"

    def test_no_repetition(self):
        assert clean_repetitions("no repeats here") == "no repeats here"


class TestCleanPivotText:
    def test_adds_trailing_period(self):
        result = clean_pivot_text("Hello world")
        assert result.endswith(".")

    def test_no_double_period(self):
        result = clean_pivot_text("Hello world.")
        assert result == "Hello world."

    def test_removes_repeated_phrases(self):
        result = clean_pivot_text("the test the test the test sentence.")
        assert "the test the test" not in result


class TestIsValidChinese:
    def test_valid_chinese(self):
        assert is_valid_chinese("这是一个测试。") is True

    def test_english_text(self):
        assert is_valid_chinese("Hello world") is False

    def test_empty_text(self):
        assert is_valid_chinese("") is False

    def test_mixed_text(self):
        assert is_valid_chinese("Hello 你好") is False


class TestIsValidEnglish:
    def test_valid_english(self):
        assert is_valid_english("Hello world, this is a test.") is True

    def test_chinese_text(self):
        assert is_valid_english("这是一个测试") is False

    def test_empty_text(self):
        assert is_valid_english("") is False

    def test_numbers_only(self):
        assert is_valid_english("12345") is False


class TestContainsHangul:
    def test_korean_text(self):
        assert contains_hangul("안녕하세요") is True

    def test_english_text(self):
        assert contains_hangul("Hello") is False

    def test_mixed_text(self):
        assert contains_hangul("Hello 안녕하세요") is True

    def test_japanese_text(self):
        assert contains_hangul("こんにちは") is False


class TestRemoveDuplicateAdjacent:
    def test_no_duplicates(self):
        assert remove_duplicate_adjacent("hello world") == "hello world"

    def test_adjacent_duplicates(self):
        result = remove_duplicate_adjacent("hello hello world")
        assert result == "hello world"

    def test_multiple_duplicates(self):
        result = remove_duplicate_adjacent("a a b b c")
        assert result == "a b c"


class TestRemoveRepeatedTail:
    def test_no_repeated_tail(self):
        text = "First sentence. Second different sentence."
        assert remove_repeated_tail(text) == text

    def test_repeated_tail(self):
        text = "This is important. This is important."
        result = remove_repeated_tail(text)
        assert result == "This is important."


# ---------------------------------------------------------------------------
# translation_routing functions
# ---------------------------------------------------------------------------

from translation_routing import get_translation_path, AVAILABLE_MODEL_KEYS


class TestAvailableModelKeys:
    def test_all_expected_keys_present(self):
        expected = [
            "ja-en", "en-zh", "zh-en", "ko-en", "en-ko",
            "ja-ko", "ko-ja", "ja-zh", "zh-ja", "ko-zh", "zh-ko",
        ]
        for key in expected:
            assert key in AVAILABLE_MODEL_KEYS, f"Missing model key: {key}"

    def test_total_count(self):
        assert len(AVAILABLE_MODEL_KEYS) == 11


class TestGetTranslationPath:
    def test_direct_path_ja_en(self):
        path = get_translation_path("ja", "en")
        assert path == ["ja-en"]

    def test_direct_path_en_zh(self):
        path = get_translation_path("en", "zh")
        assert path == ["en-zh"]

    def test_direct_path_ja_ko(self):
        path = get_translation_path("ja", "ko")
        assert path == ["ja-ko"]

    def test_direct_path_ko_ja(self):
        path = get_translation_path("ko", "ja")
        assert path == ["ko-ja"]

    def test_pivot_path_en_ja(self):
        path = get_translation_path("en", "ja")
        assert path is None, "en-ja should have no path (model unavailable)"

    def test_direct_path_ko_zh(self):
        path = get_translation_path("ko", "zh")
        assert path == ["ko-zh"]

    def test_direct_path_zh_ko(self):
        path = get_translation_path("zh", "ko")
        assert path == ["zh-ko"]

    def test_no_path_for_unknown(self):
        path = get_translation_path("fr", "de")
        assert path is None


# ---------------------------------------------------------------------------
# fixed_phrases functions
# ---------------------------------------------------------------------------

from fixed_phrases import (
    FIXED_PHRASES,
    protect_fixed_phrases,
    restore_fixed_phrases,
    check_fixed_phrases,
)


class TestFixedPhrases:
    def test_japanese_phrases_exist(self):
        assert "よろしくお願いいたします" in FIXED_PHRASES
        assert "お世話になっております" in FIXED_PHRASES

    def test_korean_phrases_exist(self):
        assert "감사합니다" in FIXED_PHRASES
        assert "죄송합니다" in FIXED_PHRASES


class TestProtectFixedPhrases:
    def test_no_phrase_in_text(self):
        text = "Hello world, no fixed phrases here."
        protected, markers = protect_fixed_phrases(text)
        assert protected == text
        assert markers == {}

    def test_single_phrase(self):
        text = "こんにちは。よろしくお願いいたします。"
        protected, markers = protect_fixed_phrases(text)
        assert "よろしくお願いいたします" not in protected
        assert "__FIXED_1__" in protected
        assert markers["__FIXED_1__"] == "Looking forward to working with you."

    def test_multiple_phrases(self):
        text = "お世話になっております。よろしくお願いいたします。"
        protected, markers = protect_fixed_phrases(text)
        assert len(markers) == 2
        assert "お世話になっております" not in protected
        assert "よろしくお願いいたします" not in protected


class TestRestoreFixedPhrases:
    def test_roundtrip(self):
        text = "こんにちは。よろしくお願いいたします。"
        protected, markers = protect_fixed_phrases(text)
        restored = restore_fixed_phrases(protected, markers)
        assert "Looking forward to working with you." in restored

    def test_empty_markers(self):
        assert restore_fixed_phrases("Hello", {}) == "Hello"


class TestCheckFixedPhrases:
    def test_direct_replacement(self):
        text = "こんにちは、よろしくお願いいたします。"
        result = check_fixed_phrases(text)
        assert "Looking forward to working with you." in result

    def test_no_phrases(self):
        text = "Hello world"
        assert check_fixed_phrases(text) == text
