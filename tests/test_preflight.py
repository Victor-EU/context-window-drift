"""Tests for src/preflight.py — mock SDK tests for caching validation logic."""

from unittest.mock import MagicMock, patch


# ---------------------------------------------------------------------------
# Anthropic caching test
# ---------------------------------------------------------------------------


def _make_anthropic_response(cache_creation=0, cache_read=0):
    resp = MagicMock()
    resp.usage.cache_creation_input_tokens = cache_creation
    resp.usage.cache_read_input_tokens = cache_read
    return resp


@patch.dict("os.environ", {"ANTHROPIC_API_KEY": "test-key"})
@patch("anthropic.Anthropic")
def test_anthropic_caching_pass(mock_cls):
    """Call 1 writes cache, call 2 reads — should return True."""
    mock_client = MagicMock()
    mock_cls.return_value = mock_client
    mock_client.messages.create.side_effect = [
        _make_anthropic_response(cache_creation=5000, cache_read=0),
        _make_anthropic_response(cache_creation=0, cache_read=5000),
    ]

    from src.preflight import test_anthropic_caching
    assert test_anthropic_caching() is True
    assert mock_client.messages.create.call_count == 2


@patch.dict("os.environ", {"ANTHROPIC_API_KEY": "test-key"})
@patch("anthropic.Anthropic")
def test_anthropic_caching_fail_no_write(mock_cls):
    """If call 1 reports no cache write, should return False."""
    mock_client = MagicMock()
    mock_cls.return_value = mock_client
    mock_client.messages.create.side_effect = [
        _make_anthropic_response(cache_creation=0, cache_read=0),
        _make_anthropic_response(cache_creation=0, cache_read=0),
    ]

    from src.preflight import test_anthropic_caching
    assert test_anthropic_caching() is False


@patch.dict("os.environ", {"ANTHROPIC_API_KEY": "test-key"})
@patch("anthropic.Anthropic")
def test_anthropic_caching_fail_no_read(mock_cls):
    """If call 2 reports no cache read, should return False."""
    mock_client = MagicMock()
    mock_cls.return_value = mock_client
    mock_client.messages.create.side_effect = [
        _make_anthropic_response(cache_creation=5000, cache_read=0),
        _make_anthropic_response(cache_creation=0, cache_read=0),
    ]

    from src.preflight import test_anthropic_caching
    assert test_anthropic_caching() is False


# ---------------------------------------------------------------------------
# Google caching test
# ---------------------------------------------------------------------------


@patch.dict("os.environ", {"GOOGLE_API_KEY": "test-key"})
@patch("google.generativeai.GenerativeModel")
@patch("google.generativeai.caching.CachedContent")
@patch("google.generativeai.configure")
def test_google_caching_pass(mock_configure, mock_cached_cls, mock_model_cls):
    """Create cache, use it, delete — should return True."""
    mock_cache = MagicMock()
    mock_cache.name = "cachedContents/test-123"
    mock_cached_cls.create.return_value = mock_cache

    mock_response = MagicMock()
    mock_response.usage_metadata.cached_content_token_count = 34000
    mock_model = MagicMock()
    mock_model.generate_content.return_value = mock_response
    mock_model_cls.from_cached_content.return_value = mock_model

    from src.preflight import test_google_caching
    assert test_google_caching() is True
    mock_cache.delete.assert_called_once()


@patch.dict("os.environ", {"GOOGLE_API_KEY": "test-key"})
@patch("google.generativeai.GenerativeModel")
@patch("google.generativeai.caching.CachedContent")
@patch("google.generativeai.configure")
def test_google_caching_fail_no_cached_tokens(
    mock_configure, mock_cached_cls, mock_model_cls
):
    """If response shows 0 cached tokens, should return False."""
    mock_cache = MagicMock()
    mock_cache.name = "cachedContents/test-456"
    mock_cached_cls.create.return_value = mock_cache

    mock_response = MagicMock()
    mock_response.usage_metadata.cached_content_token_count = 0
    mock_model = MagicMock()
    mock_model.generate_content.return_value = mock_response
    mock_model_cls.from_cached_content.return_value = mock_model

    from src.preflight import test_google_caching
    assert test_google_caching() is False
    mock_cache.delete.assert_called_once()


# ---------------------------------------------------------------------------
# Main function
# ---------------------------------------------------------------------------


@patch.dict("os.environ", {"ANTHROPIC_API_KEY": "k", "GOOGLE_API_KEY": "k"})
@patch("src.preflight.test_google_caching", return_value=True)
@patch("src.preflight.test_anthropic_caching", return_value=True)
def test_main_all_pass(mock_anthropic, mock_google):
    """main() should exit cleanly when both pass."""
    from src.preflight import main
    # Should not raise SystemExit
    main()


@patch.dict("os.environ", {"ANTHROPIC_API_KEY": "k", "GOOGLE_API_KEY": "k"})
@patch("src.preflight.test_google_caching", return_value=False)
@patch("src.preflight.test_anthropic_caching", return_value=True)
def test_main_one_fails(mock_anthropic, mock_google):
    """main() should sys.exit(1) when one provider fails."""
    import pytest
    from src.preflight import main
    with pytest.raises(SystemExit) as exc_info:
        main()
    assert exc_info.value.code == 1
