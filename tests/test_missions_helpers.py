"""
test_missions_helpers.py
------------------------
Tests for mission helpers:
  - _load_specialist_prompt (missions)
"""

from unittest.mock import MagicMock, patch
from missions import _load_specialist_prompt
from schema import SpecialistType


# ---------------------------------------------------------------------------
# _load_specialist_prompt
# ---------------------------------------------------------------------------

class TestLoadSpecialistPrompt:
    def test_retail_specialist_loaded(self):
        result = _load_specialist_prompt(SpecialistType.RETAIL)
        assert isinstance(result, str)
        assert len(result) > 50  # Should be a real prompt, not empty

    def test_finance_specialist_loaded(self):
        result = _load_specialist_prompt(SpecialistType.FINANCE)
        assert isinstance(result, str)
        assert len(result) > 50

    def test_sports_specialist_loaded(self):
        result = _load_specialist_prompt(SpecialistType.SPORTS)
        assert isinstance(result, str)
        assert len(result) > 50

    def test_healthcare_specialist_loaded(self):
        result = _load_specialist_prompt(SpecialistType.HEALTHCARE)
        assert isinstance(result, str)
        assert len(result) > 50

    def test_logistics_specialist_loaded(self):
        result = _load_specialist_prompt(SpecialistType.LOGISTICS)
        assert isinstance(result, str)
        assert len(result) > 50

    def test_general_specialist_loaded(self):
        result = _load_specialist_prompt(SpecialistType.GENERAL)
        assert isinstance(result, str)
        assert len(result) > 50

    def test_missing_specialist_falls_back_to_general(self, monkeypatch, tmp_path):
        """A specialist type without a prompt file falls back to GENERAL.txt."""
        # Monkeypatch the Path class to intercept the specialist path check
        mock_specialist = MagicMock(spec=SpecialistType)
        mock_specialist.value = "NONEXISTENT_DOMAIN_XYZ"

        with patch("missions.logfire") as mock_logfire:
            result = _load_specialist_prompt(mock_specialist)

        # Should have fallen back — logfire.warn called
        mock_logfire.warn.assert_called_once()
        assert isinstance(result, str)
        assert len(result) > 50  # GENERAL.txt content

    def test_all_specialist_types_are_loadable(self):
        """Smoke test: every SpecialistType enum value resolves without error."""
        for st in SpecialistType:
            result = _load_specialist_prompt(st)
            assert isinstance(result, str)
            assert len(result) > 0, f"Empty prompt for specialist type {st.value}"

    def test_returned_prompt_is_stripped(self):
        """load_specialist_prompt returns stripped text (no leading/trailing whitespace)."""
        result = _load_specialist_prompt(SpecialistType.GENERAL)
        assert result == result.strip()
