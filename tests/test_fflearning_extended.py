"""Extended tests for PLATO Forward-Forward Learning.

Covers: recommendation engine, fleet edge cases, goodness math edge cases,
reinforcement behavior, network failure modes, learning dynamics over time,
and run_learning_cycle integration.
"""

import pytest
from unittest.mock import patch, MagicMock
from plato_fflearning import ForwardForwardLearner


# ─── Recommendation Engine ───


class TestRecommendations:
    def test_recommendation_seeking_positive(self):
        ff = ForwardForwardLearner()
        ff.state["agent"] = 0.2
        rec = ff.get_learning_state("agent")["recommendation"]
        assert "seek positive" in rec

    def test_recommendation_normal_learning(self):
        ff = ForwardForwardLearner()
        ff.state["agent"] = 0.5
        rec = ff.get_learning_state("agent")["recommendation"]
        assert "normally" in rec

    def test_recommendation_highly_reliable(self):
        ff = ForwardForwardLearner()
        ff.state["agent"] = 0.9
        rec = ff.get_learning_state("agent")["recommendation"]
        assert "reliable" in rec

    def test_recommendation_boundary_03(self):
        """At exactly 0.3, recommendation changes."""
        ff = ForwardForwardLearner()
        ff.state["agent"] = 0.3
        rec = ff.get_learning_state("agent")["recommendation"]
        assert "normally" in rec  # 0.3 is NOT < 0.3

    def test_recommendation_at_06_is_reliable(self):
        """At exactly 0.6, recommendation transitions to 'highly reliable'."""
        ff = ForwardForwardLearner()
        ff.state["agent"] = 0.6
        rec = ff.get_learning_state("agent")["recommendation"]
        assert "reliable" in rec  # 0.6 is NOT < 0.6, so it's reliable

    def test_recommendation_just_below_03(self):
        ff = ForwardForwardLearner()
        ff.state["agent"] = 0.299
        rec = ff.get_learning_state("agent")["recommendation"]
        assert "seek positive" in rec


# ─── Goodness Math Edge Cases ───


class TestGoodnessMath:
    def test_many_positive_passes_converge_to_1(self):
        """Repeated positive passes push goodness toward 1.0, clamped at or below."""
        ff = ForwardForwardLearner()
        ff.state["a"] = 0.5
        for _ in range(100):
            ff.positive_pass("a", "good")
        assert ff.state["a"] <= 1.0
        assert ff.state["a"] > 0.95

    def test_many_negative_passes_converge_to_0(self):
        """Repeated negative passes push goodness toward 0, clamped at or above."""
        ff = ForwardForwardLearner()
        ff.state["a"] = 0.5
        for _ in range(100):
            ff.negative_pass("a", "bad")
        assert ff.state["a"] >= 0.0
        assert ff.state["a"] < 0.05

    def test_alternating_passes_stay_moderate(self):
        """Alternating positive/negative should keep goodness roughly moderate."""
        ff = ForwardForwardLearner()
        ff.state["a"] = 0.5
        for _ in range(50):
            ff.positive_pass("a", "good")
            ff.negative_pass("a", "bad")
        assert 0.3 < ff.state["a"] < 0.7

    def test_goodness_at_exactly_0(self):
        ff = ForwardForwardLearner()
        ff.state["a"] = 0.0
        result = ff.positive_pass("a", "first good thing")
        assert result["goodness"] > 0.0

    def test_goodness_at_exactly_1(self):
        ff = ForwardForwardLearner()
        ff.state["a"] = 1.0
        result = ff.negative_pass("a", "setback")
        assert result["goodness"] < 1.0

    def test_positive_boost_value(self):
        """Verify the exact POSITIVE_BOOST constant is used."""
        ff = ForwardForwardLearner()
        ff.state["a"] = 0.5
        ff.positive_pass("a", "test")
        expected = (0.5 * 0.95) + 0.15
        assert abs(ff.state["a"] - expected) < 0.0001

    def test_negative_penalty_value(self):
        """Verify the exact NEGATIVE_PENALTY constant is used."""
        ff = ForwardForwardLearner()
        ff.state["a"] = 0.5
        ff.negative_pass("a", "test")
        expected = (0.5 * 0.95) - 0.08
        assert abs(ff.state["a"] - expected) < 0.0001


# ─── Reinforcement Behavior ───


class TestReinforcement:
    def test_reinforce_tiles_returns_input_ids(self):
        ff = ForwardForwardLearner()
        result = ff._reinforce_tiles(["t1", "t2", "t3"])
        assert result == ["t1", "t2", "t3"]

    def test_reinforce_empty_list(self):
        ff = ForwardForwardLearner()
        result = ff._reinforce_tiles([])
        assert result == []

    def test_positive_pass_with_no_tiles_no_reinforcement(self):
        ff = ForwardForwardLearner()
        ff.state["a"] = 0.95  # Above threshold
        result = ff.positive_pass("a", "great", associated_tiles=None)
        assert result["tiles_reinforced"] == []

    def test_positive_pass_with_tiles_below_threshold(self):
        ff = ForwardForwardLearner()
        ff.state["a"] = 0.3  # Below threshold
        result = ff.positive_pass("a", "okay", associated_tiles=["t1"])
        assert result["tiles_reinforced"] == []
        assert result["threshold_exceeded"] is False

    def test_threshold_boundary(self):
        """Goodness exactly at threshold should not trigger reinforcement."""
        ff = ForwardForwardLearner()
        ff.state["a"] = 0.6437  # (0.6437 * 0.95) + 0.15 = 0.7615... > 0.7
        # Actually this WILL exceed. Let's find a value that lands exactly at 0.7
        # (x * 0.95) + 0.15 = 0.7 → x = (0.7 - 0.15) / 0.95 = 0.5789...
        ff.state["a"] = (0.7 - 0.15) / 0.95
        result = ff.positive_pass("a", "boundary", associated_tiles=["t1"])
        # Goodness should be exactly 0.7 (within float precision)
        assert abs(result["goodness"] - 0.7) < 0.001
        # At exactly 0.7, threshold_exceeded should be False (> not >=)
        assert result["threshold_exceeded"] is False


# ─── Network Failure Modes ───


class TestNetworkFailures:
    @patch("plato_fflearning.requests.post")
    def test_positive_pass_silent_on_network_error(self, mock_post):
        mock_post.side_effect = ConnectionError("network down")
        ff = ForwardForwardLearner()
        result = ff.positive_pass("a", "test")  # Should not raise
        assert result["pass"] == "positive"

    @patch("plato_fflearning.requests.post")
    def test_negative_pass_silent_on_network_error(self, mock_post):
        mock_post.side_effect = TimeoutError("timeout")
        ff = ForwardForwardLearner()
        result = ff.negative_pass("a", "test")  # Should not raise
        assert result["pass"] == "negative"

    @patch("plato_fflearning.requests.post")
    def test_positive_pass_silent_on_generic_exception(self, mock_post):
        mock_post.side_effect = Exception("something broke")
        ff = ForwardForwardLearner()
        result = ff.positive_pass("a", "test")
        assert result["pass"] == "positive"

    @patch("plato_fflearning.requests.get")
    def test_count_tiles_returns_zero_on_error(self, mock_get):
        mock_get.side_effect = ConnectionError("down")
        ff = ForwardForwardLearner()
        count = ff._count_tiles_in_room("any_room", "any_agent")
        assert count == 0

    @patch("plato_fflearning.requests.get")
    def test_count_tiles_returns_zero_on_non_200(self, mock_get):
        mock_resp = MagicMock()
        mock_resp.status_code = 404
        mock_get.return_value = mock_resp
        ff = ForwardForwardLearner()
        count = ff._count_tiles_in_room("any_room", "any_agent")
        assert count == 0

    @patch("plato_fflearning.requests.get")
    def test_count_tiles_filters_by_agent(self, mock_get):
        mock_resp = MagicMock()
        mock_resp.status_code = 200
        mock_resp.json.return_value = {
            "tiles": [
                {"agent": "alpha"},
                {"agent": "beta"},
                {"agent": "alpha"},
            ]
        }
        mock_get.return_value = mock_resp
        ff = ForwardForwardLearner()
        count = ff._count_tiles_in_room("room", "alpha")
        assert count == 2


# ─── Learning State Query ───


class TestLearningState:
    def test_learning_state_contains_all_fields(self):
        ff = ForwardForwardLearner()
        ff.state["a"] = 0.7
        state = ff.get_learning_state("a")
        assert "agent" in state
        assert "goodness" in state
        assert "level" in state
        assert "positive_tiles" in state
        assert "negative_tiles" in state
        assert "recommendation" in state

    def test_learning_state_for_unknown_agent(self):
        ff = ForwardForwardLearner()
        state = ff.get_learning_state("brand_new")
        assert state["goodness"] == 0.5
        assert state["level"] == "moderate"

    @patch("plato_fflearning.requests.get")
    def test_positive_tiles_counted(self, mock_get):
        mock_resp = MagicMock()
        mock_resp.status_code = 200
        mock_resp.json.return_value = {
            "tiles": [{"agent": "a"}, {"agent": "a"}, {"agent": "b"}]
        }
        mock_get.return_value = mock_resp
        ff = ForwardForwardLearner()
        ff.state["a"] = 0.7
        state = ff.get_learning_state("a")
        assert state["positive_tiles"] == 2


# ─── Fleet State Edge Cases ───


class TestFleetStateEdge:
    def test_single_agent_fleet(self):
        ff = ForwardForwardLearner()
        ff.state["solo"] = 0.5
        fleet = ff.get_fleet_learning_state()
        assert fleet["total_agents"] == 1
        assert fleet["fleet_goodness_avg"] == 0.5

    def test_all_agents_high(self):
        ff = ForwardForwardLearner()
        ff.state["a"] = 0.9
        ff.state["b"] = 0.85
        ff.state["c"] = 0.95
        fleet = ff.get_fleet_learning_state()
        assert fleet["high_reliability_agents"] == 3
        assert fleet["low_reliability_agents"] == 0

    def test_all_agents_low(self):
        ff = ForwardForwardLearner()
        ff.state["a"] = 0.1
        ff.state["b"] = 0.2
        fleet = ff.get_fleet_learning_state()
        assert fleet["high_reliability_agents"] == 0
        assert fleet["low_reliability_agents"] == 2

    def test_by_agent_rounds_to_3_decimals(self):
        ff = ForwardForwardLearner()
        ff.state["a"] = 0.123456789
        fleet = ff.get_fleet_learning_state()
        assert fleet["by_agent"]["a"] == 0.123


# ─── Run Learning Cycle Integration ───


class TestRunLearningCycle:
    def test_positive_cycle_returns_positive(self):
        ff = ForwardForwardLearner()
        ff.state["a"] = 0.5
        result = ff.run_learning_cycle("a", True, "good thing happened")
        assert result["pass"] == "positive"
        assert result["goodness"] > 0.5

    def test_negative_cycle_returns_negative(self):
        ff = ForwardForwardLearner()
        ff.state["a"] = 0.5
        result = ff.run_learning_cycle("a", False, "bad thing happened")
        assert result["pass"] == "negative"
        assert result["goodness"] < 0.5

    def test_cycle_creates_agent_if_missing(self):
        ff = ForwardForwardLearner()
        result = ff.run_learning_cycle("ghost", True, "first experience")
        assert "ghost" in ff.state

    def test_alternating_cycles(self):
        ff = ForwardForwardLearner()
        ff.state["a"] = 0.5
        r1 = ff.run_learning_cycle("a", True, "good")
        r2 = ff.run_learning_cycle("a", False, "bad")
        assert r1["pass"] == "positive"
        assert r2["pass"] == "negative"
        # After one positive and one negative, goodness should be different from 0.5
        assert ff.state["a"] != 0.5


# ─── Goodness Level Boundaries ───


class TestLevelBoundaries:
    def test_boundary_02(self):
        """0.2 is the boundary between critical and low."""
        ff = ForwardForwardLearner()
        ff.state["a"] = 0.2
        assert ff._goodness_to_level(0.2) == "low"  # 0.2 is NOT < 0.2

    def test_boundary_04(self):
        ff = ForwardForwardLearner()
        assert ff._goodness_to_level(0.4) == "moderate"  # 0.4 is NOT < 0.4

    def test_boundary_06(self):
        ff = ForwardForwardLearner()
        assert ff._goodness_to_level(0.6) == "high"  # 0.6 is NOT < 0.6

    def test_boundary_08(self):
        ff = ForwardForwardLearner()
        assert ff._goodness_to_level(0.8) == "exceptional"  # 0.8 is NOT < 0.8

    def test_just_below_each_boundary(self):
        ff = ForwardForwardLearner()
        assert ff._goodness_to_level(0.19) == "critical"
        assert ff._goodness_to_level(0.39) == "low"
        assert ff._goodness_to_level(0.59) == "moderate"
        assert ff._goodness_to_level(0.79) == "high"

    def test_zero_goodness(self):
        ff = ForwardForwardLearner()
        assert ff._goodness_to_level(0.0) == "critical"

    def test_one_goodness(self):
        ff = ForwardForwardLearner()
        assert ff._goodness_to_level(1.0) == "exceptional"


# ─── Negative Pass Suppression ───


class TestSuppression:
    def test_suppressed_when_goodness_very_low(self):
        ff = ForwardForwardLearner()
        ff.state["a"] = 0.1  # Below THRESHOLD * 0.5 = 0.35
        result = ff.negative_pass("a", "another failure")
        assert result["suppressed"] is True

    def test_not_suppressed_when_goodness_moderate(self):
        ff = ForwardForwardLearner()
        ff.state["a"] = 0.6
        result = ff.negative_pass("a", "minor setback")
        assert result["suppressed"] is False

    def test_suppression_boundary(self):
        """Suppression triggers at THRESHOLD * 0.5 = 0.35."""
        ff = ForwardForwardLearner()
        ff.state["a"] = 0.4
        result = ff.negative_pass("a", "test")
        # After negative pass: (0.4 * 0.95) - 0.08 = 0.3
        assert result["goodness"] < 0.35
        assert result["suppressed"] is True


# ─── URL Handling ───


class TestUrlHandling:
    def test_trailing_slash_stripped(self):
        ff = ForwardForwardLearner(plato_url="http://localhost:8847/")
        assert ff.plato_url == "http://localhost:8847"

    def test_multiple_trailing_slashes(self):
        ff = ForwardForwardLearner(plato_url="http://localhost:8847///")
        assert ff.plato_url == "http://localhost:8847"

    def test_no_trailing_slash(self):
        ff = ForwardForwardLearner(plato_url="http://localhost:8847")
        assert ff.plato_url == "http://localhost:8847"

    def test_default_url(self):
        ff = ForwardForwardLearner()
        assert "8847" in ff.plato_url
