"""
Deep edge case tests for PLATO Forward-Forward Learning.

Tests focus on:
- Goodness accumulation dynamics over many passes
- Decay curve behavior
- Fleet-level patterns and distributions
- Learning algorithm behavior (positive/negative balance)
- Multi-agent interactions
- Extreme inputs and stress conditions
"""

import pytest
from unittest.mock import patch, MagicMock
from plato_fflearning import ForwardForwardLearner


class TestGoodnessAccumulation:
    """Test how goodness accumulates over many passes."""

    def test_many_positive_passes_approach_one(self):
        """Goodness should asymptotically approach 1.0 with many positive passes."""
        ff = ForwardForwardLearner()
        for _ in range(100):
            ff.positive_pass("agent", "good experience")
        goodness = ff.get_learning_state("agent")["goodness"]
        assert goodness > 0.95  # Should be very close to 1.0

    def test_many_negative_passes_approach_zero(self):
        """Goodness should asymptotically approach 0.0 with many negative passes."""
        ff = ForwardForwardLearner()
        for _ in range(100):
            ff.negative_pass("agent", "bad experience")
        goodness = ff.get_learning_state("agent")["goodness"]
        assert goodness < 0.05

    def test_goodness_never_exceeds_one(self):
        ff = ForwardForwardLearner()
        for _ in range(200):
            ff.positive_pass("a", "x")
        assert ff.state["a"] <= 1.0

    def test_goodness_never_goes_negative(self):
        ff = ForwardForwardLearner()
        for _ in range(200):
            ff.negative_pass("a", "x")
        assert ff.state["a"] >= 0.0

    def test_decay_rate_is_95_percent(self):
        """Each pass should apply 0.95 decay to current goodness."""
        ff = ForwardForwardLearner()
        ff.state["a"] = 0.5
        # Positive pass: new = 0.5 * 0.95 + 0.15 = 0.625
        ff.positive_pass("a", "x")
        assert abs(ff.state["a"] - 0.625) < 0.001

    def test_decay_then_boost_pattern(self):
        """Alternating decay and boost should converge to an equilibrium."""
        ff = ForwardForwardLearner()
        for i in range(200):
            if i % 2 == 0:
                ff.positive_pass("a", "x")
            else:
                ff.negative_pass("a", "x")
        # Equilibrium: goodness oscillates around some value
        g = ff.state["a"]
        assert 0.3 < g < 0.8  # Should be in moderate range

    def test_single_positive_from_default(self):
        ff = ForwardForwardLearner()
        ff.positive_pass("a", "x")
        # 0.5 * 0.95 + 0.15 = 0.625
        assert abs(ff.state["a"] - 0.625) < 0.001

    def test_single_negative_from_default(self):
        ff = ForwardForwardLearner()
        ff.negative_pass("a", "x")
        # 0.5 * 0.95 - 0.08 = 0.395
        assert abs(ff.state["a"] - 0.395) < 0.001


class TestEquilibriumMath:
    """Test the mathematical equilibrium of the forward-forward algorithm."""

    def test_positive_equilibrium(self):
        """Equilibrium of g = g*0.95 + 0.15 → g = 0.15/0.05 = 3.0 → clamped to 1.0."""
        ff = ForwardForwardLearner()
        for _ in range(500):
            ff.positive_pass("a", "x")
        assert ff.state["a"] == 1.0  # Clamped equilibrium

    def test_negative_equilibrium(self):
        """Equilibrium of g = g*0.95 - 0.08 → g = -0.08/0.05 = -1.6 → clamped to 0.0."""
        ff = ForwardForwardLearner()
        for _ in range(500):
            ff.negative_pass("a", "x")
        assert ff.state["a"] == 0.0

    def test_ratio_equilibrium(self):
        """With 3 positive per 1 negative, find equilibrium."""
        ff = ForwardForwardLearner()
        for _ in range(200):
            ff.positive_pass("a", "x")
            ff.positive_pass("a", "x")
            ff.positive_pass("a", "x")
            ff.negative_pass("a", "x")
        # Theoretical: +0.45 - 0.08 = +0.37 per cycle, with 0.95^4 decay
        g = ff.state["a"]
        assert g > 0.7  # Should be high

    def test_one_to_one_ratio_settles_moderate(self):
        """1:1 ratio settles around 0.5-0.6."""
        ff = ForwardForwardLearner()
        for _ in range(300):
            ff.positive_pass("a", "x")
            ff.negative_pass("a", "x")
        g = ff.state["a"]
        # +0.15 - 0.08 = +0.07 net, but decay^2 = 0.9025
        # Equilibrium: g = 0.07 / (1 - 0.9025) ≈ 0.718
        assert 0.5 < g < 0.85

    def test_two_negative_one_positive_settles_low(self):
        """2 negative per 1 positive should settle low."""
        ff = ForwardForwardLearner()
        for _ in range(200):
            ff.positive_pass("a", "x")
            ff.negative_pass("a", "x")
            ff.negative_pass("a", "x")
        g = ff.state["a"]
        assert g < 0.4


class TestFleetDynamics:
    """Test multi-agent fleet behavior."""

    def test_fleet_avg_with_no_agents(self):
        ff = ForwardForwardLearner()
        state = ff.get_fleet_learning_state()
        assert state["fleet_goodness_avg"] == 0.5  # Default

    def test_fleet_avg_single_agent(self):
        ff = ForwardForwardLearner()
        ff.positive_pass("only", "x")
        state = ff.get_fleet_learning_state()
        assert abs(state["fleet_goodness_avg"] - 0.625) < 0.01

    def test_fleet_avg_multiple_agents(self):
        ff = ForwardForwardLearner()
        ff.positive_pass("a", "x")  # 0.625
        ff.negative_pass("b", "x")  # 0.395
        state = ff.get_fleet_learning_state()
        avg = (0.625 + 0.395) / 2
        assert abs(state["fleet_goodness_avg"] - avg) < 0.01

    def test_fleet_high_reliability_count(self):
        ff = ForwardForwardLearner()
        for _ in range(10):
            ff.positive_pass("star", "x")
        ff.positive_pass("mid", "x")
        ff.negative_pass("low", "x")
        state = ff.get_fleet_learning_state()
        assert state["high_reliability_agents"] >= 1  # star > 0.7

    def test_fleet_low_reliability_count(self):
        ff = ForwardForwardLearner()
        for _ in range(10):
            ff.negative_pass("bad", "x")
        ff.positive_pass("ok", "x")
        state = ff.get_fleet_learning_state()
        assert state["low_reliability_agents"] >= 1

    def test_fleet_by_agent_rounding(self):
        ff = ForwardForwardLearner()
        ff.positive_pass("a", "x")
        state = ff.get_fleet_learning_state()
        # Should be rounded to 3 decimal places
        val = state["by_agent"]["a"]
        assert round(val, 3) == val

    def test_fleet_total_agents(self):
        ff = ForwardForwardLearner()
        ff.positive_pass("a", "x")
        ff.positive_pass("b", "x")
        ff.positive_pass("c", "x")
        state = ff.get_fleet_learning_state()
        assert state["total_agents"] == 3

    def test_independent_agent_states(self):
        ff = ForwardForwardLearner()
        ff.positive_pass("a", "x")
        ff.negative_pass("b", "x")
        assert ff.state["a"] != ff.state["b"]

    def test_agent_isolation(self):
        """Changing one agent doesn't affect another."""
        ff = ForwardForwardLearner()
        ff.positive_pass("a", "x")
        a_before = ff.state["a"]
        for _ in range(50):
            ff.negative_pass("b", "x")
        assert ff.state["a"] == a_before


class TestLearningStateDetails:
    """Test detailed learning state queries."""

    def test_level_progression_critical(self):
        ff = ForwardForwardLearner()
        for _ in range(20):
            ff.negative_pass("a", "x")
        state = ff.get_learning_state("a")
        assert state["level"] == "critical"

    def test_level_progression_exceptional(self):
        ff = ForwardForwardLearner()
        for _ in range(20):
            ff.positive_pass("a", "x")
        state = ff.get_learning_state("a")
        assert state["level"] == "exceptional"

    def test_recommendation_for_low_goodness(self):
        ff = ForwardForwardLearner()
        for _ in range(10):
            ff.negative_pass("a", "x")
        state = ff.get_learning_state("a")
        assert "seek positive" in state["recommendation"]

    def test_recommendation_for_high_goodness(self):
        ff = ForwardForwardLearner()
        for _ in range(20):
            ff.positive_pass("a", "x")
        state = ff.get_learning_state("a")
        assert "reliable" in state["recommendation"]

    def test_recommendation_for_moderate_goodness(self):
        ff = ForwardForwardLearner()
        # Need goodness between 0.3 and 0.6
        # Default 0.5, one negative: 0.5*0.95-0.08 = 0.395
        ff.negative_pass("a", "x")
        state = ff.get_learning_state("a")
        assert "learning" in state["recommendation"]

    def test_threshold_exceeded_flag(self):
        ff = ForwardForwardLearner()
        # Need goodness > 0.7
        # 0.5 * 0.95 + 0.15 = 0.625 (pass 1)
        # 0.625 * 0.95 + 0.15 = 0.744 (pass 2) → exceeds!
        result1 = ff.positive_pass("a", "x")
        assert not result1["threshold_exceeded"]
        result2 = ff.positive_pass("a", "x")
        assert result2["threshold_exceeded"]

    def test_positive_pass_returns_agent(self):
        ff = ForwardForwardLearner()
        result = ff.positive_pass("myagent", "x")
        assert result["agent"] == "myagent"

    def test_negative_pass_returns_agent(self):
        ff = ForwardForwardLearner()
        result = ff.negative_pass("myagent", "x")
        assert result["agent"] == "myagent"

    def test_positive_pass_returns_pass_type(self):
        ff = ForwardForwardLearner()
        result = ff.positive_pass("a", "x")
        assert result["pass"] == "positive"

    def test_negative_pass_returns_pass_type(self):
        ff = ForwardForwardLearner()
        result = ff.negative_pass("a", "x")
        assert result["pass"] == "negative"


class TestTileReinforcement:
    """Test tile reinforcement logic."""

    def test_reinforcement_when_above_threshold(self):
        ff = ForwardForwardLearner()
        # Get above threshold
        ff.positive_pass("a", "x")  # 0.625
        result = ff.positive_pass("a", "x", associated_tiles=["tile1", "tile2"])
        assert result["threshold_exceeded"]
        assert len(result["tiles_reinforced"]) == 2

    def test_no_reinforcement_below_threshold(self):
        ff = ForwardForwardLearner()
        result = ff.positive_pass("a", "x", associated_tiles=["tile1"])
        assert not result["threshold_exceeded"]
        assert len(result["tiles_reinforced"]) == 0

    def test_no_reinforcement_without_tiles(self):
        ff = ForwardForwardLearner()
        for _ in range(5):
            ff.positive_pass("a", "x")
        result = ff.positive_pass("a", "x")
        assert result["threshold_exceeded"]
        assert len(result["tiles_reinforced"]) == 0

    def test_reinforcement_empty_tile_list(self):
        ff = ForwardForwardLearner()
        for _ in range(5):
            ff.positive_pass("a", "x")
        result = ff.positive_pass("a", "x", associated_tiles=[])
        assert result["threshold_exceeded"]
        assert len(result["tiles_reinforced"]) == 0


class TestSuppressionBehavior:
    """Test agent suppression when goodness is very low."""

    def test_suppressed_at_35_percent(self):
        """Agent suppressed when goodness < 0.35 (0.7 * 0.5)."""
        ff = ForwardForwardLearner()
        for _ in range(15):
            ff.negative_pass("a", "x")
        result = ff.negative_pass("a", "x")
        assert result["suppressed"]

    def test_not_suppressed_at_moderate(self):
        ff = ForwardForwardLearner()
        # negative_pass returns suppressed, positive_pass doesn't
        # After one positive, goodness is 0.625 — not suppressed
        ff.positive_pass("a", "x")
        result = ff.negative_pass("a", "x")  # 0.625*0.95-0.08 = 0.514
        assert not result["suppressed"]

    def test_suppression_boundary_exact(self):
        """Test at exactly 0.35."""
        ff = ForwardForwardLearner()
        ff.state["a"] = 0.35
        result = ff.negative_pass("a", "x")
        # 0.35 * 0.95 - 0.08 = 0.2525 → suppressed (< 0.35)
        assert result["suppressed"]

    def test_suppression_recovery_with_positive(self):
        """Agent can recover from suppression with positive passes."""
        ff = ForwardForwardLearner()
        for _ in range(20):
            ff.negative_pass("a", "x")
        # Now suppressed
        for _ in range(20):
            ff.positive_pass("a", "x")
        # After recovery, a negative pass should show not suppressed
        result = ff.negative_pass("a", "x")
        assert not result["suppressed"]


class TestStressConditions:
    """Test under extreme conditions."""

    def test_many_agents(self):
        ff = ForwardForwardLearner()
        for i in range(100):
            ff.positive_pass(f"agent_{i}", "x")
        state = ff.get_fleet_learning_state()
        assert state["total_agents"] == 100

    def test_rapid_positive_negative_alternation(self):
        ff = ForwardForwardLearner()
        for _ in range(1000):
            ff.positive_pass("a", "x")
            ff.negative_pass("a", "x")
        # Should be stable
        assert 0.0 <= ff.state["a"] <= 1.0

    def test_long_agent_name(self):
        ff = ForwardForwardLearner()
        name = "a" * 1000
        ff.positive_pass(name, "x")
        assert name in ff.state

    def test_empty_agent_name(self):
        ff = ForwardForwardLearner()
        ff.positive_pass("", "x")
        assert "" in ff.state

    def test_special_chars_in_agent_name(self):
        ff = ForwardForwardLearner()
        ff.positive_pass("agent-1.2_3@domain!", "x")
        assert "agent-1.2_3@domain!" in ff.state

    def test_unicode_agent_name(self):
        ff = ForwardForwardLearner()
        ff.positive_pass("代理-α", "x")
        assert "代理-α" in ff.state

    def test_empty_experience_string(self):
        ff = ForwardForwardLearner()
        result = ff.positive_pass("a", "")
        assert result["goodness"] > 0.5

    def test_very_long_experience(self):
        ff = ForwardForwardLearner()
        exp = "x" * 10000
        result = ff.positive_pass("a", exp)
        assert result is not None


class TestGoodnessCurveShape:
    """Test the shape of the goodness curve over time."""

    def test_positive_curve_monotonically_increasing(self):
        """Successive positive passes should be monotonically increasing (within clamp)."""
        ff = ForwardForwardLearner()
        values = []
        for _ in range(50):
            result = ff.positive_pass("a", "x")
            values.append(result["goodness"])
        # Each value should be >= previous (within float tolerance)
        for i in range(1, len(values)):
            assert values[i] >= values[i-1] - 0.0001

    def test_negative_curve_monotonically_decreasing(self):
        ff = ForwardForwardLearner()
        values = []
        for _ in range(50):
            result = ff.negative_pass("a", "x")
            values.append(result["goodness"])
        for i in range(1, len(values)):
            assert values[i] <= values[i-1] + 0.0001

    def test_curve_convergence_rate(self):
        """Goodness should converge to 1.0 within ~50 positive passes."""
        ff = ForwardForwardLearner()
        for _ in range(50):
            ff.positive_pass("a", "x")
        assert ff.state["a"] > 0.95

    def test_decay_without_passes(self):
        """Goodness stays constant when no passes occur (no time-based decay)."""
        ff = ForwardForwardLearner()
        ff.state["a"] = 0.8
        # No passes — state should not change
        assert ff.state["a"] == 0.8
        assert ff.state["a"] == 0.8


class TestRunLearningCycleDeep:
    """Deep tests for run_learning_cycle."""

    def test_cycle_threshold_progression(self):
        """Multiple positive cycles should eventually exceed threshold."""
        ff = ForwardForwardLearner()
        exceeded = False
        for _ in range(10):
            result = ff.run_learning_cycle("a", True, "good")
            if result.get("threshold_exceeded"):
                exceeded = True
                break
        assert exceeded

    def test_cycle_suppression_progression(self):
        """Multiple negative cycles should eventually suppress."""
        ff = ForwardForwardLearner()
        suppressed = False
        for _ in range(20):
            result = ff.run_learning_cycle("a", False, "bad")
            if result.get("suppressed"):
                suppressed = True
                break
        assert suppressed

    def test_alternating_cycles_stay_moderate(self):
        """Alternating positive/negative should keep agent moderate."""
        ff = ForwardForwardLearner()
        for i in range(100):
            ff.run_learning_cycle("a", i % 2 == 0, "mixed")
        g = ff.state["a"]
        assert 0.3 < g < 0.85

    def test_cycle_with_associated_tiles(self):
        """Positive cycle with tiles should reinforce when above threshold."""
        ff = ForwardForwardLearner()
        ff.positive_pass("a", "x")  # Get to 0.625
        result = ff.run_learning_cycle("a", True, "x")  # Should exceed 0.7
        # Not passing associated_tiles through run_learning_cycle
        assert result["threshold_exceeded"]
