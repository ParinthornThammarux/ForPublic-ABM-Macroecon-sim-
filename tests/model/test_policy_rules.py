"""policy/: ชื่อกฎนโยบายที่ config รับ, intervention และไฟล์ scenario (Plan.md §5.4, §5.11)

สมการของกฎ (Taylor, fiscal rule, bail-out/bail-in), ตลาด bill และการจ้างข้าราชการอยู่ที่ Julia
(`src/julia/ABMEngine/test/rules_tests.jl`) ตั้งแต่ M7 ชื่อกฎที่ `config.py` รับต้องตรงกับที่ Julia รองรับ
(`test_engine_contract.py`)
"""

from pathlib import Path

import pytest
from pydantic import ValidationError

from abm.config import (
    FISCAL_RULES,
    MONETARY_RULES,
    RESOLUTION_RULES,
    BanksConfig,
    CentralBankConfig,
    GovernmentConfig,
    ModelConfig,
    load_config,
)
from abm.policy.interventions import (
    active_interventions,
    effective_config,
    effective_parameters,
    set_parameter,
)


class TestRuleNames:
    def test_the_plans_rules_are_the_names_the_config_accepts(self) -> None:
        assert set(MONETARY_RULES) == {"fixed", "taylor"}
        assert set(FISCAL_RULES) == {"none", "debt_target", "deficit_cap"}
        assert set(RESOLUTION_RULES) == {"bail_out", "bail_in"}

    @pytest.mark.parametrize(
        ("section", "field"),
        [
            (CentralBankConfig, "rule"),
            (GovernmentConfig, "fiscal_rule"),
            (BanksConfig, "resolution"),
        ],
    )
    def test_the_config_rejects_a_rule_that_is_not_registered(
        self, section: type, field: str
    ) -> None:
        with pytest.raises(ValidationError, match="registry"):
            section(**{field: "no_such_rule"})


# --------------------------------------------------------------------------------------
# interventions


def scenario(*items: dict, **sections: dict) -> ModelConfig:
    return ModelConfig.model_validate(
        {
            "population": {"n_households": 400, "n_cfirms": 20, "n_banks": 5},
            "simulation": {"periods": 40, "burn_in": 5},
            "interventions": list(items),
            **sections,
        }
    )


class TestInterventions:
    def test_a_parameter_can_be_set_to_a_new_value_without_changing_the_original(self) -> None:
        base = scenario()
        changed = set_parameter(base, "government.income_tax_rate", 0.1)
        assert changed.government.income_tax_rate == 0.1
        assert base.government.income_tax_rate == 0.2

    @pytest.mark.parametrize(
        ("path", "match"),
        [
            ("population.n_households", "แก้กลาง run"),
            ("simulation.periods", "แก้กลาง run"),
            ("initial.unemployment_rate", "แก้กลาง run"),
            ("government.no_such_field", "ไม่มี parameter"),
            ("income_tax_rate", "section.field"),
            ("government.income_tax_rate.x", "section.field"),
        ],
    )
    def test_structural_or_unknown_parameters_are_rejected(self, path: str, match: str) -> None:
        with pytest.raises(ValueError, match=match):
            set_parameter(scenario(), path, 0.1)

    def test_a_value_outside_the_parameters_bounds_is_rejected(self) -> None:
        with pytest.raises(ValueError, match="income_tax_rate"):
            set_parameter(scenario(), "government.income_tax_rate", 1.5)

    def test_an_intervention_that_can_never_be_applied_is_rejected_when_the_config_loads(
        self,
    ) -> None:
        with pytest.raises(ValidationError, match="แก้กลาง run"):
            scenario({"parameter": "population.n_banks", "start": 5, "value": 3})

    def test_cross_field_rules_hold_during_an_intervention(self) -> None:
        # CR̄ ต้องไม่เกิน CR* (0.12) จึงตั้งขั้นต่ำเป็น 0.2 โดยไม่ขยับเป้าไม่ได้
        with pytest.raises(ValidationError, match="capital_ratio"):
            scenario({"parameter": "banks.capital_ratio_min", "start": 5, "value": 0.2})

    def test_two_parameters_that_must_change_together_are_accepted_in_a_valid_order(self) -> None:
        config = scenario(
            {"parameter": "banks.capital_ratio_target", "start": 5, "value": 0.3},
            {"parameter": "banks.capital_ratio_min", "start": 5, "value": 0.2},
        )
        both = effective_config(config, active_interventions(config.interventions, 5))
        assert (both.banks.capital_ratio_target, both.banks.capital_ratio_min) == (0.3, 0.2)

    def test_a_pair_that_is_valid_together_but_not_in_the_first_step_is_rejected(self) -> None:
        with pytest.raises(ValidationError, match="capital_ratio"):
            scenario(
                {"parameter": "banks.capital_ratio_min", "start": 5, "value": 0.2},
                {"parameter": "banks.capital_ratio_target", "start": 5, "value": 0.3},
            )

    def test_end_must_come_after_start(self) -> None:
        with pytest.raises(ValidationError, match="end"):
            scenario(
                {"parameter": "government.income_tax_rate", "start": 9, "end": 9, "value": 0.1}
            )

    def test_a_permanent_intervention_applies_from_its_start_onward(self) -> None:
        items = scenario({"parameter": "government.income_tax_rate", "start": 7, "value": 0.1})
        windows = [active_interventions(items.interventions, t) for t in (0, 6, 7, 8, 500)]
        assert windows == [(), (), (0,), (0,), (0,)]

    def test_a_temporary_intervention_reverts_at_its_end(self) -> None:
        items = scenario(
            {"parameter": "government.income_tax_rate", "start": 7, "end": 10, "value": 0.1}
        )
        windows = [active_interventions(items.interventions, t) for t in (6, 7, 9, 10, 11)]
        assert windows == [(), (0,), (0,), (), ()]
        base_rate = items.government.income_tax_rate
        assert effective_config(items, ()).government.income_tax_rate == base_rate

    def test_when_two_interventions_set_the_same_parameter_the_later_one_wins(self) -> None:
        config = scenario(
            {"parameter": "government.income_tax_rate", "start": 5, "value": 0.1},
            {"parameter": "government.income_tax_rate", "start": 8, "value": 0.3},
        )
        both = effective_config(config, active_interventions(config.interventions, 8))
        assert both.government.income_tax_rate == 0.3
        first = effective_config(config, active_interventions(config.interventions, 6))
        assert first.government.income_tax_rate == 0.1

    def test_the_interventions_themselves_survive_inside_the_effective_config(self) -> None:
        config = scenario({"parameter": "government.income_tax_rate", "start": 5, "value": 0.1})
        effective = effective_config(config, (0,))
        assert effective.interventions == config.interventions

    def test_the_fast_effective_parameters_give_the_same_values_as_the_effective_config(
        self,
    ) -> None:
        config = scenario(
            {"parameter": "government.income_tax_rate", "start": 5, "value": 0.1},
            {"parameter": "government.income_tax_rate", "start": 8, "value": 0.3},
            {"parameter": "banks.capital_ratio_target", "start": 8, "value": 0.3},
            {"parameter": "banks.capital_ratio_min", "start": 8, "value": 0.2},
        )
        for period in (0, 6, 8, 20):
            active = active_interventions(config.interventions, period)
            full = effective_config(config, active)
            fast = effective_parameters(config, active)
            assert fast.interventions == []
            assert fast.model_dump(exclude={"interventions"}) == full.model_dump(
                exclude={"interventions"}
            )


# --------------------------------------------------------------------------------------
# config files


class TestScenarioFiles:
    def test_extends_takes_everything_from_the_parent_and_overrides_only_what_differs(
        self, tmp_path: Path
    ) -> None:
        (tmp_path / "parent.toml").write_text(
            "[population]\nn_households = 500\nn_cfirms = 20\n\n"
            "[government]\nprofit_tax_rate = 0.3\n"
        )
        (tmp_path / "child.toml").write_text(
            'extends = "parent.toml"\n\n[government]\nincome_tax_rate = 0.1\n'
        )
        config = load_config(tmp_path / "child.toml")
        assert config.population.n_households == 500
        assert config.government.profit_tax_rate == 0.3  # ตารางเดียวกันถูกรวม ไม่ถูกแทนทั้งก้อน
        assert config.government.income_tax_rate == 0.1

    def test_extends_can_be_chained_and_a_loop_is_detected(self, tmp_path: Path) -> None:
        (tmp_path / "a.toml").write_text('extends = "b.toml"\n')
        (tmp_path / "b.toml").write_text('extends = "a.toml"\n')
        with pytest.raises(ValueError, match="extends"):
            load_config(tmp_path / "a.toml")

    def test_interventions_in_a_scenario_file_are_loaded_as_a_list(self, tmp_path: Path) -> None:
        (tmp_path / "base.toml").write_text("[population]\nn_households = 500\nn_cfirms = 20\n")
        (tmp_path / "s.toml").write_text(
            'extends = "base.toml"\n\n[[interventions]]\n'
            'parameter = "central_bank.policy_rate_annual"\nstart = 100\nvalue = 0.05\n'
        )
        config = load_config(tmp_path / "s.toml")
        assert [(i.parameter, i.start, i.value) for i in config.interventions] == [
            ("central_bank.policy_rate_annual", 100, 0.05)
        ]
