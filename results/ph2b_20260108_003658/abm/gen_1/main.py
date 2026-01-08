"""
Phase 2: ABM Multi-City Model - Initial Implementation v2
"""

import numpy as np
from typing import Dict, List
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from ph2_common_v2 import (
    BaseMultiCitySimulator,
    MultiCitySimulationState,
    create_initial_multi_city_state,
)


class ABMMultiCitySimulator(BaseMultiCitySimulator):
    """Agent-Based Migration - Multi-City Extension"""

    def initialize(self, initial_data: dict) -> MultiCitySimulationState:
        state = create_initial_multi_city_state(initial_data)
        model_params = self.config.get('model_params', {}).get('abm', {})
        state.extra_state = {
            'tokyo_productivity_premium': model_params.get('tokyo_productivity_premium', 0.20),
            'amenity_weight_yen': model_params.get('amenity_weight_yen', 50000),
        }
        return state

    # EVOLVE-BLOCK-START
    def step(self, state: MultiCitySimulationState) -> MultiCitySimulationState:
        """
        ABMベースの簡易実装（Phase1のロジックを多都市に拡張）。
        - 都市の効用（賃金・住宅費・アメニティ・混雑）を計算
        - 都市間の移住（Tokyo ⇄ 各候補都市）を緩やかに反映
        - 住宅費とGDPは人口変化に応じて更新
        """
        def copy_city(city):
            return type(city)(
                name=city.name,
                display_name=city.display_name,
                population=city.population,
                gdp=city.gdp,
                firms=city.firms,
                universities=city.universities,
                wage_monthly_yen=city.wage_monthly_yen,
                housing_cost_yen=city.housing_cost_yen,
                net_migration_flow=0.0,
                infrastructure_investment=city.infrastructure_investment,
                trade_cost_reduction=city.trade_cost_reduction,
                university_quality_boost=city.university_quality_boost,
                remote_work_ratio=city.remote_work_ratio,
                tax_incentive_rate=city.tax_incentive_rate,
                distance_from_tokyo_km=city.distance_from_tokyo_km,
                regional_characteristics=city.regional_characteristics,
                selection_score=city.selection_score,
                is_selected_as_secondary=city.is_selected_as_secondary,
                is_selected_as_tertiary=city.is_selected_as_tertiary,
            )

        model_params = self.config.get('model_params', {}).get('abm', {})
        max_monthly_change = 0.012

        tokyo = copy_city(state.tokyo)
        candidates = [copy_city(c) for c in state.candidate_cities]

        # 都市選定（安定的に上位2都市を選択）
        if 'selected_city_names' not in state.extra_state:
            scored = []
            for c in candidates:
                score = (c.population / 1e6) + (c.gdp / 1e12) + (c.universities * 0.1)
                scored.append((score, c.name, c.population, c.gdp, c.universities))
            scored.sort(reverse=True)
            selected = [name for _, name, _, _, _ in scored[:2]]
            state.extra_state['selected_city_names'] = selected
            state.extra_state['selection_rationale'] = [
                {
                    'name': name,
                    'score': score,
                    'population': pop,
                    'gdp': gdp,
                    'universities': unis,
                }
                for score, name, pop, gdp, unis in scored
            ]
        else:
            selected = state.extra_state.get('selected_city_names', [])
            if 'selection_rationale' not in state.extra_state:
                state.extra_state['selection_rationale'] = []

        for c in candidates:
            c.is_selected_as_secondary = c.name == (selected[0] if len(selected) > 0 else "")
            c.is_selected_as_tertiary = c.name == (selected[1] if len(selected) > 1 else "")

        # Utility計算
        total_firms = tokyo.firms + state.other_regions_firms + sum(c.firms for c in candidates)
        tokyo_firm_ratio = tokyo.firms / max(1, total_firms)

        base_income_tokyo = model_params.get('base_income_tokyo', 300000)
        base_income_regional = model_params.get('base_income_regional', 250000)
        tokyo_productivity_premium = model_params.get('tokyo_productivity_premium', 0.20)
        amenity_weight = model_params.get('amenity_weight_yen', 50000)
        congestion_penalty = model_params.get('congestion_penalty_yen', 30000)

        tokyo_income = base_income_tokyo * (1 + tokyo_productivity_premium * tokyo_firm_ratio)
        tokyo_congestion = min(1.0, tokyo.population / 45000000.0)
        tokyo_amenity = tokyo.universities / 10.0
        tokyo_utility = tokyo_income - tokyo.housing_cost_yen + tokyo_amenity * amenity_weight - tokyo_congestion * congestion_penalty

        city_utils = {}
        for c in candidates:
            firm_ratio = c.firms / max(1, total_firms)
            income = base_income_regional * (1 + 0.10 * firm_ratio)
            congestion = min(1.0, c.population / 10000000.0)
            amenity = c.universities / 10.0
            utility = income - c.housing_cost_yen + amenity * amenity_weight - congestion * congestion_penalty
            if c.is_selected_as_secondary or c.is_selected_as_tertiary:
                utility *= 1.02
            city_utils[c.name] = utility

        # 移住フロー計算
        migration_sensitivity = model_params.get('migration_sensitivity', 0.00001)
        consideration_rate = model_params.get('consideration_rate', 0.01)
        max_migration_share = min(model_params.get('max_migration_share', 0.01), max_monthly_change)

        # Policy boost for selected cities (remote work, tax incentives)
        policy_boost = model_params.get('policy_boost', 0.03)
        time_factor = min(1.0, (state.timestep + 1) / 60.0)  # Gradual policy effect

        tokyo_delta = 0.0
        city_deltas = {c.name: 0.0 for c in candidates}

        # Adjust utilities for policy effects on selected cities
        adjusted_utils = {}
        for c in candidates:
            base_util = city_utils[c.name]
            if c.is_selected_as_secondary or c.is_selected_as_tertiary:
                # Selected cities get additional utility from policy investments
                policy_multiplier = 1.0 + policy_boost * time_factor
                adjusted_utils[c.name] = base_util * policy_multiplier
            else:
                adjusted_utils[c.name] = base_util

        # Tokyo -> 候補都市
        positive = {name: util for name, util in adjusted_utils.items() if util > tokyo_utility}
        if positive:
            total_outflow = tokyo.population * consideration_rate
            total_outflow = min(total_outflow, tokyo.population * max_migration_share)
            weights = {name: np.exp((util - tokyo_utility) / 100000.0) for name, util in positive.items()}
            weight_sum = sum(weights.values()) or 1.0
            for name, weight in weights.items():
                flow = total_outflow * (weight / weight_sum)
                target_city = next(c for c in candidates if c.name == name)
                flow = min(flow, target_city.population * max_migration_share)
                city_deltas[name] += flow
                tokyo_delta -= flow

        # 候補都市 -> Tokyo (with dampening for selected cities)
        for c in candidates:
            util = adjusted_utils[c.name]
            if util < tokyo_utility:
                gap = tokyo_utility - util
                prob = 1 / (1 + np.exp(-migration_sensitivity * gap))
                inflow = c.population * consideration_rate * prob
                # Dampen outflow from selected cities (people more likely to stay)
                if c.is_selected_as_secondary or c.is_selected_as_tertiary:
                    inflow *= (1.0 - 0.3 * time_factor)
                inflow = min(inflow, c.population * max_migration_share)
                city_deltas[c.name] -= inflow
                tokyo_delta += inflow

        # Inter-city migration between candidates (smaller scale)
        inter_city_rate = consideration_rate * 0.3
        for i, c1 in enumerate(candidates):
            for j, c2 in enumerate(candidates):
                if i >= j:
                    continue
                util1, util2 = adjusted_utils[c1.name], adjusted_utils[c2.name]
                if abs(util1 - util2) > 10000:  # Significant utility difference
                    if util1 > util2:
                        flow = c2.population * inter_city_rate * 0.1
                        flow = min(flow, c2.population * max_migration_share * 0.5)
                        city_deltas[c1.name] += flow
                        city_deltas[c2.name] -= flow
                    else:
                        flow = c1.population * inter_city_rate * 0.1
                        flow = min(flow, c1.population * max_migration_share * 0.5)
                        city_deltas[c2.name] += flow
                        city_deltas[c1.name] -= flow

        # Policy cost (explicit)
        policy_intensity = min(1.0, (state.timestep + 1) / 120.0)
        infra_cost = 0.01 * policy_intensity
        uni_cost = 0.005 * policy_intensity
        remote_cost = 0.003 * policy_intensity
        tax_cost = 0.002 * policy_intensity
        policy_cost = infra_cost + uni_cost + remote_cost + tax_cost
        total_cost = state.total_policy_cost_trillion_yen + policy_cost

        # 更新
        tokyo.population = max(1.0, tokyo.population + tokyo_delta)
        for c in candidates:
            delta = city_deltas[c.name]
            c.population = max(1.0, c.population + delta)
            c.net_migration_flow = delta

        # 住宅費の調整
        tokyo_elasticity = model_params.get('tokyo_housing_elasticity', 0.7)
        regional_elasticity = model_params.get('regional_housing_elasticity', 0.25)
        tokyo.housing_cost_yen *= (1 + tokyo_elasticity * (tokyo_delta / max(1.0, tokyo.population)))
        for c in candidates:
            c.housing_cost_yen *= (1 + regional_elasticity * (c.net_migration_flow / max(1.0, c.population)))

        # Firms follow population (緩やかに) with policy incentives
        total_pop = tokyo.population + state.other_regions_population + sum(c.population for c in candidates)
        total_firms = tokyo.firms + state.other_regions_firms + sum(c.firms for c in candidates)
        firm_adjust = 0.02
        firm_policy_bonus = 0.015 * time_factor  # Firms more attracted to policy-supported cities

        tokyo_target_share = tokyo.population / total_pop
        tokyo_share = tokyo.firms / max(1, total_firms)
        tokyo.firms = int((tokyo_share + firm_adjust * (tokyo_target_share - tokyo_share)) * total_firms)
        remaining_firms = max(0, total_firms - tokyo.firms - state.other_regions_firms)

        # Calculate firm distribution with policy bonuses for selected cities
        candidate_pop_sum = sum(c.population for c in candidates)
        for c in candidates:
            base_share = c.population / max(1.0, candidate_pop_sum)
            if c.is_selected_as_secondary:
                base_share *= (1.0 + firm_policy_bonus * 1.5)
            elif c.is_selected_as_tertiary:
                base_share *= (1.0 + firm_policy_bonus)
            c.firms = int(remaining_firms * base_share)

        # GDP成長
        gdp_growth = model_params.get('gdp_growth_rate_annual', 0.015) / 12
        tokyo.gdp *= (1 + gdp_growth)
        for c in candidates:
            c.gdp *= (1 + gdp_growth * (1.0 + (0.01 if (c.is_selected_as_secondary or c.is_selected_as_tertiary) else 0.0)))
        other_gdp = state.other_regions_gdp * (1 + gdp_growth)

        # policy outputs (free-form)
        extra = state.extra_state.copy()
        extra['policy_outputs'] = {
            'policy_package': {
                'infrastructure_trillion': infra_cost,
                'university_trillion': uni_cost,
                'remote_work_trillion': remote_cost,
                'tax_incentive_trillion': tax_cost,
            },
            'selected_cities': selected,
            'selection_rationale': state.extra_state.get('selection_rationale', []),
        }

        new_state = MultiCitySimulationState(
            year=state.year + (state.timestep + 1) // 12,
            timestep=(state.timestep + 1) % 360,
            tokyo=tokyo,
            candidate_cities=candidates,
            other_regions_population=state.other_regions_population,
            other_regions_gdp=other_gdp,
            other_regions_firms=state.other_regions_firms,
            total_policy_cost_trillion_yen=total_cost,
            extra_state=extra,
        )
        return new_state
    # EVOLVE-BLOCK-END

    def _compute_metrics(self, states: List[MultiCitySimulationState]) -> dict:
        base_metrics = super()._compute_metrics(states)
        combined_score = (
            -base_metrics['tokyo_share_change'] * 30 +
            base_metrics['multi_polarization_index'] * 100 * 30 +
            min(base_metrics['policy_cost_benefit_ratio'] / 3.0, 1.0) * 20 +
            (base_metrics['gdp_growth_rate_annual'] / 0.02) * 100 * 20
        )
        return {**base_metrics, 'combined_score': max(0, min(100, combined_score))}


def run_experiment(initial_data: dict, config: dict, **kwargs) -> dict:
    simulator = ABMMultiCitySimulator(config)
    result = simulator.run(initial_data)
    return result.to_dict()