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
        congestion_penalty = model_params.get('congestion_penalty_yen', 40000)  # Increased congestion penalty

        # Remote work reduces Tokyo's effective advantage over time
        remote_work_effect = min(0.3, state.timestep * 0.001)  # Grows over time
        effective_tokyo_premium = tokyo_productivity_premium * (1 - remote_work_effect * 0.5)

        tokyo_income = base_income_tokyo * (1 + effective_tokyo_premium * tokyo_firm_ratio)
        tokyo_congestion = min(1.2, tokyo.population / 40000000.0)  # Higher congestion sensitivity
        tokyo_amenity = tokyo.universities / 10.0
        tokyo_utility = tokyo_income - tokyo.housing_cost_yen + tokyo_amenity * amenity_weight - tokyo_congestion * congestion_penalty

        city_utils = {}
        for c in candidates:
            firm_ratio = c.firms / max(1, total_firms)
            # Regional cities benefit more from firm presence
            income = base_income_regional * (1 + 0.15 * firm_ratio)
            congestion = min(1.0, c.population / 12000000.0)  # Lower congestion in regional cities
            amenity = c.universities / 10.0
            utility = income - c.housing_cost_yen + amenity * amenity_weight - congestion * congestion_penalty

            # Stronger policy boost for selected cities
            if c.is_selected_as_secondary:
                utility *= 1.10  # 10% boost for primary selected city
                utility += 20000  # Additional fixed amenity bonus
            elif c.is_selected_as_tertiary:
                utility *= 1.07  # 7% boost for secondary selected city
                utility += 15000
            city_utils[c.name] = utility

        # 移住フロー計算 - Enhanced migration dynamics
        migration_sensitivity = model_params.get('migration_sensitivity', 0.00002)
        consideration_rate = model_params.get('consideration_rate', 0.015)  # More people consider moving
        max_migration_share = min(model_params.get('max_migration_share', 0.015), max_monthly_change)

        tokyo_delta = 0.0
        city_deltas = {c.name: 0.0 for c in candidates}

        # Policy-driven push factor from Tokyo (increases over time with policy)
        policy_push_factor = min(0.5, state.timestep * 0.002)  # Grows as policies take effect

        # Tokyo -> 候補都市 (enhanced with policy push)
        positive = {name: util for name, util in city_utils.items() if util > tokyo_utility * 0.95}  # Lower threshold
        if positive:
            base_outflow = tokyo.population * consideration_rate * (1 + policy_push_factor)
            total_outflow = min(base_outflow, tokyo.population * max_migration_share)
            weights = {name: np.exp((util - tokyo_utility) / 80000.0) for name, util in positive.items()}
            weight_sum = sum(weights.values()) or 1.0
            for name, weight in weights.items():
                flow = total_outflow * (weight / weight_sum)
                target_city = next(c for c in candidates if c.name == name)
                # Selected cities can absorb more migrants
                city_max = max_migration_share * (1.3 if target_city.is_selected_as_secondary or target_city.is_selected_as_tertiary else 1.0)
                flow = min(flow, target_city.population * city_max)
                city_deltas[name] += flow
                tokyo_delta -= flow

        # 候補都市 -> Tokyo (reduced reverse migration for selected cities)
        for c in candidates:
            util = city_utils[c.name]
            if util < tokyo_utility:
                gap = tokyo_utility - util
                prob = 1 / (1 + np.exp(-migration_sensitivity * gap))
                # Selected cities have stickier populations
                if c.is_selected_as_secondary or c.is_selected_as_tertiary:
                    prob *= 0.6  # 40% reduction in outflow
                inflow = c.population * consideration_rate * prob
                inflow = min(inflow, c.population * max_migration_share)
                city_deltas[c.name] -= inflow
                tokyo_delta += inflow

        # Policy cost (explicit) - More efficient spending
        policy_intensity = min(1.0, (state.timestep + 1) / 180.0)  # Slower ramp-up, more efficient
        infra_cost = 0.006 * policy_intensity  # Reduced but targeted
        uni_cost = 0.003 * policy_intensity
        remote_cost = 0.002 * policy_intensity
        tax_cost = 0.001 * policy_intensity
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

        # Firms follow population AND policy incentives
        total_pop = tokyo.population + state.other_regions_population + sum(c.population for c in candidates)
        total_firms = tokyo.firms + state.other_regions_firms + sum(c.firms for c in candidates)
        firm_adjust = 0.03  # Faster adjustment

        # Tokyo firms influenced by population share AND policy push
        tokyo_target_share = (tokyo.population / total_pop) * (1 - policy_push_factor * 0.3)
        tokyo_share = tokyo.firms / max(1, total_firms)
        new_tokyo_share = tokyo_share + firm_adjust * (tokyo_target_share - tokyo_share)
        tokyo.firms = int(new_tokyo_share * total_firms)

        remaining_firms = max(0, total_firms - tokyo.firms - state.other_regions_firms)

        # Distribute remaining firms with bonus for selected cities
        candidate_weights = {}
        for c in candidates:
            weight = c.population
            if c.is_selected_as_secondary:
                weight *= 1.4  # 40% bonus attraction for firms
            elif c.is_selected_as_tertiary:
                weight *= 1.25  # 25% bonus
            candidate_weights[c.name] = weight
        total_weight = sum(candidate_weights.values()) or 1.0

        for c in candidates:
            c.firms = int(remaining_firms * (candidate_weights[c.name] / total_weight))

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