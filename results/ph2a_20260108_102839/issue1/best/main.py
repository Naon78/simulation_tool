"""
Phase 2: Issue1 Multi-City Model - Initial Implementation v2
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


class Issue1MultiCitySimulator(BaseMultiCitySimulator):
    """構造的要因モデル - Multi-City Extension"""

    def initialize(self, initial_data: dict) -> MultiCitySimulationState:
        state = create_initial_multi_city_state(initial_data)
        model_params = self.config.get('model_params', {}).get('issue1', {})
        state.extra_state = {
            'hq_premium_max': model_params.get('hq_premium_max', 0.10),
            'uni_attract_scale': model_params.get('uni_attract_scale', 0.003),
        }
        return state

    # EVOLVE-BLOCK-START
    def step(self, state: MultiCitySimulationState) -> MultiCitySimulationState:
        """
        Issue1ベースの簡易実装（Phase1のロジックを多都市に拡張）。
        - 本社集中/大学質/人的資本の優位を生産性に反映
        - 2都市を選定して政策効果を付与
        - 移住フローは緩やかに反映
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

        model_params = self.config.get('model_params', {}).get('issue1', {})
        max_monthly_change = 0.018

        tokyo = copy_city(state.tokyo)
        candidates = [copy_city(c) for c in state.candidate_cities]

        # Enhanced city selection with distance and industrial capacity
        if 'selected_city_names' not in state.extra_state:
            scored = []
            for c in candidates:
                base_score = (c.population / 1e6) * 2.0 + (c.gdp / 1e12) * 1.5
                firm_score = (c.firms / 1000) * 0.4
                uni_score = c.universities * 0.3
                dist = c.distance_from_tokyo_km
                if 250 <= dist <= 600:
                    dist_mult = 1.4
                elif dist < 250:
                    dist_mult = 0.9
                else:
                    dist_mult = max(0.4, 1.0 - (dist - 600) / 2000)
                total_score = (base_score + firm_score + uni_score) * dist_mult
                scored.append((total_score, c.name, c.population, c.gdp, c.universities))
            scored.sort(reverse=True)
            selected = [name for _, name, _, _, _ in scored[:2]]
            state.extra_state['selected_city_names'] = selected
            state.extra_state['selection_rationale'] = [
                {'name': name, 'score': score, 'population': pop, 'gdp': gdp, 'universities': unis}
                for score, name, pop, gdp, unis in scored
            ]
        else:
            selected = state.extra_state.get('selected_city_names', [])
            if 'selection_rationale' not in state.extra_state:
                state.extra_state['selection_rationale'] = []

        for c in candidates:
            c.is_selected_as_secondary = c.name == (selected[0] if len(selected) > 0 else "")
            c.is_selected_as_tertiary = c.name == (selected[1] if len(selected) > 1 else "")

        # Enhanced parameters for stronger decentralization
        hq_premium_max = model_params.get('hq_premium_max', 0.12)
        hc_premium_scale = model_params.get('human_capital_premium_scale', 0.25)
        base_wage = model_params.get('base_wage_yen', 250000)
        uni_attract_scale = model_params.get('uni_attract_scale', 0.006)
        wage_attract_scale = model_params.get('wage_attract_scale', 0.003)
        wage_gap_norm = model_params.get('wage_gap_normalization', 800000)
        max_migration_share = min(model_params.get('max_migration_share', 0.015), max_monthly_change)
        firm_adjustment_rate = model_params.get('firm_adjustment_rate', 0.08)

        # Remote work policy effect (grows over time)
        policy_phase = min(1.0, (state.timestep + 1) / 180.0)
        remote_work_effect = 0.3 * policy_phase

        # 都市別の人的資本・大学質（初期化）
        if 'city_human_capital' not in state.extra_state:
            state.extra_state['city_human_capital'] = {}
        if 'city_university_quality' not in state.extra_state:
            state.extra_state['city_university_quality'] = {}

        city_hc = state.extra_state['city_human_capital']
        city_uni = state.extra_state['city_university_quality']

        tokyo_hc = city_hc.get('tokyo', model_params.get('tokyo_human_capital', 1.0))
        tokyo_uni = city_uni.get('tokyo', model_params.get('tokyo_university_quality', 0.85))

        for c in candidates:
            city_hc.setdefault(c.name, model_params.get('regional_human_capital', 0.75))
            city_uni.setdefault(c.name, model_params.get('regional_university_quality', 0.50))

        # 生産性・賃金
        total_pop = tokyo.population + state.other_regions_population + sum(c.population for c in candidates)
        tokyo_pop_share = tokyo.population / max(1.0, total_pop)
        tokyo_hq_ratio = model_params.get('hq_base', 0.50) + model_params.get('hq_pop_share_scale', 0.30) * tokyo_pop_share
        tokyo_productivity = 1.0 + hq_premium_max * tokyo_hq_ratio + hc_premium_scale * (tokyo_hc - 0.75)
        tokyo_wage = base_wage * tokyo_productivity

        city_productivity = {}
        city_wage = {}
        for c in candidates:
            hq_ratio_city = (1.0 - tokyo_hq_ratio) * (c.population / max(1.0, total_pop - tokyo.population))
            prod = 1.0 + hq_premium_max * hq_ratio_city + hc_premium_scale * (city_hc[c.name] - 0.75)
            # Tiered policy boost for selected cities
            if c.is_selected_as_secondary:
                prod *= (1.04 + 0.02 * policy_phase)
                city_uni[c.name] = min(1.0, city_uni[c.name] + 0.004)
                city_hc[c.name] = min(1.3, city_hc[c.name] + 0.002)
            elif c.is_selected_as_tertiary:
                prod *= (1.025 + 0.015 * policy_phase)
                city_uni[c.name] = min(1.0, city_uni[c.name] + 0.003)
                city_hc[c.name] = min(1.25, city_hc[c.name] + 0.0015)
            city_productivity[c.name] = prod
            city_wage[c.name] = base_wage * prod

        # Migration flows with remote work and cost-of-living factors
        tokyo_delta = 0.0
        city_deltas = {c.name: 0.0 for c in candidates}
        tokyo_housing_push = 0.0008 * policy_phase  # High Tokyo housing costs push people out

        for c in candidates:
            uni_attract = (city_uni[c.name] - tokyo_uni) * uni_attract_scale
            wage_gap = (city_wage[c.name] - tokyo_wage)
            wage_attract = (wage_gap / wage_gap_norm) * wage_attract_scale

            # Remote work reduces need for Tokyo co-location
            remote_pull = remote_work_effect * 0.003 if (c.is_selected_as_secondary or c.is_selected_as_tertiary) else remote_work_effect * 0.001

            # Selected cities get infrastructure bonus reducing effective distance
            if c.is_selected_as_secondary:
                infra_bonus = 0.002 * policy_phase
            elif c.is_selected_as_tertiary:
                infra_bonus = 0.0015 * policy_phase
            else:
                infra_bonus = 0.0

            total_attract = uni_attract + wage_attract + remote_pull + infra_bonus + tokyo_housing_push

            flow = tokyo.population * total_attract
            max_flow = min(tokyo.population * max_migration_share, c.population * max_migration_share * 1.5)
            flow = np.clip(flow, -max_flow, max_flow)
            city_deltas[c.name] += flow
            tokyo_delta -= flow

        tokyo.population = max(1.0, tokyo.population + tokyo_delta)
        for c in candidates:
            delta = city_deltas[c.name]
            c.population = max(1.0, c.population + delta)
            c.net_migration_flow = delta

        # Policy cost with remote work investment
        policy_intensity = min(1.0, (state.timestep + 1) / 120.0)
        infra_cost = 0.007 * policy_intensity
        uni_cost = 0.005 * policy_intensity
        tax_cost = 0.003 * policy_intensity
        remote_cost = 0.003 * policy_intensity
        policy_cost = infra_cost + uni_cost + tax_cost + remote_cost
        total_cost = state.total_policy_cost_trillion_yen + policy_cost

        # Firms adjust to HQ ratios
        total_firms = tokyo.firms + state.other_regions_firms + sum(c.firms for c in candidates)
        tokyo_firm_share = tokyo.firms / max(1, total_firms)
        tokyo_firm_share_target = tokyo_hq_ratio
        tokyo_firms_new = int((tokyo_firm_share + firm_adjustment_rate * (tokyo_firm_share_target - tokyo_firm_share)) * total_firms)
        tokyo.firms = max(1, tokyo_firms_new)
        remaining_firms = max(0, total_firms - tokyo.firms - state.other_regions_firms)
        for c in candidates:
            c.firms = int(remaining_firms * (c.population / max(1.0, total_pop)))

        # GDP growth with spillover effects for selected cities
        gdp_growth = model_params.get('gdp_growth_rate_annual', 0.018) / 12
        tokyo.gdp *= (1 + gdp_growth * tokyo_productivity * 0.95)
        for c in candidates:
            spillover = 1.0
            if c.is_selected_as_secondary:
                spillover = 1.08
            elif c.is_selected_as_tertiary:
                spillover = 1.05
            c.gdp *= (1 + gdp_growth * city_productivity[c.name] * spillover)
        other_gdp = state.other_regions_gdp * (1 + gdp_growth)

        # policy outputs (free-form)
        extra = state.extra_state.copy()
        extra['policy_outputs'] = {
            'policy_package': {
                'infrastructure_trillion': infra_cost,
                'university_trillion': uni_cost,
                'tax_incentive_trillion': tax_cost,
                'remote_work_trillion': remote_cost,
            },
            'selected_cities': selected,
            'selection_rationale': state.extra_state.get('selection_rationale', []),
            'remote_work_adoption': remote_work_effect,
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
    simulator = Issue1MultiCitySimulator(config)
    result = simulator.run(initial_data)
    return result.to_dict()