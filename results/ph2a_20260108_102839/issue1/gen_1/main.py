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
        max_monthly_change = 0.018  # Increased for stronger redistribution

        tokyo = copy_city(state.tokyo)
        candidates = [copy_city(c) for c in state.candidate_cities]

        # Enhanced city selection with strategic criteria
        if 'selected_city_names' not in state.extra_state:
            scored = []
            for c in candidates:
                # Base score: population and economic scale
                base_score = (c.population / 1e6) * 0.9 + (c.gdp / 1e12) * 1.5
                # University infrastructure bonus
                uni_score = c.universities * 0.25
                # Distance optimization: prefer 300-800km range (good connectivity)
                dist = c.distance_from_tokyo_km
                if 300 <= dist <= 800:
                    dist_score = 1.5
                elif 200 <= dist < 300 or 800 < dist <= 1200:
                    dist_score = 1.0
                else:
                    dist_score = 0.6
                total_score = base_score + uni_score + dist_score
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

        # Core parameters - tuned for stronger effects
        hq_premium_max = model_params.get('hq_premium_max', 0.12)
        hc_premium_scale = model_params.get('human_capital_premium_scale', 0.25)
        base_wage = model_params.get('base_wage_yen', 250000)
        uni_attract_scale = model_params.get('uni_attract_scale', 0.008)  # Increased
        wage_attract_scale = model_params.get('wage_attract_scale', 0.003)  # Increased
        housing_attract_scale = 0.004  # New: housing cost differential effect
        wage_gap_norm = model_params.get('wage_gap_normalization', 800000)
        max_migration_share = min(model_params.get('max_migration_share', 0.015), max_monthly_change)
        firm_adjustment_rate = model_params.get('firm_adjustment_rate', 0.08)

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
            # Differentiated policy boost for selected cities
            if c.is_selected_as_secondary:
                prod *= 1.08  # Stronger boost for 2nd city
                city_uni[c.name] = min(1.0, city_uni[c.name] + 0.004)
                city_hc[c.name] = min(1.3, city_hc[c.name] + 0.002)
            elif c.is_selected_as_tertiary:
                prod *= 1.05  # Moderate boost for 3rd city
                city_uni[c.name] = min(1.0, city_uni[c.name] + 0.003)
                city_hc[c.name] = min(1.25, city_hc[c.name] + 0.0015)
            city_productivity[c.name] = prod
            city_wage[c.name] = base_wage * prod

        # Enhanced migration flow with multiple factors
        tokyo_delta = 0.0
        city_deltas = {c.name: 0.0 for c in candidates}
        tokyo_housing = tokyo.housing_cost_yen if tokyo.housing_cost_yen > 0 else 150000

        for c in candidates:
            # University quality attraction
            uni_attract = (city_uni[c.name] - tokyo_uni) * uni_attract_scale

            # Wage differential attraction
            wage_gap = (city_wage[c.name] - tokyo_wage)
            wage_attract = (wage_gap / wage_gap_norm) * wage_attract_scale

            # Housing cost advantage (lower cost = more attractive)
            city_housing = c.housing_cost_yen if c.housing_cost_yen > 0 else 80000
            housing_attract = (tokyo_housing - city_housing) / tokyo_housing * housing_attract_scale

            # Network effect: selected cities get bonus attraction
            network_bonus = 0.0
            if c.is_selected_as_secondary:
                network_bonus = 0.0015
            elif c.is_selected_as_tertiary:
                network_bonus = 0.001

            total_attract = uni_attract + wage_attract + housing_attract + network_bonus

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

        # Optimized policy cost structure for better cost-benefit ratio
        policy_intensity = min(1.0, (state.timestep + 1) / 150.0)  # Slower ramp-up
        infra_cost = 0.006 * policy_intensity  # Reduced
        uni_cost = 0.005 * policy_intensity  # Reduced
        tax_cost = 0.003 * policy_intensity  # Reduced
        policy_cost = infra_cost + uni_cost + tax_cost
        total_cost = state.total_policy_cost_trillion_yen + policy_cost

        # Enhanced firm relocation with policy-driven HQ movement
        total_firms = tokyo.firms + state.other_regions_firms + sum(c.firms for c in candidates)
        tokyo_firm_share = tokyo.firms / max(1, total_firms)

        # Tokyo HQ ratio decreases with policy intensity
        tokyo_hq_target = tokyo_hq_ratio * (1.0 - 0.15 * policy_intensity)
        tokyo_firms_new = int((tokyo_firm_share + firm_adjustment_rate * (tokyo_hq_target - tokyo_firm_share)) * total_firms)
        tokyo.firms = max(1, tokyo_firms_new)

        remaining_firms = max(0, total_firms - tokyo.firms - state.other_regions_firms)
        # Selected cities get preferential firm allocation
        total_selected_pop = sum(c.population for c in candidates if c.is_selected_as_secondary or c.is_selected_as_tertiary)
        for c in candidates:
            if c.is_selected_as_secondary:
                firm_share = 0.45  # 45% of remaining to 2nd city
            elif c.is_selected_as_tertiary:
                firm_share = 0.30  # 30% of remaining to 3rd city
            else:
                firm_share = 0.25 * (c.population / max(1.0, total_pop - tokyo.population - total_selected_pop))
            c.firms = int(remaining_firms * firm_share)

        # GDP成長（生産性に比例）
        gdp_growth = model_params.get('gdp_growth_rate_annual', 0.015) / 12
        tokyo.gdp *= (1 + gdp_growth * tokyo_productivity)
        for c in candidates:
            c.gdp *= (1 + gdp_growth * city_productivity[c.name])
        other_gdp = state.other_regions_gdp * (1 + gdp_growth)

        # policy outputs (free-form)
        extra = state.extra_state.copy()
        extra['policy_outputs'] = {
            'policy_package': {
                'infrastructure_trillion': infra_cost,
                'university_trillion': uni_cost,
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
    simulator = Issue1MultiCitySimulator(config)
    result = simulator.run(initial_data)
    return result.to_dict()