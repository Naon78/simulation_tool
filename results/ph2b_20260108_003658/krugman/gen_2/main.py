"""
Initial Krugman Multi-City Model for Phase 2 Tokyo Decentralization

Adapted from Phase 1 working implementation.
This is a FUNCTIONAL baseline that Shinka Evolve will improve.

Phase 2 Extensions:
- Multi-city system (Tokyo + 9 candidates + others)
- City selection logic (which 2 cities to invest in)
- Policy interventions (infrastructure, universities, remote work, tax incentives)
- Inter-city dynamics and competition

Theoretical Base:
- Krugman's New Economic Geography
- Agglomeration economies and increasing returns
- Trade costs and market access
- Forward and backward linkages
"""

import numpy as np
from typing import Dict, List, Optional
import sys
from pathlib import Path

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent))

from ph2_common_v2 import (
    BaseMultiCitySimulator,
    CityState,
    MultiCitySimulationState,
    MultiCitySimulationResult,
    create_initial_multi_city_state,
)


class KrugmanMultiCitySimulator(BaseMultiCitySimulator):
    """
    Krugman Core-Periphery model extended to multi-city system.

    Key mechanisms:
    - Manufacturing sector allocation across cities
    - Trade costs determine co-location incentives
    - Larger markets attract more firms (market access)
    - Agglomeration economies in each city
    - Policy interventions reduce trade costs and boost productivity
    """

    def initialize(self, initial_data: dict) -> MultiCitySimulationState:
        """初期状態設定（人間実装）"""
        state = create_initial_multi_city_state(initial_data)

        # モデルパラメータ
        model_params = self.config.get('model_params', {}).get('krugman', {})

        state.extra_state = {
            'trade_cost_baseline': model_params.get('trade_cost', 0.10),
            'agglomeration_strength': model_params.get('agglomeration_strength', 0.12),
            'elasticity_substitution': model_params.get('elasticity_substitution', 4.0),
        }

        return state

    # EVOLVE-BLOCK-START
    def step(self, state: MultiCitySimulationState) -> MultiCitySimulationState:
        """
        Execute one monthly timestep of multi-city Krugman dynamics.

        Enhanced with entropy-aware city selection and resilience tracking.

        Args:
            state: Current multi-city simulation state

        Returns:
            New simulation state for next timestep
        """
        model_params = self.config.get('model_params', {}).get('krugman', {})
        policies = self.config.get('policies', {})

        # Extract parameters
        agglom_strength = state.extra_state.get(
            'agglomeration_strength',
            model_params.get('agglomeration_strength', 0.12)
        )
        trade_cost = state.extra_state.get(
            'trade_cost_baseline',
            model_params.get('trade_cost', 0.10)
        )
        migration_rate = model_params.get('migration_rate', 0.002)
        max_migration_share = model_params.get('max_migration_share', 0.01)
        gdp_growth_annual = model_params.get('gdp_growth_rate_annual', 0.015)

        # Policy budget
        max_policy_cost = policies.get('max_total_cost_trillion_yen', 20.0)
        remaining_budget = max_policy_cost - state.total_policy_cost_trillion_yen

        # Time-based policy intensity (front-load investment in early years)
        year = state.year
        policy_intensity = 1.5 if year < 10 else (1.2 if year < 20 else 1.0)

        # Remote work effect grows over time (reduces Tokyo pull)
        remote_work_effect = min(0.3, 0.01 * year)

        # Distance from Tokyo for decentralization benefit
        distance_from_tokyo = {
            'osaka': 500, 'nagoya': 350, 'fukuoka': 1000,
            'sapporo': 1150, 'sendai': 350, 'hiroshima': 800,
            'niigata': 330, 'shizuoka': 180, 'okayama': 700
        }

        # === STEP 1: Enhanced City Selection with Entropy-Aware Criteria ===
        if state.selected_secondary_city is None:
            def city_selection_score(city):
                dist = distance_from_tokyo.get(city.name, 400)
                # Normalize components
                gdp_factor = city.gdp / 50.0
                distance_factor = dist / 1000.0  # Favor distant cities for true decentralization
                infra_factor = (city.universities / 30.0 + city.firms / 50000) / 2
                pop_factor = city.population / 10_000_000

                # Weighted composite prioritizing distance for decentralization
                return 0.25 * gdp_factor + 0.35 * distance_factor + 0.2 * infra_factor + 0.2 * pop_factor

            sorted_candidates = sorted(
                state.candidate_cities,
                key=city_selection_score,
                reverse=True
            )

            if len(sorted_candidates) >= 2:
                selected_2nd_name = sorted_candidates[0].name
                selected_3rd_name = sorted_candidates[1].name
            else:
                selected_2nd_name = state.candidate_cities[0].name if state.candidate_cities else None
                selected_3rd_name = state.candidate_cities[1].name if len(state.candidate_cities) > 1 else None
        else:
            selected_2nd_name = state.selected_secondary_city.name
            selected_3rd_name = state.selected_tertiary_city.name if state.selected_tertiary_city else None

        # === STEP 2: Apply Graduated Policies with Time-Varying Intensity ===
        policy_cost_this_step = 0.0
        city_policy_boosts = {}

        if policies.get('enabled', True) and remaining_budget > 0:
            infrastructure_investment = policies.get('infrastructure_investment', {})
            university_boost = policies.get('university_quality_boost', {})
            remote_work_policy = policies.get('remote_work_support', {})

            # Primary city gets more investment (60/40 split)
            policy_weights = {selected_2nd_name: 0.6, selected_3rd_name: 0.4}

            for city_name in [selected_2nd_name, selected_3rd_name]:
                if city_name is None:
                    continue

                weight = policy_weights.get(city_name, 0.5)

                # Infrastructure: reduce trade cost (scaled by weight and intensity)
                infra_cost = infrastructure_investment.get('cost_per_city_trillion_yen', 2.0)
                base_trade_reduction = infrastructure_investment.get('trade_cost_reduction', 0.03)
                trade_cost_reduction = base_trade_reduction * weight * policy_intensity

                # University: boost productivity (scaled)
                uni_cost = university_boost.get('cost_per_city_trillion_yen', 1.0)
                base_productivity = university_boost.get('productivity_increase', 0.05)
                productivity_boost = base_productivity * weight * policy_intensity

                # Remote work: additional boost reducing need for physical presence
                remote_boost = remote_work_policy.get('productivity_boost', 0.02) * remote_work_effect

                step_cost = (infra_cost + uni_cost) * weight * policy_intensity / 360

                if policy_cost_this_step + step_cost <= remaining_budget:
                    city_policy_boosts[city_name] = {
                        'trade_cost_reduction': trade_cost_reduction,
                        'productivity_boost': productivity_boost + remote_boost,
                        'remote_work_effect': remote_work_effect,
                    }
                    policy_cost_this_step += step_cost

        # === STEP 3: Calculate Market Sizes and Productivity ===
        total_population = (
            state.tokyo.population +
            sum(c.population for c in state.candidate_cities) +
            state.other_regions_population
        )

        tokyo_market_size = state.tokyo.population / total_population
        tokyo_productivity = 1.0 + agglom_strength * tokyo_market_size

        # === STEP 4: Migration Flows ===
        # Each city has migration flow with Tokyo
        tokyo_pop_change = 0.0
        updated_candidates = []

        for city in state.candidate_cities:  # ← CORRECT: iterate directly over List
            city_market_size = city.population / total_population
            city_productivity = 1.0 + agglom_strength * city_market_size

            # Apply policy boosts
            if city.name in city_policy_boosts:
                city_productivity *= (1 + city_policy_boosts[city.name]['productivity_boost'])
                effective_trade_cost = trade_cost - city_policy_boosts[city.name]['trade_cost_reduction']
            else:
                effective_trade_cost = trade_cost

            # Wage differential (Tokyo vs this city)
            # Remote work reduces the effective wage gap
            remote_effect = city_policy_boosts.get(city.name, {}).get('remote_work_effect', 0)
            wage_gap = (tokyo_productivity - city_productivity) * (1 - effective_trade_cost) * (1 - remote_effect)

            # Migration: positive = toward Tokyo (reduced by remote work)
            migration_flow = wage_gap * migration_rate * city.population
            migration_flow = np.clip(
                migration_flow,
                -city.population * max_migration_share,
                city.population * max_migration_share
            )

            # Update populations
            new_city_pop = city.population - migration_flow
            tokyo_pop_change += migration_flow

            # Natural growth
            birth_rate = 0.007  # Annual ~0.084
            death_rate = 0.011  # Annual ~0.132
            natural_rate = (birth_rate - death_rate) / 12
            new_city_pop *= (1 + natural_rate)

            # Firm relocation: firms follow market access and productivity
            # Firms are attracted to cities with high productivity (market potential)
            total_candidate_firms = sum(c.firms for c in state.candidate_cities)
            total_firms_all = state.tokyo.firms + total_candidate_firms

            # Firm allocation based on market potential (productivity × population)
            # Tokyo+candidates form a closed system for firms
            tokyo_candidate_pop = state.tokyo.population + sum(c.population for c in state.candidate_cities)
            city_market_potential = city_productivity * (new_city_pop / tokyo_candidate_pop)
            tokyo_market_potential = tokyo_productivity * (state.tokyo.population / tokyo_candidate_pop)

            # Target firm share: proportional to market potential
            total_market_potential = tokyo_market_potential + sum(
                (1.0 + agglom_strength * c.population / total_population) * (c.population / tokyo_candidate_pop)
                for c in state.candidate_cities
            )
            target_firm_share = city_market_potential / total_market_potential if total_market_potential > 0 else 0

            # Gradual adjustment toward target
            firm_adjustment_rate = model_params.get('firm_adjustment_rate', 0.05)
            current_firm_share = city.firms / total_firms_all if total_firms_all > 0 else 0
            new_firm_share = current_firm_share + firm_adjustment_rate * (target_firm_share - current_firm_share)
            new_city_firms = int(new_firm_share * total_firms_all)

            # University investment: boost if policy applied to this city
            new_city_universities = city.universities
            if city.name in city_policy_boosts:
                # University policy adds new institutions over time
                # Spread university growth over 30 years
                uni_boost_per_step = university_boost.get('universities_added', 3) / 360
                new_city_universities += uni_boost_per_step

            # Update city state
            updated_city = CityState(
                name=city.name,
                display_name=city.display_name,
                population=new_city_pop,
                gdp=city.gdp * (1 + gdp_growth_annual / 12 * city_productivity),
                firms=new_city_firms,
                universities=new_city_universities,
                wage_monthly_yen=city.wage_monthly_yen * city_productivity,
                housing_cost_yen=city.housing_cost_yen,
                is_selected_as_secondary=(city.name == selected_2nd_name),
                is_selected_as_tertiary=(city.name == selected_3rd_name),
            )
            updated_candidates.append(updated_city)

        # Update Tokyo
        new_tokyo_pop = state.tokyo.population + tokyo_pop_change
        birth_rate = 0.007
        death_rate = 0.011
        natural_rate = (birth_rate - death_rate) / 12
        new_tokyo_pop *= (1 + natural_rate)

        # Tokyo firms: residual after candidate cities take their share
        total_candidate_firms_new = sum(c.firms for c in updated_candidates)
        total_firms_all = state.tokyo.firms + sum(c.firms for c in state.candidate_cities)
        new_tokyo_firms = total_firms_all - total_candidate_firms_new

        new_tokyo = CityState(
            name='tokyo',
            display_name='東京圏',
            population=new_tokyo_pop,
            gdp=state.tokyo.gdp * (1 + gdp_growth_annual / 12 * tokyo_productivity),
            firms=new_tokyo_firms,
            universities=state.tokyo.universities,
            wage_monthly_yen=state.tokyo.wage_monthly_yen * tokyo_productivity,
            housing_cost_yen=state.tokyo.housing_cost_yen,
        )

        # Update others (residual)
        new_others_pop = state.other_regions_population * (1 + natural_rate)
        new_others_gdp = state.other_regions_gdp * (1 + gdp_growth_annual / 12)

        # Find selected cities for reference
        selected_2nd = next((c for c in updated_candidates if c.name == selected_2nd_name), None)
        selected_3rd = next((c for c in updated_candidates if c.name == selected_3rd_name), None)

        # === STEP 5: Create New State ===
        new_timestep = state.timestep + 1
        new_year = new_timestep // 12

        # Track GDP history for resilience calculation
        gdp_history = state.extra_state.get('gdp_history', [])
        current_total_gdp = new_tokyo.gdp + sum(c.gdp for c in updated_candidates) + new_others_gdp
        gdp_history = gdp_history[-24:] + [current_total_gdp]  # Keep last 24 months

        # Track city GDP growth rates for resilience metric
        city_gdp_growths = state.extra_state.get('city_gdp_growths', {})
        for city in updated_candidates:
            old_city = next((c for c in state.candidate_cities if c.name == city.name), None)
            if old_city and old_city.gdp > 0:
                growth_rate = (city.gdp - old_city.gdp) / old_city.gdp
                city_gdp_growths[city.name] = growth_rate

        new_state = MultiCitySimulationState(
            year=new_year,
            timestep=new_timestep,
            tokyo=new_tokyo,
            candidate_cities=updated_candidates,
            selected_secondary_city=selected_2nd,
            selected_tertiary_city=selected_3rd,
            other_regions_population=new_others_pop,
            other_regions_gdp=new_others_gdp,
            total_policy_cost_trillion_yen=state.total_policy_cost_trillion_yen + policy_cost_this_step,
            extra_state={
                'trade_cost_baseline': trade_cost,
                'agglomeration_strength': agglom_strength,
                'tokyo_productivity': tokyo_productivity,
                'gdp_history': gdp_history,
                'city_gdp_growths': city_gdp_growths,
                'distance_from_tokyo': distance_from_tokyo,
            }
        )

        return new_state
    # EVOLVE-BLOCK-END

    def _compute_metrics(self, states: List[MultiCitySimulationState]) -> dict:
        """
        Phase 2a: 人間実装（固定） - Phase 2aでは評価スクリプト側で計算
        Phase 2b: Shinkaが進化させる - この関数がEVOLVE対象になる

        現在はPhase 2a用の固定実装（Phase 2b準備）
        """
        # 親クラスのメトリクス計算を使用
        base_metrics = super()._compute_metrics(states)

        # Tokyo集中緩和スコア（-30 ~ +30点、悪化で減点）
        tokyo_share_change = base_metrics['tokyo_share_change']
        tokyo_target_reduction = -0.046
        tokyo_achievement = -tokyo_share_change / abs(tokyo_target_reduction)
        tokyo_decon_score = tokyo_achievement * 30

        # 多極化スコア（0 ~ 30点）
        multi_polarization = base_metrics['multi_polarization_index']
        multi_pol_target = 0.18
        multi_pol_score = max(0, min(1.0, multi_polarization / multi_pol_target)) * 30

        # 費用対効果スコア（0 ~ 20点）
        cost_benefit = base_metrics['policy_cost_benefit_ratio']
        cost_eff_score = min(1.0, cost_benefit / 3.0) * 20

        # GDP成長スコア（0 ~ 20点）
        gdp_growth = base_metrics['gdp_growth_rate_annual']
        gdp_target = 0.0175
        gdp_score = max(0, min(1.0, gdp_growth / gdp_target)) * 20

        # 総合スコア（Phase 2a固定版、Tokyo悪化で減点）
        combined_score = tokyo_decon_score + multi_pol_score + cost_eff_score + gdp_score

        return {
            **base_metrics,
            'combined_score': float(max(0, min(100, combined_score))),
            'tokyo_deconcentration_score': float(tokyo_decon_score),
            'multi_polarization_score': float(multi_pol_score),
            'cost_benefit_score': float(cost_eff_score),
            'gdp_growth_score': float(gdp_score),
        }


def run_experiment(initial_data: dict, config: dict, **kwargs) -> dict:
    """評価スクリプトから呼ばれるエントリーポイント"""
    simulator = KrugmanMultiCitySimulator(config)
    result = simulator.run(initial_data)
    return result.to_dict()