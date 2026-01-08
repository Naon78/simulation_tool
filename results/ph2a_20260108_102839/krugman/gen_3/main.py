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

        THIS IS THE PRIMARY EVOLVE TARGET FOR PHASE 2a.

        Working baseline implementation:
        1. Select 2nd and 3rd cities (if not already selected)
        2. Apply policy interventions to selected cities
        3. Compute market sizes and agglomeration effects
        4. Calculate migration flows based on wage differentials
        5. Update firm locations following market access
        6. Update GDP with productivity effects

        Shinka should improve:
        - City selection criteria
        - Policy allocation strategies
        - Multi-city interaction dynamics
        - Agglomeration spillovers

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

        # === STEP 1: City Selection (if not done yet) ===
        if state.selected_secondary_city is None:
            # Enhanced city selection using composite score
            # Consider GDP, population, universities, and growth potential
            def compute_city_potential(city):
                # Economic base score (GDP normalized)
                max_gdp = max(c.gdp for c in state.candidate_cities)
                gdp_score = city.gdp / max_gdp if max_gdp > 0 else 0

                # Market size score (population)
                max_pop = max(c.population for c in state.candidate_cities)
                pop_score = city.population / max_pop if max_pop > 0 else 0

                # Human capital score (universities)
                max_uni = max(c.universities for c in state.candidate_cities)
                uni_score = city.universities / max_uni if max_uni > 0 else 0

                # Firm density score (existing business base)
                max_firms = max(c.firms for c in state.candidate_cities)
                firm_score = city.firms / max_firms if max_firms > 0 else 0

                # Weighted composite - prioritize GDP and population for market access
                composite = 0.35 * gdp_score + 0.30 * pop_score + 0.20 * uni_score + 0.15 * firm_score
                return composite

            # Score all candidates
            city_scores = [(city, compute_city_potential(city)) for city in state.candidate_cities]
            city_scores.sort(key=lambda x: x[1], reverse=True)

            # Select top city as 2nd core
            if len(city_scores) >= 1:
                selected_2nd_name = city_scores[0][0].name

                # For 3rd city, select from remaining with geographic diversity consideration
                # Prefer cities in different regions (not the same as 2nd)
                # Use a regional grouping heuristic based on city names
                regions = {
                    'hokkaido': 'north', 'miyagi': 'north', 'niigata': 'north',
                    'aichi': 'central', 'ishikawa': 'central',
                    'osaka': 'west', 'hiroshima': 'west',
                    'fukuoka': 'south', 'okinawa': 'south'
                }
                second_region = regions.get(selected_2nd_name, 'unknown')

                # Find best city in a different region
                best_3rd = None
                best_3rd_score = -1
                for city, score in city_scores[1:]:
                    city_region = regions.get(city.name, 'unknown')
                    # Prefer different region, but still consider score
                    adjusted_score = score * (1.2 if city_region != second_region else 1.0)
                    if adjusted_score > best_3rd_score:
                        best_3rd_score = adjusted_score
                        best_3rd = city

                selected_3rd_name = best_3rd.name if best_3rd else (city_scores[1][0].name if len(city_scores) > 1 else None)
            else:
                selected_2nd_name = state.candidate_cities[0].name if state.candidate_cities else None
                selected_3rd_name = state.candidate_cities[1].name if len(state.candidate_cities) > 1 else None
        else:
            selected_2nd_name = state.selected_secondary_city.name
            selected_3rd_name = state.selected_tertiary_city.name if state.selected_tertiary_city else None

        # === STEP 2: Apply Policies to Selected Cities ===
        policy_cost_this_step = 0.0
        city_policy_boosts = {}  # {city_name: {'trade_cost_reduction': X, 'productivity_boost': Y, 'remote_work_bonus': Z}}

        if policies.get('enabled', True) and remaining_budget > 0:
            infrastructure_investment = policies.get('infrastructure_investment', {})
            university_boost = policies.get('university_quality_boost', {})
            remote_work_policy = policies.get('remote_work', {})

            # Front-load investments in first 10 years for faster impact
            # Investment intensity decreases over time
            year_in_simulation = state.timestep // 12
            if year_in_simulation < 10:
                investment_multiplier = 1.5  # 50% more investment early
            elif year_in_simulation < 20:
                investment_multiplier = 1.0
            else:
                investment_multiplier = 0.5  # Reduced investment later

            # Differentiate investment levels for 2nd vs 3rd city
            city_investment_weight = {selected_2nd_name: 1.0, selected_3rd_name: 0.8}

            for city_name in [selected_2nd_name, selected_3rd_name]:
                if city_name is None:
                    continue

                weight = city_investment_weight.get(city_name, 1.0)

                # Infrastructure: reduce trade cost (enhanced)
                infra_cost = infrastructure_investment.get('cost_per_city_trillion_yen', 2.0)
                trade_cost_reduction = infrastructure_investment.get('trade_cost_reduction', 0.03)
                # Apply enhanced reduction for selected cities
                enhanced_trade_reduction = trade_cost_reduction * 1.5 * weight

                # University: boost productivity (enhanced)
                uni_cost = university_boost.get('cost_per_city_trillion_yen', 1.0)
                productivity_boost = university_boost.get('productivity_increase', 0.05)
                enhanced_productivity = productivity_boost * 1.3 * weight

                # Remote work: allows Tokyo wages with regional living
                remote_work_adoption = remote_work_policy.get('adoption_rate', 0.15)
                remote_work_wage_premium = remote_work_policy.get('wage_premium', 0.1)

                # Front-loaded cost calculation
                base_step_cost = (infra_cost + uni_cost) / 360 * weight
                step_cost = base_step_cost * investment_multiplier

                if policy_cost_this_step + step_cost <= remaining_budget:
                    city_policy_boosts[city_name] = {
                        'trade_cost_reduction': enhanced_trade_reduction,
                        'productivity_boost': enhanced_productivity,
                        'remote_work_bonus': remote_work_adoption * remote_work_wage_premium,
                        'investment_weight': weight,
                    }
                    policy_cost_this_step += step_cost

        # === STEP 3: Calculate Market Sizes and Productivity ===
        total_population = (
            state.tokyo.population +
            sum(c.population for c in state.candidate_cities) +
            state.other_regions_population
        )

        tokyo_market_size = state.tokyo.population / total_population

        # Add congestion diseconomy to Tokyo - diminishing returns as concentration increases
        # When Tokyo share > 30%, congestion starts reducing effective productivity
        congestion_threshold = 0.30
        if tokyo_market_size > congestion_threshold:
            congestion_penalty = 0.3 * (tokyo_market_size - congestion_threshold)
        else:
            congestion_penalty = 0.0

        tokyo_productivity = 1.0 + agglom_strength * tokyo_market_size - congestion_penalty

        # === STEP 4: Migration Flows ===
        # Each city has migration flow with Tokyo
        tokyo_pop_change = 0.0
        updated_candidates = []

        for city in state.candidate_cities:  # ← CORRECT: iterate directly over List
            city_market_size = city.population / total_population

            # Base productivity from own agglomeration
            city_productivity = 1.0 + agglom_strength * city_market_size

            # Add spillover effect between selected cities (network effect)
            if city.name in [selected_2nd_name, selected_3rd_name]:
                # Selected cities benefit from mutual spillover
                other_selected = selected_3rd_name if city.name == selected_2nd_name else selected_2nd_name
                if other_selected:
                    other_city = next((c for c in state.candidate_cities if c.name == other_selected), None)
                    if other_city:
                        spillover_strength = 0.05  # Network effect between selected cities
                        spillover = spillover_strength * (other_city.population / total_population)
                        city_productivity += spillover

            # Apply policy boosts
            remote_work_effect = 0.0
            if city.name in city_policy_boosts:
                boosts = city_policy_boosts[city.name]
                city_productivity *= (1 + boosts['productivity_boost'])
                effective_trade_cost = max(0.01, trade_cost - boosts['trade_cost_reduction'])
                remote_work_effect = boosts.get('remote_work_bonus', 0.0)
            else:
                effective_trade_cost = trade_cost

            # Wage differential (Tokyo vs this city)
            # Remote work effect allows people to earn Tokyo-level wages while living regionally
            effective_tokyo_productivity = tokyo_productivity * (1 - remote_work_effect)
            wage_gap = (effective_tokyo_productivity - city_productivity) * (1 - effective_trade_cost)

            # Migration: positive = toward Tokyo
            # Enhanced migration rate for selected cities (better connectivity attracts more movers)
            effective_migration_rate = migration_rate
            if city.name in city_policy_boosts:
                # Selected cities have more fluid labor markets
                effective_migration_rate = migration_rate * 1.5

            migration_flow = wage_gap * effective_migration_rate * city.population

            # Allow slightly more migration for selected cities
            effective_max_migration = max_migration_share
            if city.name in city_policy_boosts:
                effective_max_migration = max_migration_share * 1.2

            migration_flow = np.clip(
                migration_flow,
                -city.population * effective_max_migration,
                city.population * effective_max_migration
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