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

        # === STEP 1: Enhanced City Selection with Multi-Factor Scoring ===
        if state.selected_secondary_city is None:
            # NEG-based city selection using multiple factors
            # Distance factors affect trade cost reduction effectiveness
            distance_factors = {
                'osaka': 1.3,      # Close, excellent Shinkansen, complementary industries
                'aichi': 1.25,    # Close, strong manufacturing base
                'fukuoka': 1.1,   # Gateway to Asia, growing tech hub
                'hokkaido': 0.8,  # Far but tourism potential
                'miyagi': 1.0,    # Tohoku hub, reconstruction momentum
                'hiroshima': 0.95,
                'niigata': 0.85,
                'ishikawa': 0.9,
                'okinawa': 0.7,   # Very far, limited connectivity
            }

            city_scores = []
            total_gdp = sum(c.gdp for c in state.candidate_cities)
            total_pop = sum(c.population for c in state.candidate_cities)

            for city in state.candidate_cities:
                # Factor 1: Economic mass (GDP share)
                gdp_score = (city.gdp / total_gdp) if total_gdp > 0 else 0

                # Factor 2: Population base (market size potential)
                pop_score = (city.population / total_pop) if total_pop > 0 else 0

                # Factor 3: Human capital (universities per capita)
                uni_score = city.universities / (city.population / 1e6) if city.population > 0 else 0
                uni_score = min(uni_score / 10, 1.0)  # Normalize

                # Factor 4: Geographic advantage (distance factor)
                geo_score = distance_factors.get(city.name, 0.8)

                # Factor 5: Wage gap potential (room for growth)
                wage_gap_score = (state.tokyo.wage_monthly_yen - city.wage_monthly_yen) / state.tokyo.wage_monthly_yen
                wage_gap_score = max(0, min(wage_gap_score, 0.5)) * 2  # Normalize to 0-1

                # Combined score with weights optimized for decentralization
                combined_score = (
                    0.30 * gdp_score +      # Economic foundation
                    0.20 * pop_score +      # Market size
                    0.15 * uni_score +      # Human capital
                    0.20 * geo_score +      # Trade cost reduction potential
                    0.15 * wage_gap_score   # Arbitrage opportunity
                )
                city_scores.append((city.name, combined_score))

            # Sort by score and select top 2
            city_scores.sort(key=lambda x: x[1], reverse=True)

            if len(city_scores) >= 2:
                selected_2nd_name = city_scores[0][0]
                selected_3rd_name = city_scores[1][0]
            else:
                selected_2nd_name = state.candidate_cities[0].name if state.candidate_cities else None
                selected_3rd_name = state.candidate_cities[1].name if len(state.candidate_cities) > 1 else None
        else:
            selected_2nd_name = state.selected_secondary_city.name
            selected_3rd_name = state.selected_tertiary_city.name if state.selected_tertiary_city else None

        # === STEP 2: Apply Policies to Selected Cities ===
        policy_cost_this_step = 0.0
        city_policy_boosts = {}  # {city_name: {'trade_cost_reduction': X, 'productivity_boost': Y}}

        if policies.get('enabled', True) and remaining_budget > 0:
            infrastructure_investment = policies.get('infrastructure_investment', {})
            university_boost = policies.get('university_quality_boost', {})

            for city_name in [selected_2nd_name, selected_3rd_name]:
                if city_name is None:
                    continue

                # Infrastructure: reduce trade cost
                infra_cost = infrastructure_investment.get('cost_per_city_trillion_yen', 2.0)
                trade_cost_reduction = infrastructure_investment.get('trade_cost_reduction', 0.03)

                # University: boost productivity
                uni_cost = university_boost.get('cost_per_city_trillion_yen', 1.0)
                productivity_boost = university_boost.get('productivity_increase', 0.05)

                # Front-load investments in early years for faster takeoff effect
                # Years 0-5: 2x investment, Years 5-15: 1.5x, Years 15+: 1x
                year_factor = 1.0
                if state.year < 5:
                    year_factor = 2.5
                elif state.year < 15:
                    year_factor = 1.8
                else:
                    year_factor = 0.8

                step_cost = (infra_cost + uni_cost) / 360 * year_factor

                if policy_cost_this_step + step_cost <= remaining_budget:
                    # Scale policy effects with front-loading
                    city_policy_boosts[city_name] = {
                        'trade_cost_reduction': trade_cost_reduction * min(year_factor, 1.5),
                        'productivity_boost': productivity_boost * min(year_factor, 1.5),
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
            wage_gap = (tokyo_productivity - city_productivity) * (1 - effective_trade_cost)

            # Remote work effect: reduces effective wage gap for selected cities
            # Workers can earn Tokyo-like wages while living in regional cities
            remote_work_adoption = min(0.3, state.timestep / 360 * 0.3)  # Grows to 30% over time
            if city.name in [selected_2nd_name, selected_3rd_name]:
                # Selected cities get stronger remote work infrastructure
                remote_work_effect = remote_work_adoption * 0.5  # Reduces wage gap by up to 15%
                wage_gap *= (1 - remote_work_effect)

            # Threshold effect: cities above critical mass become self-reinforcing
            critical_mass_threshold = 0.05  # 5% of total population
            if city_market_size > critical_mass_threshold:
                threshold_bonus = (city_market_size - critical_mass_threshold) * 0.5
                wage_gap -= threshold_bonus  # Reduces outflow to Tokyo

            # Migration: positive = toward Tokyo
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