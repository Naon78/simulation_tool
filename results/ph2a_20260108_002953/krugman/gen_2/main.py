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
    def _compute_city_selection_score(self, city: CityState, state: MultiCitySimulationState,
                                       total_population: float, is_secondary: bool = True) -> float:
        """
        Multi-criteria city selection scoring based on NEG principles.

        Criteria:
        1. Existing economic base (GDP, firms) - foundation for growth
        2. University density - human capital for knowledge spillovers
        3. Population capacity - room for growth without congestion
        4. Geographic diversity - distance from Tokyo (avoid cannibalization)
        """
        # Economic base score (30% weight)
        max_gdp = max(c.gdp for c in state.candidate_cities)
        gdp_score = city.gdp / max_gdp if max_gdp > 0 else 0

        # University/knowledge score (25% weight)
        max_uni = max(c.universities for c in state.candidate_cities)
        uni_score = city.universities / max_uni if max_uni > 0 else 0

        # Population growth potential (20% weight) - medium-sized cities have more room
        pop_share = city.population / total_population
        # Optimal share around 3-5% - not too small, not too large
        optimal_share = 0.04
        growth_potential = 1.0 - abs(pop_share - optimal_share) / optimal_share
        growth_potential = max(0, min(1, growth_potential))

        # Geographic diversity bonus (25% weight)
        # Cities far from Tokyo get bonus (West Japan premium)
        west_japan_cities = {'osaka', 'fukuoka', 'hiroshima', 'okinawa'}
        north_japan_cities = {'hokkaido', 'miyagi', 'niigata'}
        central_cities = {'aichi', 'ishikawa'}

        if city.name in west_japan_cities:
            geo_score = 1.0  # Maximum distance benefit
        elif city.name in north_japan_cities:
            geo_score = 0.8
        elif city.name in central_cities:
            geo_score = 0.6
        else:
            geo_score = 0.5

        # Combine scores
        total_score = (0.30 * gdp_score +
                      0.25 * uni_score +
                      0.20 * growth_potential +
                      0.25 * geo_score)

        return total_score

    def step(self, state: MultiCitySimulationState) -> MultiCitySimulationState:
        """
        Execute one monthly timestep of multi-city Krugman dynamics.

        THIS IS THE PRIMARY EVOLVE TARGET FOR PHASE 2a.

        Enhanced implementation with:
        1. Multi-criteria city selection (geographic, economic, knowledge base)
        2. Remote work policy for utility arbitrage
        3. Inter-city spillover effects
        4. Time-compounding infrastructure benefits
        5. City-specific trade cost reductions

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

        # Enhanced migration rate for policy-targeted cities
        enhanced_migration_rate = migration_rate * 1.5

        # Policy budget
        max_policy_cost = policies.get('max_total_cost_trillion_yen', 20.0)
        remaining_budget = max_policy_cost - state.total_policy_cost_trillion_yen

        # Calculate total population for scoring
        total_population = (
            state.tokyo.population +
            sum(c.population for c in state.candidate_cities) +
            state.other_regions_population
        )

        # === STEP 1: Enhanced City Selection with Multi-Criteria Scoring ===
        if state.selected_secondary_city is None:
            # Score all candidates
            city_scores = []
            for city in state.candidate_cities:
                score = self._compute_city_selection_score(city, state, total_population, True)
                city_scores.append((city.name, score))

            # Sort by score descending
            city_scores.sort(key=lambda x: x[1], reverse=True)

            # Select top city as 2nd
            selected_2nd_name = city_scores[0][0]

            # For 3rd city, prefer geographic diversity from 2nd city
            selected_2nd_region = self._get_city_region(selected_2nd_name)

            # Re-score remaining cities with diversity bonus
            remaining_scores = []
            for city_name, base_score in city_scores[1:]:
                city_region = self._get_city_region(city_name)
                diversity_bonus = 0.15 if city_region != selected_2nd_region else 0.0
                remaining_scores.append((city_name, base_score + diversity_bonus))

            remaining_scores.sort(key=lambda x: x[1], reverse=True)
            selected_3rd_name = remaining_scores[0][0] if remaining_scores else None
        else:
            selected_2nd_name = state.selected_secondary_city.name
            selected_3rd_name = state.selected_tertiary_city.name if state.selected_tertiary_city else None

        # === STEP 2: Enhanced Policy Application with Time-Compounding Effects ===
        policy_cost_this_step = 0.0
        city_policy_boosts = {}  # {city_name: {'trade_cost_reduction': X, 'productivity_boost': Y, 'remote_work_boost': Z}}

        # Track cumulative policy years for compounding effects
        policy_years = state.timestep / 12.0
        compound_factor = min(2.0, 1.0 + 0.03 * policy_years)  # Up to 2x effect after ~33 years

        if policies.get('enabled', True) and remaining_budget > 0:
            infrastructure_investment = policies.get('infrastructure_investment', {})
            university_boost = policies.get('university_quality_boost', {})
            remote_work_policy = policies.get('remote_work_shift', {})
            tax_incentives = policies.get('tax_incentives', {})

            for idx, city_name in enumerate([selected_2nd_name, selected_3rd_name]):
                if city_name is None:
                    continue

                # Infrastructure: reduce trade cost (with compounding)
                infra_cost = infrastructure_investment.get('cost_per_city_trillion_yen', 2.0)
                base_trade_reduction = infrastructure_investment.get('trade_cost_reduction', 0.03)
                trade_cost_reduction = base_trade_reduction * compound_factor

                # University: boost productivity (with compounding - knowledge accumulates)
                uni_cost = university_boost.get('cost_per_city_trillion_yen', 1.0)
                base_productivity = university_boost.get('productivity_increase', 0.05)
                productivity_boost = base_productivity * compound_factor

                # Remote work: utility arbitrage (Tokyo wage + regional cost of living)
                remote_work_enabled = remote_work_policy.get('enabled', True)
                remote_work_adoption = remote_work_policy.get('adoption_rate', 0.15)
                # Remote work makes regional living more attractive
                remote_work_boost = remote_work_adoption * 0.12 if remote_work_enabled else 0.0

                # Tax incentives: attract firms
                tax_enabled = tax_incentives.get('enabled', True)
                tax_benefit = tax_incentives.get('corporate_tax_reduction', 0.05) if tax_enabled else 0.0

                # 2nd city gets slightly more investment than 3rd
                investment_weight = 1.0 if idx == 0 else 0.8
                step_cost = (infra_cost + uni_cost) * investment_weight / 360

                if policy_cost_this_step + step_cost <= remaining_budget:
                    city_policy_boosts[city_name] = {
                        'trade_cost_reduction': trade_cost_reduction * investment_weight,
                        'productivity_boost': productivity_boost * investment_weight,
                        'remote_work_boost': remote_work_boost,
                        'tax_benefit': tax_benefit * investment_weight,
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