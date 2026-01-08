"""
Phase 2: Multi-City Simulation - Common Components v2

拡張内容:
- Tokyo + 9候補都市 + その他地域の多地域モデル
- 第2・第3都市の動的選定
- 政策パラメータの都市別設定
"""

from dataclasses import dataclass, field
from typing import Dict, List, Any, Optional
from abc import ABC, abstractmethod
import numpy as np


@dataclass
class CityState:
    """個別都市の状態"""
    name: str  # hokkaido, aichi, osaka, etc.
    display_name: str  # 北海道, 愛知県, etc.
    population: float
    gdp: float
    firms: int
    universities: int
    wage_monthly_yen: float
    housing_cost_yen: float
    net_migration_flow: float = 0.0

    # 政策効果パラメータ
    infrastructure_investment: float = 0.0  # 累積投資額（兆円）
    trade_cost_reduction: float = 0.0  # 貿易コスト削減率
    university_quality_boost: float = 0.0  # 大学質向上
    remote_work_ratio: float = 0.0  # リモートワーク比率
    tax_incentive_rate: float = 0.0  # 税制優遇率

    # 都市の特性（固定）
    distance_from_tokyo_km: float = 0.0
    regional_characteristics: str = ""

    # 選定スコア（Shinkaが計算）
    selection_score: float = 0.0
    is_selected_as_secondary: bool = False
    is_selected_as_tertiary: bool = False


@dataclass
class MultiCitySimulationState:
    """Phase 2: 多都市シミュレーション状態"""
    year: int
    timestep: int

    # Tokyo（常に固定）
    tokyo: CityState

    # 候補都市リスト（9都市）
    candidate_cities: List[CityState]

    # 選定された第2・第3都市（Shinkaが決定）
    selected_secondary_city: Optional[CityState] = None
    selected_tertiary_city: Optional[CityState] = None

    # その他地域（残り全体）
    other_regions_population: float = 0.0
    other_regions_gdp: float = 0.0
    other_regions_firms: int = 0

    # 全国集計値
    total_population: float = 0.0
    total_gdp: float = 0.0
    total_firms: int = 0

    # 政策コスト
    total_policy_cost_trillion_yen: float = 0.0

    # メトリクス用の追加情報
    extra_state: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self):
        """総人口・総GDP・総企業数を自動計算"""
        self.total_population = self.tokyo.population + self.other_regions_population
        self.total_gdp = self.tokyo.gdp + self.other_regions_gdp
        self.total_firms = self.tokyo.firms + self.other_regions_firms

        for city in self.candidate_cities:
            self.total_population += city.population
            self.total_gdp += city.gdp
            self.total_firms += city.firms


@dataclass
class MultiCitySimulationResult:
    """Phase 2: シミュレーション結果"""
    states: List[MultiCitySimulationState]

    # 選定された都市（最終結果）
    final_secondary_city_name: str = ""
    final_tertiary_city_name: str = ""

    # 最終メトリクス
    final_metrics: Dict[str, float] = field(default_factory=dict)

    # 政策サマリー
    policy_summary: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict:
        """辞書形式に変換（評価用）"""
        return {
            'states': [
                {
                    'year': s.year,
                    'timestep': s.timestep,
                    'tokyo_population': s.tokyo.population,
                    'tokyo_gdp': s.tokyo.gdp,
                    'candidate_cities': [
                        {
                            'name': c.name,
                            'population': c.population,
                            'gdp': c.gdp,
                            'firms': c.firms,
                            'universities': c.universities,
                            'is_selected_secondary': c.is_selected_as_secondary,
                            'is_selected_tertiary': c.is_selected_as_tertiary,
                        }
                        for c in s.candidate_cities
                    ],
                    'tokyo_firms': s.tokyo.firms,
                    'tokyo_universities': s.tokyo.universities,
                    'other_regions_population': s.other_regions_population,
                    'total_population': s.total_population,
                    'total_gdp': s.total_gdp,
                    'total_policy_cost': s.total_policy_cost_trillion_yen,
                    'extra_state': s.extra_state,
                }
                for s in self.states
            ],
            'final_secondary_city': self.final_secondary_city_name,
            'final_tertiary_city': self.final_tertiary_city_name,
            'final_metrics': self.final_metrics,
            'policy_summary': self.policy_summary,
            # Flexible policy outputs (may contain new policy fields).
            'policy_outputs': self.policy_summary.get('policy_outputs', {}),
        }


class BaseMultiCitySimulator(ABC):
    """Phase 2: 多都市シミュレーターの基底クラス"""

    def __init__(self, config: dict):
        self.config = config
        self.num_secondary_cities = config.get('multi_city_config', {}).get('num_secondary_cities', 2)

    @abstractmethod
    def initialize(self, initial_data: dict) -> MultiCitySimulationState:
        """初期状態の設定"""
        pass

    @abstractmethod
    def step(self, state: MultiCitySimulationState) -> MultiCitySimulationState:
        """
        1ステップ実行（THIS IS EVOLVE TARGET）

        Shinkaが最適化する内容:
        1. 都市選定ロジック（evaluate_city_potential, select_cities）
        2. 政策パラメータ（trade_cost_reduction, university_quality_boost, etc.）
        3. 多都市間ダイナミクス（移住フロー、企業立地、GDP成長）
        """
        pass

    def run(self, initial_data: dict) -> MultiCitySimulationResult:
        """フルシミュレーション実行"""
        state = self.initialize(initial_data)
        states = [state]

        total_steps = self.config['simulation_config']['years'] * \
                     self.config['simulation_config']['timesteps_per_year']

        for _ in range(total_steps - 1):
            try:
                state = self.step(state)
            except Exception as exc:
                # Keep the last valid state and record the step error to avoid hard failure.
                extra = dict(state.extra_state) if state.extra_state is not None else {}
                extra["step_error"] = str(exc)
                state.extra_state = extra
                states.append(state)
                break
            states.append(state)

        # 最終的に選定された都市を記録
        final_state = states[-1]
        secondary_city = None
        tertiary_city = None

        for city in final_state.candidate_cities:
            if city.is_selected_as_secondary:
                secondary_city = city.name
            if city.is_selected_as_tertiary:
                tertiary_city = city.name

        result = MultiCitySimulationResult(
            states=states,
            final_secondary_city_name=secondary_city or "none",
            final_tertiary_city_name=tertiary_city or "none",
        )

        # メトリクス計算
        result.final_metrics = self._compute_metrics(states)

        # 政策サマリー
        result.policy_summary = self._compute_policy_summary(states)

        return result

    def _compute_metrics(self, states: List[MultiCitySimulationState]) -> dict:
        """メトリクス抽出（Phase 2拡張版）"""
        initial = states[0]
        final = states[-1]

        # Tokyo人口シェア
        initial_tokyo_share = initial.tokyo.population / initial.total_population
        final_tokyo_share = final.tokyo.population / final.total_population

        # 第2・第3都市の人口シェア
        secondary_city_share = 0.0
        tertiary_city_share = 0.0

        for city in final.candidate_cities:
            if city.is_selected_as_secondary:
                secondary_city_share = city.population / final.total_population
            if city.is_selected_as_tertiary:
                tertiary_city_share = city.population / final.total_population

        # GDP成長率
        initial_gdp_per_capita = initial.total_gdp / initial.total_population
        final_gdp_per_capita = final.total_gdp / final.total_population
        gdp_growth_rate = (final_gdp_per_capita / initial_gdp_per_capita) ** (1/30) - 1

        # 政策費用対効果
        total_cost = final.total_policy_cost_trillion_yen
        gdp_gain = (final.total_gdp - initial.total_gdp) / 1e12  # 兆円
        cost_benefit_ratio = gdp_gain / total_cost if total_cost > 0 else 0.0

        return {
            'tokyo_share_initial': initial_tokyo_share,
            'tokyo_share_final': final_tokyo_share,
            'tokyo_share_change': final_tokyo_share - initial_tokyo_share,
            'secondary_city_share': secondary_city_share,
            'tertiary_city_share': tertiary_city_share,
            'multi_polarization_index': secondary_city_share + tertiary_city_share,
            'gdp_per_capita_initial': initial_gdp_per_capita,
            'gdp_per_capita_final': final_gdp_per_capita,
            'gdp_growth_rate_annual': gdp_growth_rate,
            'total_policy_cost_trillion': total_cost,
            'policy_cost_benefit_ratio': cost_benefit_ratio,
        }

    def _compute_policy_summary(self, states: List[MultiCitySimulationState]) -> dict:
        """政策サマリーの作成"""
        final = states[-1]

        summary = {
            'selected_cities': [],
            'infrastructure_investment': {},
            'university_policy': {},
            'remote_work_policy': {},
            'tax_incentives': {},
            # Free-form policy outputs for future extensions.
            'policy_outputs': {},
        }

        for city in final.candidate_cities:
            if city.is_selected_as_secondary or city.is_selected_as_tertiary:
                role = "第2都市" if city.is_selected_as_secondary else "第3都市"
                summary['selected_cities'].append({
                    'name': city.name,
                    'display_name': city.display_name,
                    'role': role,
                    'population': city.population,
                    'share': city.population / final.total_population,
                })

                if city.infrastructure_investment > 0:
                    summary['infrastructure_investment'][city.name] = {
                        'amount_trillion': city.infrastructure_investment,
                        'trade_cost_reduction': city.trade_cost_reduction,
                    }

                if city.university_quality_boost > 0:
                    summary['university_policy'][city.name] = {
                        'quality_boost': city.university_quality_boost,
                    }

                if city.remote_work_ratio > 0:
                    summary['remote_work_policy'][city.name] = {
                        'ratio': city.remote_work_ratio,
                    }

                if city.tax_incentive_rate > 0:
                    summary['tax_incentives'][city.name] = {
                        'rate': city.tax_incentive_rate,
                    }

        # Attach any extra policy outputs provided by the simulator.
        extra = final.extra_state if final.extra_state is not None else {}
        if isinstance(extra, dict) and 'policy_outputs' in extra:
            summary['policy_outputs'] = extra.get('policy_outputs', {})

        return summary


def create_initial_multi_city_state(initial_data: dict) -> MultiCitySimulationState:
    """初期状態のヘルパー関数"""
    # Tokyo
    tokyo_data = initial_data['regions']['tokyo']
    tokyo = CityState(
        name='tokyo',
        display_name='東京都',
        population=float(tokyo_data['population']),
        gdp=float(tokyo_data['gdp']),
        firms=int(tokyo_data['firms']),
        universities=int(tokyo_data['universities']),
        wage_monthly_yen=float(tokyo_data['wage_monthly_male_yen']),
        housing_cost_yen=initial_data['housing_market']['tokyo_housing_cost_base_yen'],
    )

    # 候補都市
    candidate_cities = []
    for city_data in initial_data['candidate_cities']:
        city = CityState(
            name=city_data['name'],
            display_name=city_data['display_name'],
            population=float(city_data['population_2020']),
            gdp=float(city_data['gdp_estimate']),
            firms=int(city_data['firms_estimate']),
            universities=int(city_data['universities_estimate']),
            wage_monthly_yen=float(city_data['wage_monthly_male_yen']),
            housing_cost_yen=initial_data['housing_market']['regional_housing_cost_base_yen'],
            distance_from_tokyo_km=float(city_data['distance_from_tokyo_km']),
            regional_characteristics=city_data['regional_characteristics'],
        )
        candidate_cities.append(city)

    # その他地域
    other_data = initial_data['other_regions']

    state = MultiCitySimulationState(
        year=0,
        timestep=0,
        tokyo=tokyo,
        candidate_cities=candidate_cities,
        other_regions_population=float(other_data['population']),
        other_regions_gdp=float(other_data['gdp']),
        other_regions_firms=int(other_data['firms']),
    )

    return state
