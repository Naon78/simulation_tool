"""
Phase 2: Multi-City Simulator Evaluation v2

Phase 2a: 評価関数は人間実装（固定）
Phase 2b: 評価関数も進化対象
"""

import json
import os
import sys
import argparse
from pathlib import Path
from typing import Dict, Any
import numpy as np

# Shinka framework imports
from shinka.core.wrap_eval import run_shinka_eval
from omegaconf import OmegaConf


def load_initial_data(data_dir: str) -> dict:
    """Phase 2用の初期データをロード"""
    data_path = Path(data_dir) / "ph2_initial_conditions_v2.json"
    with open(data_path, 'r', encoding='utf-8') as f:
        return json.load(f)


def compute_metrics(result: dict, kwargs: dict, config: dict) -> dict:
    """
    Phase 2メトリクス計算

    Phase 2a: この関数は固定（人間実装）
    Phase 2b: この関数も進化プログラム内で実装される
    """
    states = result.get('states', [])
    if not states:
        return {'combined_score': 0.0, 'error': 'No states found'}

    initial = states[0]
    final = states[-1]

    # Tokyo人口シェア変化
    tokyo_share_change = final['tokyo_population'] / final['total_population'] - \
                        initial['tokyo_population'] / initial['total_population']

    # 第2・第3都市の人口シェア合計
    multi_polarization = 0.0
    for city in final.get('candidate_cities', []):
        if city.get('is_selected_secondary') or city.get('is_selected_tertiary'):
            multi_polarization += city['population'] / final['total_population']

    # GDP成長率
    initial_gdp_pc = initial['total_gdp'] / initial['total_population']
    final_gdp_pc = final['total_gdp'] / final['total_population']
    gdp_growth_annual = (final_gdp_pc / initial_gdp_pc) ** (1/30) - 1

    # 政策費用対効果
    total_cost = final.get('total_policy_cost', 0.0)
    gdp_gain = (final['total_gdp'] - initial['total_gdp']) / 1e12
    cost_benefit = gdp_gain / total_cost if total_cost > 0 else 0.0

    # 総合スコア（Phase 2a固定版）
    # - New Core Growth: 50% (5x growth = 50 points)
    # - 文献適合度: 50% (scaled to 50 points)
    lit_metrics = evaluate_literature_compliance(states)
    literature_score = lit_metrics['literature_compliance_score']

    # New Core Growth Index (Tokyo + 9 candidate cities)
    growth_ratios = []
    if initial.get('tokyo_gdp') and final.get('tokyo_gdp'):
        growth_ratios.append(final['tokyo_gdp'] / initial['tokyo_gdp'])

    initial_city_map = {
        c.get('name'): c for c in initial.get('candidate_cities', [])
        if c.get('name')
    }
    for city in final.get('candidate_cities', []):
        name = city.get('name')
        if not name:
            continue
        init_city = initial_city_map.get(name)
        if not init_city:
            continue
        init_gdp = init_city.get('gdp', 0)
        final_gdp = city.get('gdp', 0)
        if init_gdp > 0:
            growth_ratios.append(final_gdp / init_gdp)

    new_core_growth_index = float(np.mean(growth_ratios)) if growth_ratios else 0.0
    new_core_growth_score = min(1.0, new_core_growth_index / 5.0) * 50.0
    literature_score_scaled = (literature_score / 30.0) * 50.0

    combined_score = new_core_growth_score + literature_score_scaled

    return {
        'combined_score': float(max(0, min(100, combined_score))),
        'tokyo_share_change': float(tokyo_share_change),
        'multi_polarization_index': float(multi_polarization),
        'new_core_growth_index': float(new_core_growth_index),
        'new_core_growth_score': float(new_core_growth_score),
        'literature_score_scaled': float(literature_score_scaled),
        'gdp_growth_rate_annual': float(gdp_growth_annual),
        'policy_cost_trillion': float(total_cost),
        'cost_benefit_ratio': float(cost_benefit),
        **lit_metrics,
        'public': {
            'new_core_growth': float(new_core_growth_score),
            'literature_compliance': float(literature_score_scaled),
        },
        'text_feedback': f"""
Phase 2 Evaluation Results:
  Combined Score: {combined_score:.2f}/100

  New Core Growth Index (avg): {new_core_growth_index:.3f}
  New Core Growth Score: {new_core_growth_score:.2f}/50
  Literature Compliance: {literature_score_scaled:.2f}/50
  Policy Cost: {total_cost:.2f} trillion yen
  Cost-Benefit Ratio: {cost_benefit:.2f}

  Selected Cities:
""" + "\n".join([
    f"    - {city['name']}: {city['population']/1e6:.2f}M people"
    for city in final.get('candidate_cities', [])
    if city.get('is_selected_secondary') or city.get('is_selected_tertiary')
])
    }


def evaluate_literature_compliance(states: list) -> dict:
    """
    文献ベース評価: 従来研究の知見に基づく政策妥当性

    評価軸（計30点）:
    1. 集積規模達成度（10点） - Krugman (1991)
    2. 企業立地分散度（5点） - 田渕 (2019)
    3. 人的資本投資（5点） - 増田 (2014)
    4. 双方向移動性（5点） - 太田 (2005)
    5. 政策継続性（5点） - 増田 (2014)

    Returns:
        {
            'literature_compliance_score': float (0-30),
            'agglomeration_quality': float (0-10),
            'firm_dispersion': float (0-5),
            'human_capital_investment': float (0-5),
            'bidirectional_mobility': float (0-5),
            'policy_continuity': float (0-5),
        }
    """
    if not states:
        return {
            'literature_compliance_score': 0.0,
            'agglomeration_quality': 0.0,
            'firm_dispersion': 0.0,
            'human_capital_investment': 0.0,
            'bidirectional_mobility': 0.0,
            'policy_continuity': 0.0,
        }

    initial = states[0]
    final = states[-1]

    # 1. 集積規模達成度（10点） - Krugman (1991)
    # 選定都市が十分な規模（500万人以上）に到達しているか
    agglom_score = 0.0
    selected_cities = [c for c in final.get('candidate_cities', [])
                      if c.get('is_selected_secondary') or c.get('is_selected_tertiary')]

    for city in selected_cities:
        pop = city['population']
        if pop >= 5_000_000:  # 500万人以上: 臨界規模到達
            agglom_score += 5.0
        elif pop >= 3_000_000:  # 300-500万: 中規模
            agglom_score += 3.0
        else:  # 300万未満: 小規模（効果薄）
            agglom_score += 1.0

    agglom_score = min(10.0, agglom_score)

    # 2. 企業立地分散度（5点） - 田渕 (2019)
    # Tokyo企業シェアが減少し、選定都市が増加しているか
    total_firms_initial = initial.get('tokyo_firms', 0) + sum(
        c.get('firms', 0) for c in initial.get('candidate_cities', [])
    )
    total_firms_final = final.get('tokyo_firms', 0) + sum(
        c.get('firms', 0) for c in final.get('candidate_cities', [])
    )

    if total_firms_initial > 0 and total_firms_final > 0:
        tokyo_firm_share_initial = initial.get('tokyo_firms', 0) / total_firms_initial
        tokyo_firm_share_final = final.get('tokyo_firms', 0) / total_firms_final
        firm_share_change = tokyo_firm_share_final - tokyo_firm_share_initial

        if firm_share_change <= -0.05:  # 5pt以上減少
            firm_dispersion_score = 5.0
        elif firm_share_change <= -0.02:  # 2-5pt減少
            firm_dispersion_score = 3.0
        else:  # 2pt未満
            firm_dispersion_score = 1.0
    else:
        firm_dispersion_score = 0.0

    # 3. 人的資本投資（5点） - 増田 (2014)
    # 選定都市の大学数・質が向上しているか
    human_capital_score = 0.0

    for city_final in selected_cities:
        city_name = city_final['name']
        # Find initial state of this city
        city_initial = next(
            (c for c in initial.get('candidate_cities', []) if c['name'] == city_name),
            None
        )

        if city_initial:
            uni_initial = city_initial.get('universities', 0)
            uni_final = city_final.get('universities', 0)

            if uni_final > uni_initial:  # 大学数・質が向上
                human_capital_score += 2.5

    human_capital_score = min(5.0, human_capital_score)

    # 4. 双方向移動性（5点） - 太田 (2005)
    # 選定都市→Tokyoの移住率が減少しているか（ストロー効果回避）
    # 簡易実装: 選定都市の人口シェア増加で代替
    bidirectional_score = 0.0

    for city_final in selected_cities:
        city_name = city_final['name']
        city_initial = next(
            (c for c in initial.get('candidate_cities', []) if c['name'] == city_name),
            None
        )

        if city_initial:
            pop_share_initial = city_initial['population'] / initial.get('total_population', 1)
            pop_share_final = city_final['population'] / final.get('total_population', 1)

            if pop_share_final > pop_share_initial:  # シェア増加=流出減少
                bidirectional_score += 2.5

    bidirectional_score = min(5.0, bidirectional_score)

    # 5. 政策継続性（5点） - 増田 (2014)
    # 30年間均等配分されているか（初期集中投資ではないか）
    # 年次ごとのコスト増分の分散を計算
    yearly_costs = []
    for i in range(0, len(states), 12):  # 年次サンプリング
        if i < len(states):
            yearly_costs.append(states[i].get('total_policy_cost', 0.0))

    if len(yearly_costs) > 1:
        cost_increments = np.diff(yearly_costs)
        if len(cost_increments) > 0:
            cost_variance = float(np.var(cost_increments))
            # 分散が小さい=均等配分
            if cost_variance < 0.001:  # ほぼ均等
                continuity_score = 5.0
            elif cost_variance < 0.01:  # やや均等
                continuity_score = 3.0
            else:  # 初期集中型
                continuity_score = 1.0
        else:
            continuity_score = 0.0
    else:
        continuity_score = 0.0

    # 総合スコア
    literature_score = (agglom_score + firm_dispersion_score +
                       human_capital_score + bidirectional_score + continuity_score)

    return {
        'literature_compliance_score': float(min(30.0, literature_score)),
        'agglomeration_quality': float(agglom_score),
        'firm_dispersion': float(firm_dispersion_score),
        'human_capital_investment': float(human_capital_score),
        'bidirectional_mobility': float(bidirectional_score),
        'policy_continuity': float(continuity_score),
    }


def aggregate_metrics_fn(results: list) -> dict:
    """
    複数実行の集約

    Note: run_shinka_eval passes only results list.
    We need to get config/kwargs from results themselves.
    """
    if not results:
        return {'combined_score': 0.0, 'error': 'No results to aggregate'}

    detailed_metrics = []
    combined_scores = []

    # Extract config from first result (all runs have same config)
    # For this evaluator, we compute metrics from result dict directly
    for idx, result in enumerate(results):
        # compute_metrics expects (result, kwargs, config) but we'll simplify
        # since we're computing from result dict which has all needed info
        metrics = compute_metrics_from_result(result)
        detailed_metrics.append(metrics)
        combined_scores.append(metrics.get('combined_score', 0.0))

    aggregated = {
        'combined_score': float(np.mean(combined_scores)),
        'std_score': float(np.std(combined_scores)),
        'num_runs': len(combined_scores),
        'all_runs': detailed_metrics,
    }

    # Provide a representative policy summary for easy inspection.
    if detailed_metrics:
        aggregated['policy_summary_example'] = detailed_metrics[0].get('policy_summary', {})
        aggregated['selected_cities_example'] = detailed_metrics[0].get('selected_cities', [])

    return aggregated


def compute_metrics_from_result(result: dict) -> dict:
    """
    Simplified metrics computation that works directly from result dict.
    Used by aggregate_metrics_fn which doesn't have access to kwargs/config.
    """
    states = result.get('states', [])
    if not states:
        return {'combined_score': 0.0, 'error': 'No states found'}

    initial = states[0]
    final = states[-1]

    # Tokyo人口シェア変化
    tokyo_share_change = final['tokyo_population'] / final['total_population'] - \
                        initial['tokyo_population'] / initial['total_population']

    # 第2・第3都市の人口シェア合計
    multi_polarization = 0.0
    for city in final.get('candidate_cities', []):
        if city.get('is_selected_secondary') or city.get('is_selected_tertiary'):
            multi_polarization += city['population'] / final['total_population']

    # GDP成長率
    initial_gdp_pc = initial['total_gdp'] / initial['total_population']
    final_gdp_pc = final['total_gdp'] / final['total_population']
    gdp_growth_annual = (final_gdp_pc / initial_gdp_pc) ** (1/30) - 1

    # 政策費用対効果
    total_cost = final.get('total_policy_cost', 0.0)
    gdp_gain = (final['total_gdp'] - initial['total_gdp']) / 1e12
    cost_benefit = gdp_gain / total_cost if total_cost > 0 else 0.0

    # 総合スコア（New Core Growth + 文献適合度）
    lit_metrics = evaluate_literature_compliance(states)
    literature_score = lit_metrics['literature_compliance_score']

    growth_ratios = []
    if initial.get('tokyo_gdp') and final.get('tokyo_gdp'):
        growth_ratios.append(final['tokyo_gdp'] / initial['tokyo_gdp'])

    initial_city_map = {
        c.get('name'): c for c in initial.get('candidate_cities', [])
        if c.get('name')
    }
    for city in final.get('candidate_cities', []):
        name = city.get('name')
        if not name:
            continue
        init_city = initial_city_map.get(name)
        if not init_city:
            continue
        init_gdp = init_city.get('gdp', 0)
        final_gdp = city.get('gdp', 0)
        if init_gdp > 0:
            growth_ratios.append(final_gdp / init_gdp)

    new_core_growth_index = float(np.mean(growth_ratios)) if growth_ratios else 0.0
    new_core_growth_score = min(1.0, new_core_growth_index / 5.0) * 50.0
    literature_score_scaled = (literature_score / 30.0) * 50.0

    combined_score = new_core_growth_score + literature_score_scaled

    # Output policy details for inspection (best-effort).
    policy_summary = result.get('policy_summary', {}) if isinstance(result, dict) else {}
    selected_cities = policy_summary.get('selected_cities', [])
    if not selected_cities:
        selected_cities = [
            {
                'name': c.get('name'),
                'population': c.get('population'),
                'share': (c.get('population', 0) / final.get('total_population', 1)),
                'role': 'secondary' if c.get('is_selected_secondary') else 'tertiary',
            }
            for c in final.get('candidate_cities', [])
            if c.get('is_selected_secondary') or c.get('is_selected_tertiary')
        ]

    return {
        'combined_score': float(max(0, min(100, combined_score))),
        'tokyo_share_change': float(tokyo_share_change),
        'multi_polarization_index': float(multi_polarization),
        'new_core_growth_index': float(new_core_growth_index),
        'new_core_growth_score': float(new_core_growth_score),
        'literature_score_scaled': float(literature_score_scaled),
        **lit_metrics,  # 文献評価の詳細
        'gdp_growth_rate_annual': float(gdp_growth_annual),
        'policy_cost_trillion': float(total_cost),
        'cost_benefit_ratio': float(cost_benefit),
        'cost_eff_score': 0.0,
        'final_secondary_city': result.get('final_secondary_city', ''),
        'final_tertiary_city': result.get('final_tertiary_city', ''),
        'selected_cities': selected_cities,
        'policy_summary': policy_summary,
    }


def main():
    parser = argparse.ArgumentParser(description='Phase 2 Multi-City Evaluation')
    parser.add_argument('--program_path', type=str, required=True)
    parser.add_argument('--results_dir', type=str, required=True)
    args = parser.parse_args()

    # Config読み込み
    config_path = Path(__file__).parent.parent / "config" / "ph2_tokyo_simulation_v2.yaml"
    config = OmegaConf.load(config_path)
    config = OmegaConf.to_container(config, resolve=True)

    # モデルタイプ取得（環境変数 > config の順で優先）
    model_type = (
        os.getenv('TOKYO_SIM_MODEL_TYPE')
        or os.getenv('SHINKA_MODEL_TYPE')
        or config.get('task_config', {}).get('model_type', 'krugman')
    )
    num_runs = config.get('task_config', {}).get('num_runs', 3)
    data_dir = config.get('task_config', {}).get('data_dir', 'data')

    # 初期データ
    initial_data = load_initial_data(data_dir)

    # 評価実行
    def get_kwargs(run_idx: int) -> dict:
        """各実行のkwargsを返す"""
        return {
            'initial_data': initial_data,
            'config': config,
            'model_type': model_type,
        }

    metrics, correct, err = run_shinka_eval(
        program_path=args.program_path,
        results_dir=args.results_dir,
        experiment_fn_name="run_experiment",
        num_runs=num_runs,
        get_experiment_kwargs=get_kwargs,
        aggregate_metrics_fn=aggregate_metrics_fn,
    )

    results = {
        'correct': correct,
        'error': err,
        **metrics
    }

    print(f"\n{'='*60}")
    print(f"Phase 2 Evaluation: {'✓ SUCCESS' if results.get('correct') else '✗ FAILED'}")
    print(f"{'='*60}")
    print(f"Combined Score: {results.get('combined_score', 0.0):.2f}/100")
    print(f"{'='*60}\n")

    return 0 if results.get('correct') else 1


if __name__ == '__main__':
    sys.exit(main())
