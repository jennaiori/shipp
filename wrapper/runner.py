# runner.py

import time
import warnings
import pandas as pd
import os
import numpy as np

from auxiliary_functions import (
    load_env_signal,
    load_price_from_csv,
    build_production,
    build_storage,
    get_profile,
    BETA_OBJ_DEFAULT,
    plot_dispatch,
    plot_pareto,
    build_summary,
)
from shipp.components import Storage
from shipp.timeseries import TimeSeries
from shipp.kernel_sizing import (
    build_sizing_model,
    solve_sizing_SOO,
    solve_sizing_MOO,
    solve_sizing_MGA,
)


def run_case(case):
    """Run a sizing/dispatch case with the configured method.

    Args:
        case (dict): nested case description with 'scenario', 'techs',
            and 'technical' levels. ``technical['method']`` selects
            'SOO' or 'weighted_sum' (default 'SOO').

    Returns:
        (sols, summaries). ``sols`` is the list of solution dicts from
        the kernel; ``summaries`` is the matching list from
        ``build_summary``.
    """
    sc = case['scenario']
    tx = case['techs']
    tn = case['technical']
    verbose = tn.get('verbose', True)

    mode = tn['mode']
    if mode not in ('economic', 'environmental'):
        raise ValueError(
            "mode must be 'economic' or 'environmental', got '{}'".format(
                mode))
    method = tn.get('method', 'SOO')
    if method not in ('SOO', 'weighted_sum', 'augmecon', 'sweep', 'mga'):
        raise ValueError(
            "method must be 'SOO', 'weighted_sum', 'augmecon', 'sweep' "
            "or 'mga', got '{}'".format(method))
    pv_source = tn.get('pv_weather_source', 'pvgis')
    if pv_source not in ('pvgis', 'openmeteo'):
        raise ValueError(
            "pv_weather_source must be 'pvgis' or 'openmeteo', got '{}'".format(
                pv_source))
    
    year = sc['year']
    dt = sc.get('dt', 1.0)
    n_year = sc['n_year']

    p1_spec = tx['prod1']
    p2_spec = tx['prod2']
    s1_spec = tx['stor1']
    s2_spec = tx['stor2']

    if verbose:
        print("Generating profiles...", end=" ", flush=True)
    t = time.perf_counter()
    prod1_ts = get_profile(p1_spec, sc, tx, tn)
    prod2_ts = get_profile(p2_spec, sc, tx, tn)
    if verbose:
        print("{:.2f} s".format(time.perf_counter() - t))

    if verbose:
        print("Loading prices...", end=" ", flush=True)
    t = time.perf_counter()
    price_eco = load_price_from_csv(
        sc['price_iso3'], year, sc['price_csv'])

    env_source = tn.get('env_price_source', 'mdf')
    price_env = load_env_signal(env_source, tx['env_csv'], year)

    n = len(price_eco.data)
    hours_in_year = float(n)  # stub: replace with calendar-based value
                              # if sub/supra-year horizons are allowed
    assert len(price_env.data) == n, (
        "price_env length {} != price_eco length {}".format(
            len(price_env.data), n))
    assert len(prod1_ts.data) >= n, (
        "prod1 profile length {} < n {}".format(len(prod1_ts.data), n))
    assert len(prod2_ts.data) >= n, (
        "prod2 profile length {} < n {}".format(len(prod2_ts.data), n))

    prod1_ts = TimeSeries(prod1_ts.data[:n], dt)
    prod2_ts = TimeSeries(prod2_ts.data[:n], dt)
    price_eco = TimeSeries(price_eco.data[:n], dt)
    price_env = TimeSeries(price_env.data[:n], dt)
    if verbose:
        print("{:.2f} s".format(time.perf_counter() - t))

    if verbose:
        print("Building assets...", end=" ", flush=True)
    t = time.perf_counter()
    (prod1, annual_eco_p1, annual_env_p1,
     capex_eco_p1, capex_env_p1) = build_production(
        p1_spec['name'], tn['mode'], tx['params_json'], tx['costs_csv'],
        tx['emissions_csv'], tx['inflation_csv'], year,
        p1_spec['costs_year'], prod1_ts, n_year)
    (prod2, annual_eco_p2, annual_env_p2,
     capex_eco_p2, capex_env_p2) = build_production(
        p2_spec['name'], tn['mode'], tx['params_json'], tx['costs_csv'],
        tx['emissions_csv'], tx['inflation_csv'], year,
        p2_spec['costs_year'], prod2_ts, n_year)

    if s1_spec['name'] is None:
        stor1 = Storage(
            e_cap=0, p_cap=0, eff_in=1.0, eff_out=1.0,
            p_cost_economic=0.0, p_cost_environmental=0.0,
            e_cost_economic=0.0, e_cost_environmental=0.0,
            opex_fix_economic=0.0, opex_fix_environmental=0.0,
            opex_var_economic=0.0, opex_var_environmental=0.0,
            duration=1.0)
        annual_eco_s1 = 0.0
        annual_env_s1 = 0.0
        capex_eco_s1 = 0.0
        capex_env_s1 = 0.0
    else:
        (stor1, annual_eco_s1, annual_env_s1,
         capex_eco_s1, capex_env_s1) = build_storage(
            s1_spec['name'], tn['mode'], tx['params_json'], tx['costs_csv'],
            tx['emissions_csv'], tx['inflation_csv'], year,
            s1_spec['costs_year'], n_year)

    if s2_spec['name'] is None:
        stor2 = Storage(
            e_cap=0, p_cap=0, eff_in=1.0, eff_out=1.0,
            p_cost_economic=0.0, p_cost_environmental=0.0,
            e_cost_economic=0.0, e_cost_environmental=0.0,
            opex_fix_economic=0.0, opex_fix_environmental=0.0,
            opex_var_economic=0.0, opex_var_environmental=0.0,
            duration=1.0)
        annual_eco_s2 = 0.0
        annual_env_s2 = 0.0
        capex_eco_s2 = 0.0
        capex_env_s2 = 0.0
    else:
        (stor2, annual_eco_s2, annual_env_s2,
         capex_eco_s2, capex_env_s2) = build_storage(
            s2_spec['name'], tn['mode'], tx['params_json'], tx['costs_csv'],
            tx['emissions_csv'], tx['inflation_csv'], year,
            s2_spec['costs_year'], n_year)

    annual_cost_eco = {
        'prod1': annual_eco_p1, 'prod2': annual_eco_p2,
        'stor1': annual_eco_s1, 'stor2': annual_eco_s2,
    }
    annual_cost_env = {
        'prod1': annual_env_p1, 'prod2': annual_env_p2,
        'stor1': annual_env_s1, 'stor2': annual_env_s2,
    }
    capex_nominal_eco = {
        'prod1': capex_eco_p1, 'prod2': capex_eco_p2,
        'stor1': capex_eco_s1, 'stor2': capex_eco_s2,
    }
    capex_nominal_env = {
        'prod1': capex_env_p1, 'prod2': capex_env_p2,
        'stor1': capex_env_s1, 'stor2': capex_env_s2,
    }
    opex_eco = {'prod1': prod1.opex_fix_economic,
                'prod2': prod2.opex_fix_economic,
                'stor1': stor1.opex_fix_economic,
                'stor2': stor2.opex_fix_economic}

    nominal_costs = {
        'prod1':   capex_nominal_eco['prod1'],
        'prod2':   capex_nominal_eco['prod2'],
        'stor1_p': 0.0,
        'stor1_e': capex_nominal_eco['stor1'],
        'stor2_p': 0.0,
        'stor2_e': capex_nominal_eco['stor2'],
    }

    budget = sc.get('budget')
    if budget is not None:
        tol = tn.get('budget_tol', 1e-4)
        i_max = budget * (1 + tol)
        i_min = budget * (1 - tol)
    else:
        i_max = None
        i_min = None

    if verbose:
        print("{:.2f} s".format(time.perf_counter() - t))

    if method != 'sweep' and method != 'mga':
        if verbose:
            print("Building model...", end=" ", flush=True)
        t = time.perf_counter()
        model, meta = build_sizing_model(
            price_eco=price_eco, price_env=price_env,
            prod1=prod1, prod2=prod2,
            prof1_unit=prod1_ts, prof2_unit=prod2_ts,
            stor1=stor1, stor2=stor2,
            discount_rate_eco=sc['discount_rate'],
            discount_rate_env=0.0,
            n_year=n_year,
            p_grid_max=sc['p_grid_max'], n=n,
            i_max=i_max, i_min=i_min,
            nominal_costs=nominal_costs,
            beta_obj=tn.get('beta_obj', BETA_OBJ_DEFAULT),
            hours_in_year=hours_in_year,
            options=dict(
                name_solver=tn.get('name_solver', 'gurobi'),
                formulation=tn.get('formulation', 'milp')),
        )
        if verbose:
            print("{:.2f} s".format(time.perf_counter() - t))

    if verbose:
        print("Running {}...".format(method), end=" ", flush=True)
    t = time.perf_counter()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        if method == 'SOO':
            sol = solve_sizing_SOO(model, meta, dimension=mode)
            sols = [sol]
        elif method == 'sweep':
            # Grid axes: None means the axis is not swept.
            if tn['sweep']['p_grid_max'] is None:
                p_vals = [None]
            else:
                s = tn['sweep']['p_grid_max']
                p_vals = list(np.arange(
                    s['min'], s['max'] + s['step'] / 2, s['step']))
            if tn['sweep']['budget'] is None:
                b_vals = [None]
            else:
                s = tn['sweep']['budget']
                b_vals = list(np.arange(
                    s['min'], s['max'] + s['step'] / 2, s['step']))

            tol = tn.get('budget_tol', 1e-4)
            sols = []
            for p_g in p_vals:
                for b in b_vals:
                    # Rebuild the model with the swept constraint values.
                    i_max_s = b * (1 + tol) if b is not None else None
                    i_min_s = b * (1 - tol) if b is not None else None
                    m_s, meta_s = build_sizing_model(
                        price_eco=price_eco,
                        price_env=price_env,
                        prod1=prod1, prod2=prod2,
                        prof1_unit=prod1_ts, prof2_unit=prod2_ts,
                        stor1=stor1, stor2=stor2,
                        discount_rate_eco=sc['discount_rate'],
                        discount_rate_env=0.0,
                        n_year=n_year,
                        p_grid_max=p_g, n=n,
                        i_max=i_max_s, i_min=i_min_s,
                        nominal_costs=nominal_costs,
                        hours_in_year=hours_in_year,
                        beta_obj=tn.get('beta_obj', BETA_OBJ_DEFAULT),
                        options=dict(
                            name_solver=tn.get('name_solver', 'gurobi'),
                            formulation=tn.get('formulation', 'milp'),
                            verbose=False),
                    )
                    if verbose:
                        print("  p_grid_max={} budget={}".format(p_g, b),
                              end=" ", flush=True)
                    t_s = time.perf_counter()
                    sol = solve_sizing_SOO(m_s, meta_s, dimension=mode)
                    if verbose:
                        print("{:.2f} s".format(time.perf_counter() - t_s))
                    sol['p_grid_max'] = p_g
                    sol['budget'] = b
                    sols.append(sol)
        elif method == 'mga':
            if tn['sweep']['budget'] is None:
                raise ValueError(
                    "method='mga' needs technical['sweep']['budget'] "
                    "to anchor via a budget sweep.")

            s = tn['sweep']['budget']
            b_vals = list(np.arange(
                s['min'], s['max'] + s['step'] / 2, s['step']))
            b_tol = tn.get('budget_tol', 1e-4)

            best = None  # (ratio, budget, os_result, J_eco, capex)
            for b in b_vals:
                i_max_s = b * (1 + b_tol)
                i_min_s = b * (1 - b_tol)
                m_s, meta_s = build_sizing_model(
                    price_eco=price_eco, price_env=price_env,
                    prod1=prod1, prod2=prod2,
                    prof1_unit=prod1_ts, prof2_unit=prod2_ts,
                    stor1=stor1, stor2=stor2,
                    discount_rate_eco=sc['discount_rate'],
                    discount_rate_env=0.0,
                    n_year=n_year,
                    p_grid_max=sc['p_grid_max'], n=n,
                    i_max=i_max_s, i_min=i_min_s,
                    hours_in_year=hours_in_year,
                    nominal_costs=nominal_costs,
                    beta_obj=tn.get('beta_obj', BETA_OBJ_DEFAULT),
                    options=dict(
                        name_solver=tn.get('name_solver', 'gurobi'),
                        formulation=tn.get('formulation', 'milp'),
                        verbose=False),
                )
                if verbose:
                    print("  budget={:.4g}".format(b),
                          end=" ", flush=True)
                sol_s = solve_sizing_SOO(m_s, meta_s, dimension='economic')
                J_eco = sol_s['objectives']['economic']
                summary_s = build_summary(
                    mode=mode, tn=tn,
                    os_result=sol['os_result'],
                    prod1_ts=prod1_ts, prod2_ts=prod2_ts,
                    price_eco=price_eco, price_env=price_env,
                    annual_cost_eco=annual_cost_eco,
                    annual_cost_env=annual_cost_env,
                    opex_eco=opex_eco,
                    capex_nominal_eco=capex_nominal_eco,
                    capex_nominal_env=capex_nominal_env,
                    discount_rate_eco=sc['discount_rate'],
                    discount_rate_env=0.0,
                    n_year=n_year,
                    t_wall=t_wall, caught=caught,
                    p_grid_max=sc['p_grid_max'],
                    hours_in_year=hours_in_year,
                )
                capex = summary_s['nominal_capex_meur'] * 1e6
                ratio = J_eco / capex if capex > 0 else float('-inf')
                if verbose:
                    print("J={:.4g}  C={:.4g}  ratio={:.6g}".format(
                        J_eco, capex, ratio))
                if best is None or ratio > best[0] + 1e-12:
                    best = (ratio, b, sol_s['os_result'], J_eco, capex)
                elif abs(ratio - best[0]) <= 1e-12 and b > best[1]:
                    best = (ratio, b, sol_s['os_result'], J_eco, capex)

            if best is None:
                raise RuntimeError(
                    "MGA anchor sweep found no feasible budget.")
            _, b_win, anchor_os, J_anchor, capex_anchor = best
            if verbose:
                print("Anchor: budget={:.4g}  r_star={:.6g}  J={:.4g}"
                      .format(b_win, J_anchor / capex_anchor, J_anchor))

            # rebuild at the winning budget so C1/C2 sit on a clean model
            model, meta = build_sizing_model(
                price_eco=price_eco, price_env=price_env,
                prod1=prod1, prod2=prod2,
                prof1_unit=prod1_ts, prof2_unit=prod2_ts,
                stor1=stor1, stor2=stor2,
                discount_rate_eco=sc['discount_rate'],
                discount_rate_env=0.0,
                n_year=n_year,
                p_grid_max=sc['p_grid_max'], n=n,
                i_max=None, i_min=None,
                hours_in_year=hours_in_year,
                nominal_costs=nominal_costs,
                beta_obj=tn.get('beta_obj', BETA_OBJ_DEFAULT),
                options=dict(
                    name_solver=tn.get('name_solver', 'gurobi'),
                    formulation=tn.get('formulation', 'milp')),
            )

            sols = solve_sizing_MGA(
                model, meta, nominal_costs,
                eps=tn.get('eps', 0.1),
                alpha=tn.get('alpha', 1.0),
                max_mga_iter=tn.get('max_mga_iter', 100),
                angle_tol=tn.get('angle_tol', 5.0),
                growth_tol=tn.get('growth_tol', 1e-4),
                anchor={'os_result': anchor_os,
                        'J_eco': J_anchor,
                        'capex': capex_anchor},
                verbose=verbose,
            )
            sols[0]['budget'] = b_win
        else:
            sols = solve_sizing_MOO(
                model, meta, method=method,
                weights=tn.get('weight_sweep'),
                n_points=tn.get('n_points', 11),
                eps=tn.get('epsilon', 1e-4),
                grid=mode,
                verbose=verbose)
    t_wall = time.perf_counter() - t
    if verbose:
        print("{:.2f} s".format(t_wall))

    summaries = []
    for sol in sols:
        if method == 'mga' and not sol['mga_feasible']:
            summaries.append({
                'method': 'mga',
                'dimension': mode,
                'mga_role': sol['mga_role'],
                'mga_feasible': False,
                'mga_direction': str(list(sol['mga_direction'])),
                'mga_infeasible_reason': sol['mga_infeasible_reason'],
                'r_star': sol['r_star'],
                'J_ratio': sol['J_ratio'],
                'objectives': sol['objectives'],
                'feed_in_gwh': None,
                'grid_cf': None,
                'baseload_mw': None,
                'baseload_frac': None,
            })
            continue

        summary = build_summary(
            mode=mode, tn=tn,
            os_result=sol['os_result'],
            prod1_ts=prod1_ts, prod2_ts=prod2_ts,
            price_eco=price_eco, price_env=price_env,
            annual_cost_eco=annual_cost_eco,
            annual_cost_env=annual_cost_env,
            opex_eco=opex_eco,
            capex_nominal_eco=capex_nominal_eco,
            capex_nominal_env=capex_nominal_env,
            discount_rate_eco=sc['discount_rate'],
            discount_rate_env=0.0,
            n_year=n_year,
            t_wall=t_wall, caught=caught,
            p_grid_max=sc['p_grid_max'],
            hours_in_year=hours_in_year,
        )
        summary['method'] = sol['method']
        summary['dimension'] = sol.get('dimension', mode)
        if method == 'sweep':
            summary['p_grid_max'] = sol['p_grid_max']
            summary['budget'] = sol['budget']
        if 'weight' in sol:
            summary['weight'] = sol['weight']
        if method == 'mga':
            summary['mga_role'] = sol['mga_role']
            summary['mga_feasible'] = True
            summary['mga_direction'] = (
                str(list(sol['mga_direction']))
                if sol['mga_direction'] is not None else None)
            summary['mga_infeasible_reason'] = None
            summary['r_star'] = sol['r_star']
            summary['J_ratio'] = sol['J_ratio']
            if sol['mga_role'] == 'anchor':
                summary['budget'] = sol['budget']
        summary['objectives'] = sol['objectives']
        summaries.append(summary)

    if tn.get('plot_dispatch', False) and method == 'SOO':
        start_dt = pd.Timestamp(
            "{}-01-01 00:00".format(year), tz='UTC').tz_localize(None)
        price_label = ('Price [EUR/MWh]' if mode == 'economic'
                       else 'MEF [kgCO2e/MWh]')
        price_series = price_eco if mode == 'economic' else price_env
        plot_dispatch(
            sols[0]['os_result'],
            price=price_series.data,
            grid_cap=sc['p_grid_max'],
            h_start=24 * 59, h_end=24 * 66+1,
            title="{} SOO dispatch".format(mode.capitalize()),
            max_points=8760,
            start_datetime=start_dt,
            price_label=price_label,
        )

    return sols, summaries


if __name__ == '__main__':
    case = {
        'scenario': {
            'lat': 52.3, 'lon': 5.3,
            'price_iso3': 'NLD', 'year': 2024,
            'price_csv': 'ember_prices.csv',
            'p_grid_max': 300,
            'budget': None,
            'n_year': 25,
            'discount_rate': 0.07,
        },
        'techs': {
            'params_json': 'technology_parameters.json',
            'costs_csv': 'technology_costs.csv',
            'emissions_csv': 'technology_emissions.csv',
            'inflation_csv': 'inflation.csv',
            'env_csv': 'nl_2021_2025_carbon_grid_signals.csv',
            'prod1': {'name': 'wind', 'costs_year': 2020},
            'prod2': {'name': 'pv',   'costs_year': 2025},
            'stor1': {'name': 'lfp',  'costs_year': 2020},
            'stor2': {'name': None,   'costs_year': 2020},
        },
        'technical': {
            'mode': 'economic',
            'method': 'SOO',
            'env_price_source': 'moer',
            'token': '96e53647b34ef4fb37b6958e9285eff9938ad7ce',
            'pv_weather_source': 'openmeteo',
            'budget_tol': 1e-4,
            'formulation': 'milp',
            'name_solver': 'gurobi',
            'beta_obj': BETA_OBJ_DEFAULT,
            'verbose': True,
            'plot_dispatch': True,
            'weight_sweep': [0.0, 0.01, 0.025, 0.035, 0.055, 0.075, 0.1, 0.125, 0.16, 0.2, 0.25, 0.32, 0.4, 0.5, 0.6, 0.8, 1.0],
            'epsilon': 1e-4,
            'n_points': 8,
            'sweep': {
                'p_grid_max': {'min': 300, 'max': 300, 'step': 25},
                'budget':     {'min': 410e6, 'max': 450e6, 'step': 2e6},
            },
            'eps': 0.1,           # MGA slack for NPV/CAPEX ratio
            'alpha': 1.0,         # MGA floor for NPV
            'max_mga_iter': 100,  # total MGA direction solves
            'angle_tol': 2.0,     # deg; min separation between facet normals
            'growth_tol': 1e-3,   # relative; stop when hull growth stalls
        },
    }
    sols, summaries = run_case(case)

    output_dir = 'outputs'
    os.makedirs(output_dir, exist_ok=True)
    df = pd.DataFrame(summaries)
    summary_path = os.path.join(
        output_dir, "summary_{}.csv".format(case['technical']['method']))
    df.to_csv(summary_path, index=False)    

    if case['technical']['method'] in ('weighted_sum', 'augmecon'):
        path = plot_pareto(
            sols,
            mode=case['technical']['mode'],
            output_dir=output_dir,
            filename='pareto_{}.png'.format(
                case['technical']['method']),
        )

    for s in summaries:
        obj = s.get('objectives') or {}
        env_val = obj.get('environmental')
        env_str = ("{:.4g}".format(env_val)
                   if env_val is not None else "n/a")
        print("method={}  weight={}  J_eco={}  J_env={}".format(
            s['method'],
            s.get('weight', 'n/a'),
            ("{:.4g}".format(obj['economic'])
             if obj.get('economic') is not None else "n/a"),
            env_str))
        if s['method'] == 'SOO':
            print("-" * 40)
            for k, v in s.items():
                print(f"{k:>24}: {v}")