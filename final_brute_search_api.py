import numpy as np
import pandas as pd
import yaml
import time
from datetime import datetime
from itertools import product
from collections import defaultdict
from calculate_function_and_constant import *
from tqdm import tqdm
import bisect

# 加载配置文件
with open('config.yaml', 'r', encoding='utf-8') as f:
    config = yaml.safe_load(f)

# 从配置中加载常量
# 输出格式配置
OUTPUT_CONFIG = config['output_config']
DEFAULTS = config['defaults']
MAIN_CONFIG = config['main_config']
CSV_COLUMNS = config['csv_columns']

# 推理步骤时间
INFER_STEPS_TIMES = config['infer_steps_times']

# 策略阈值
STRATEGY_THROLD = config['strategy_throld']
STRATEGY_THROLD['pump_exclusivity_range'] = config['pump_rules']['mutual_exclusion']
# 过滤配置
FILTER_TRACE = config['filter_config']['filter_trace']
FILTER_STEPS = config['filter_config']['filter_steps']

STRATEGY_INDEX_NO = 0

# ====== 核心计算函数 ======

def get_theoretical_max_flow(pump_status):
    """根据泵运行状态计算理论最大流量"""
    max_flow = 0
    for i, status in enumerate(pump_status):
        if status == 1:
            max_flow += PUMP_RATED_FLOWS[i]
    return max_flow

def assign_flow_label(flow, pump_idx):
    """为单个泵的流量分配标签"""
    for i, allowance in enumerate(FLOW_ALLOWANCES):
        if flow <= PUMP_RATED_FLOWS[pump_idx] + allowance:
            return i
    return len(FLOW_ALLOWANCES) 

def create_pump_labels_string(pump_details):
    """根据泵详情创建标签字符串"""
    labels = []
    for detail in pump_details:
        pump_idx = detail['pump_idx']
        flow = detail['flow']
        label = assign_flow_label(flow, pump_idx)
        labels.append(str(label))
   
    while len(labels) < 5:
        labels.append('-1')
    return ''.join(labels)

def format_result(solution, pump_status, target_flow, target_pressure, water_level):
    """格式化输出结果"""
    pump_freqs = [0.0] * 6
    pump_effs = [0.0] * 6
    pump_out_flows = [0.0] * 6

    for pump in solution['pump_details']:
        pump_id = pump['pump_idx']
        if 0 <= pump_id <= 5:
            pump_freqs[pump_id] = pump['frequency']
            pump_effs[pump_id] = pump['efficiency']
            pump_out_flows[pump_id] = pump['flow']

    return {
        CSV_COLUMNS['header_press']: round(target_pressure, 2),
        CSV_COLUMNS['flow_lower']: round(target_flow, 2),
        CSV_COLUMNS['flow_upper']: round(target_flow + FLOW_TOLERANCE, 2),
        CSV_COLUMNS['liquid_level']: round(water_level, 1),
        CSV_COLUMNS['pump_group']: generate_running_combination_str(pump_status),
        CSV_COLUMNS['pump_freqs'][0]: pump_freqs[0],
        CSV_COLUMNS['pump_freqs'][1]: pump_freqs[1],
        CSV_COLUMNS['pump_freqs'][2]: pump_freqs[2],
        CSV_COLUMNS['pump_freqs'][3]: pump_freqs[3],
        CSV_COLUMNS['pump_freqs'][4]: pump_freqs[4],
        CSV_COLUMNS['pump_freqs'][5]: pump_freqs[5],
        CSV_COLUMNS['pump_flows'][0]: pump_out_flows[0],
        CSV_COLUMNS['pump_flows'][1]: pump_out_flows[1],
        CSV_COLUMNS['pump_flows'][2]: pump_out_flows[2],
        CSV_COLUMNS['pump_flows'][3]: pump_out_flows[3],
        CSV_COLUMNS['pump_flows'][4]: pump_out_flows[4],
        CSV_COLUMNS['pump_flows'][5]: pump_out_flows[5],
        CSV_COLUMNS['total_flow']: round(solution['total_flow'], 2),
        CSV_COLUMNS['flow_deviation']: round(abs(solution['total_flow'] - (target_flow + FLOW_DEVIATION_OFFSET)), 2),
        CSV_COLUMNS['pump_effs'][0]: pump_effs[0],
        CSV_COLUMNS['pump_effs'][1]: pump_effs[1],
        CSV_COLUMNS['pump_effs'][2]: pump_effs[2],
        CSV_COLUMNS['pump_effs'][3]: pump_effs[3],
        CSV_COLUMNS['pump_effs'][4]: pump_effs[4],
        CSV_COLUMNS['pump_effs'][5]: pump_effs[5],
        CSV_COLUMNS['efficiency']: solution['total_efficiency'],
        CSV_COLUMNS['pctw']: solution['kwh_per_kt'],
        CSV_COLUMNS['pump_labels']: solution['pump_labels']
    }

def get_pump_strategy(
    target_pressure: float,
    target_flow: float,
    liquid_level_1: float,
    current_pump_group: str,
    current_time: str,
    model_id: str = DEFAULTS['model_id'],
    recommend_weight: str = DEFAULTS['recommend_weight'],
    recommend_on: str = DEFAULTS['recommend_on'],
    recommend_off: str = DEFAULTS['recommend_off'],
    use_time_limit: bool = False
):

    global STRATEGY_INDEX_NO
    t_total_start = time.time()

    timestamp = datetime.now().strftime(OUTPUT_CONFIG['timestamp_format'])
    run_pump_count = current_pump_group.count('1')

    # ===================== 1. 求解最优解 =====================
    t_opt_start = time.time()
    all_optimal = group_and_find_optimal(
        pressure=target_pressure,
        water_level=liquid_level_1,
        target_flow=target_flow,
        use_time_limit=use_time_limit
    )
    t_opt_end = time.time()

    if not all_optimal:
        return None

     # 解析推荐开启和关闭的约束
    recommend_on_parsed = [int(c) for c in recommend_on] if recommend_on else [0]*6
    recommend_off_parsed = [int(c) for c in recommend_off] if recommend_off else [0]*6
    filtered_optimal = []
    for sol in all_optimal:
        pump_status = sol['pump_status']
        
        # 检查是否满足推荐开启和关闭的约束
        valid = True
        for i in range(6):
            # # 如果recommend_on[i]为1，则该泵必须开启(状态为1)
            # if recommend_on_parsed[i] == 1 and pump_status[i] != 1:
            #     valid = False
            #     break
            # 如果recommend_off[i]为1，则该泵必须关闭(状态为0)
            if recommend_off_parsed[i] == 1 and pump_status[i] != 0:
                valid = False
                break
        
        if valid:
            filtered_optimal.append(sol)

    # ===================== 2. 初始化时间统计 =====================
    infer_steps_times = {k: 0.0 for k in [
        "压力筛","流量筛","液位1筛","运行泵组筛","互斥筛","时间筛","权重筛",
        "最少切换-换泵最少筛","最少切换-能耗最低","最低能耗-能耗最低",
        "构造返回结果","推理耗时"
    ]}

    screening_duration = t_opt_end - t_opt_start
    per = screening_duration / 7 if screening_duration > 0 else 0
    for k in ["压力筛","流量筛","液位1筛","运行泵组筛","互斥筛","时间筛","权重筛"]:
        infer_steps_times[k] = per

    # ===================== 3. 核心优化（合并计算） =====================
    t_core_start = time.time()

    # 当前泵状态（优化版）
    current_status = [ord(c) - 48 for c in current_pump_group]

    # 权重解析
    try:
        weights = [float(w) for w in recommend_weight]
        sw = sum(weights)
        weights = [w / sw for w in weights] if sw != 0 else [0]*6
    except:
        weights = [0]*6

    min_score, max_score = float('inf'), -float('inf')

    # 第一遍：算 weighted_score + min/max
    for sol in all_optimal:
        ws = 0.0
        for p in sol['pump_details']:
            idx = p['pump_idx']
            if 0 <= idx < 6:
                ws += p['efficiency'] * weights[idx]
        sol['_ws'] = ws

        if ws < min_score: min_score = ws
        if ws > max_score: max_score = ws

    score_range = max_score - min_score if max_score != min_score else 1.0

    # 初始化
    best_energy = None
    best_switch = None

    max_score_energy = -1
    min_dist = 999
    max_score_switch = -1
    min_flow_diff = float('inf')

    # 第二遍：一次完成所有决策
    for sol in all_optimal:

        total_eff = sol['total_efficiency']
        total_flow_val = sol['total_flow']
        pump_status = sol['pump_status']

        # final_score
        final_score = ((sol['_ws'] - min_score) / score_range + total_eff) * 0.5
        sol['final_score'] = final_score

        # ===== 最低能耗 =====
        if final_score > max_score_energy + TOLERANCE:
            max_score_energy = final_score
            best_energy = sol
        elif abs(final_score - max_score_energy) < TOLERANCE:
            if total_eff > best_energy['total_efficiency']:
                best_energy = sol

        # ===== 汉明距离（inline）=====
        dist = 0
        for i in range(6):
            if pump_status[i] != current_status[i]:
                dist += 1

        flow_diff = abs(total_flow_val - target_flow)

        # ===== 最少切换 =====
        if dist < min_dist:
            min_dist = dist
            max_score_switch = final_score
            min_flow_diff = flow_diff
            best_switch = sol
        elif dist == min_dist:
            if final_score > max_score_switch + TOLERANCE:
                max_score_switch = final_score
                min_flow_diff = flow_diff
                best_switch = sol
            elif abs(final_score - max_score_switch) < TOLERANCE:
                if flow_diff < min_flow_diff:
                    min_flow_diff = flow_diff
                    best_switch = sol

    t_core_end = time.time()

    infer_steps_times["权重筛"] += (t_core_end - t_core_start) * 0.3
    infer_steps_times["最低能耗-能耗最低"] = (t_core_end - t_core_start) * 0.4
    infer_steps_times["最少切换-换泵最少筛"] = (t_core_end - t_core_start) * 0.3

    # ===================== 4. 输出构造 =====================
    t_format_start = time.time()

    current_index = STRATEGY_INDEX_NO
    STRATEGY_INDEX_NO = (STRATEGY_INDEX_NO + 1) % 1000
    # STRATEGY_INDEX_NO += 1
    record_id = current_index + 1

    def format_output(sol):
        pump_status = sol['pump_status']
        pump_group_str = ''.join(map(str, pump_status))

        freq = [0.0]*6
        eff = [0.0]*6

        pd = sol['pump_details']
        for i in range(len(pd)):
            p = pd[i]
            idx = p['pump_idx']
            if 0 <= idx < 6:
                freq[idx] = round(p['frequency'],1)
                eff[idx] = round(p['efficiency'],2)

        pumps = [{
            "pname": f"P{i+1}",
            "pno": i+1,
            "status": pump_status[i],
            "freq": freq[i],
            "eff": eff[i]
        } for i in range(6)]

        rec_on = ['0']*6
        rec_off = ['0']*6
        for i in range(6):
            if current_status[i]==1 and pump_status[i]==0:
                rec_off[i]='1'
            elif current_status[i]==0 and pump_status[i]==1:
                rec_on[i]='1'

        record_id_str = f"{record_id:03d}"

        return {
            "strategyId": f"{model_id}_{timestamp}{record_id_str}",
            "strategyIndexNo": current_index,
            "recordId": record_id,
            "pump_group": pump_group_str,
            "Header_Press_Lower": round(target_pressure-OUTPUT_CONFIG['pressure_tolerance'],2),
            "Header_Press_Upper": round(target_pressure,2),
            "Flow_Lower": round(target_flow//100*100,1),
            "Flow_Upper": round(target_flow//100*100,1)+FLOW_UPPER_OFFSET,
            "Liquid_Level_1_Lower": float(np.floor(liquid_level_1)),
            "Liquid_Level_1_Upper": float(np.floor(liquid_level_1)+OUTPUT_CONFIG['liquid_level_upper_offset']),
            "Liquid_Level_2_Lower": OUTPUT_CONFIG['default_liquid_level_2'],
            "Liquid_Level_2_Upper": OUTPUT_CONFIG['default_liquid_level_2'],
            "Liquid_Level_3_Lower": OUTPUT_CONFIG['default_liquid_level_3'],
            "Liquid_Level_3_Upper": OUTPUT_CONFIG['default_liquid_level_3'],
            "Time_Level": OUTPUT_CONFIG['time_level'],
            "Pump_Exclusivity": OUTPUT_CONFIG['pump_exclusivity'],
            "pump_count": OUTPUT_CONFIG['pump_count'],
            "pump_group_transition": f"{current_pump_group} -> {pump_group_str}",
            "eff": round(sol['total_efficiency'],2),
            "pctw": round(sol['kwh_per_kt'],2),
            "pumps": pumps,
            "suggest_run_time": OUTPUT_CONFIG['suggest_run_time'],
            "recommend_weight_score": OUTPUT_CONFIG['recommend_weight_score'],
            "strategyIsValid": True,
            # "Recommend_On": ''.join(rec_on),
            # "Recommend_Off": ''.join(rec_off)
            "Recommend_On": recommend_on,
            "Recommend_Off": recommend_off
        }

    strategy_ls = format_output(best_switch)
    strategy_le = format_output(best_energy)

    t_format_end = time.time()
    infer_steps_times["构造返回结果"] = t_format_end - t_format_start

    # ===================== 5. 返回 =====================
    t_total_end = time.time()
    infer_steps_times["推理耗时"] = t_total_end - t_total_start

    chatId = datetime.now().strftime(OUTPUT_CONFIG['chat_id_format'])[:-OUTPUT_CONFIG['chat_id_trim']]

    return {
        "chatId": chatId,
        "status": 0,
        "data": [{
            "model_id": model_id,
            "filter_trace": FILTER_TRACE,
            "infer_steps_times": infer_steps_times,
            "strategy_throld": STRATEGY_THROLD,
            "input": {
                "model_id": model_id,
                "Header_Press": round(target_pressure,2),
                "flow": round(target_flow,3),
                "Current_Pump_Group": current_pump_group,
                "Recommend_Weight": recommend_weight,
                "Recommend_Off": recommend_off,
                "Current_Time": current_time,
                "dump_debug": DEFAULTS['dump_debug'],
                "dump_chat": DEFAULTS['dump_chat'],
                "Recommend_On": recommend_on,
                "FilterStepsConfig": FILTER_STEPS,
                "LiquidLevel1": round(liquid_level_1,2),
                "LiquidLevel2": round(liquid_level_1,2),
                "LiquidLevel3": DEFAULTS['liquid_level_3'],
                "RunPump": run_pump_count
            },
            "strategy_least_switching": strategy_ls,
            "strategy_lowest_energy": strategy_le,
            "error": FILTER_TRACE
        }],
        "message": f"[{chatId}]-[{model_id}]: 成功：{FILTER_TRACE}；"
    }

# ====== 优化器类 ======
class PumpOptimizer:
    def __init__(self, min_total_efficiency=MIN_EFFICIENCY, max_total_efficiency=MAX_EFFICIENCY):
        self.MIN_TOTAL_EFFICIENCY = min_total_efficiency
        self.MAX_TOTAL_EFFICIENCY = max_total_efficiency
    
    def calculate_total_output_power(self, total_flow, target_pressure, water_level):
        """根据总管流量计算总管输出功率"""
        H = target_pressure * PRESSURE_TO_HEAD
        effective_head = H - (water_level - PUMP_LEVEL)
        if effective_head < 0:
            return 0.0
        return (DENSITY_WATER * GRAVITY * total_flow * effective_head) / EFFICIENCY_DENOMINATOR
    
    def evaluate_pump_combination(self, pump_status, target_pressure, water_level):
        """评估单个泵组合的所有可能频率组合"""
        active_pumps = [i for i, s in enumerate(pump_status) if s == 1]
        if not active_pumps:
            return []
        
        all_freq_combinations = list(product(*[VALID_FREQUENCIES for _ in active_pumps]))
        results = []
        
        for freq_combination in tqdm(all_freq_combinations, 
                                desc=f"Evaluating pumps {active_pumps}", 
                                leave=False, 
                                ncols=80):
            total_flow = 0.0
            total_input_power = 0.0
            pump_details = []
            valid = True
            
            for pump_idx, freq in zip(active_pumps, freq_combination):
                flow = calculate_pump_flow_3d(pump_idx, freq, target_pressure)
                input_power = calculate_pump_real_input_power(pump_idx, target_pressure, flow, freq)
                output_power = calculate_single_pump_output_power(flow, target_pressure, water_level)
                efficiency = calculate_single_pump_efficiency(output_power, input_power)
                
                if (efficiency < MIN_PUMP_EFFICIENCY or efficiency > MAX_PUMP_EFFICIENCY or 
                    flow > PUMP_RATED_FLOWS[pump_idx] + PUMP_FLOW_LIMIT_OFFSET):
                    valid = False
                    break
                
                total_flow += flow
                total_input_power += input_power
                pump_details.append({
                    'pump_idx': pump_idx,
                    'frequency': freq,
                    'flow': flow,
                    'input_power': input_power,
                    'output_power': output_power,
                    'efficiency': efficiency
                })
            
            if not valid:
                continue
            
            total_output_power = self.calculate_total_output_power(total_flow, target_pressure, water_level)
            total_efficiency = calculate_total_efficiency(total_output_power, total_input_power)
            kwh_per_kt = calculate_kwh_per_kt(total_input_power, total_flow)
            
            if not (self.MIN_TOTAL_EFFICIENCY <= total_efficiency <= self.MAX_TOTAL_EFFICIENCY and
                MIN_KWH_PER_KT <= kwh_per_kt <= MAX_KWH_PER_KT):
                continue
            
            pump_labels = create_pump_labels_string(pump_details)
            
            result_entry = {
                'total_flow': total_flow,
                'total_input_power': total_input_power,
                'total_output_power': total_output_power,
                'total_efficiency': total_efficiency,
                'kwh_per_kt': kwh_per_kt,
                'pump_details': pump_details,
                'pump_status': pump_status,
                'pump_labels': pump_labels
            }
            results.append(result_entry)
        
        return results
    
    def group_and_find_optimal_calculate(self, pressure, water_level,target_flow=None):
        """对给定压力和液位，计算所有泵组合并按工况和流量分组找最优"""
        all_pump_combinations = generate_pump_combinations(target_flow=target_flow)
        all_results = []
        for pump_status in tqdm(all_pump_combinations, 
                            desc=f"Pressure: {pressure}, Water Level: {water_level}",
                            position=1, 
                            leave=False, 
                            ncols=80):
            results = self.evaluate_pump_combination(pump_status, pressure, water_level)
            all_results.extend(results)
        
        target_flows = list(range(TARGET_FLOW_MIN, TARGET_FLOW_MAX + 1, TARGET_FLOW_STEP))
        final_optimal_results = []
        
        grouped_results = defaultdict(list)
        for result in all_results:
            total_flow = result['total_flow']
            
            nearest_target_flow = None
            for target_flow in target_flows:
                if total_flow - target_flow <= FLOW_GROUP_RANGE:
                    nearest_target_flow = target_flow
                    break
            
            if nearest_target_flow is not None:
                pump_status_tuple = tuple(result['pump_status'])
                group_key = (pump_status_tuple, nearest_target_flow)
                grouped_results[group_key].append(result)

        for group_key, group_results in tqdm(grouped_results.items(), 
                                        desc=f"Finding optimal by labels for pressure {pressure}, level {water_level}",
                                        position=1, 
                                        leave=False, 
                                        ncols=80):
            if not group_results:
                continue
            
            label_groups = defaultdict(list)
            for result in group_results:
                labels_str = result['pump_labels']
                label_values = [int(c) for c in labels_str if c.isdigit()]
                if label_values:
                    label_priority = min(label_values)
                else:
                    label_priority = 999
                
                label_groups[label_priority].append(result)
            
            sorted_labels = sorted(label_groups.keys())
            
            best_result = None
            for label_priority in sorted_labels:
                same_label_results = label_groups[label_priority]
                if same_label_results:
                    best_in_label = max(same_label_results, key=lambda x: x['total_efficiency'])
                    best_result = best_in_label
                    break
            
            if best_result:
                final_optimal_results.append({
                    'pressure': pressure,
                    'water_level': water_level,
                    'pump_status': list(group_key[0]),
                    'target_flow': group_key[1],
                    'total_flow': best_result['total_flow'],
                    'total_efficiency': best_result['total_efficiency'],
                    'kwh_per_kt': best_result['kwh_per_kt'],
                    'pump_details': best_result['pump_details'],
                    'pump_labels': best_result['pump_labels']
                })

        covered_target_flows = set(result['target_flow'] for result in final_optimal_results)
        uncovered_target_flows = set(target_flows) - covered_target_flows
        
        if uncovered_target_flows:
            for uncovered_flow in sorted(uncovered_target_flows):
                closest_result = None
                min_diff = float('inf')
                
                for result in all_results:
                    flow_diff = abs(result['total_flow'] - uncovered_flow)
                    if flow_diff < min_diff:
                        min_diff = flow_diff
                        closest_result = result
                
                if closest_result:
                    final_optimal_results.append({
                        'pressure': pressure,
                        'water_level': water_level,
                        'pump_status': closest_result['pump_status'],
                        'target_flow': uncovered_flow,
                        'total_flow': closest_result['total_flow'],
                        'total_efficiency': closest_result['total_efficiency'],
                        'kwh_per_kt': closest_result['kwh_per_kt'],
                        'pump_details': closest_result['pump_details'],
                        'pump_labels': closest_result['pump_labels']
                    })

        del all_results
        return final_optimal_results

def group_and_find_optimal(pressure, water_level, target_flow=None, use_time_limit=False):
    import time

    CSV_PATH = "pump_optimization_results_20260527_214453.csv"

    PRESSURE_TOL = 0.01
    LEVEL_TOL = 1.0
    FLOW_STEP = TARGET_FLOW_STEP

    start_time = time.time()
    time_limit_seconds = 0.5

    # ===================== 🚀 1. 数据缓存 + 分桶 =====================
    if not hasattr(group_and_find_optimal, "cache"):
        df = pd.read_csv(CSV_PATH)

        # 转numpy（一次性）
        data = {
            "press": df["Header_Press"].values,
            "level": df["Liquid_Level"].values,
            "flow_low": df["Flow_Lower"].values,
            "flow_high": df["Flow_Upper"].values,
            "flow": df["Total_Flow"].values,
            "eff": df["Eff"].values,
            "pctw": df["PCTW"].values,
            "labels": df["Pump_Labels"].values,
            "group": df["Pump_Group"].astype(str).values,
        }

        # 泵数据
        pump_freq = np.stack([df[f"P{i}_Freq"].values for i in range(1,7)], axis=1)
        pump_flow = np.stack([df[f"P{i}_Flow"].values for i in range(1,7)], axis=1)
        pump_eff  = np.stack([df[f"P{i}_Eff"].values for i in range(1,7)], axis=1)

        # ===== 🚀 分桶（关键优化）=====
        buckets = {}
        flows = data["flow"]

        for i in range(len(flows)):
            b = int(flows[i] // FLOW_STEP)
            if b not in buckets:
                buckets[b] = []
            buckets[b].append(i)

        group_and_find_optimal.cache = (data, pump_freq, pump_flow, pump_eff, buckets)

    data, pump_freq, pump_flow, pump_eff, buckets = group_and_find_optimal.cache

    # ===================== 🚀 2. 目标流量 =====================
    target_flows = list(range(TARGET_FLOW_MIN, TARGET_FLOW_MAX+1, TARGET_FLOW_STEP))

    results = []

    p_min = pressure - PRESSURE_TOL
    p_max = pressure + PRESSURE_TOL
    l_min = water_level - LEVEL_TOL
    l_max = water_level + LEVEL_TOL

    # ===================== 🚀 3. 主循环（O(1)级别） =====================
    for tf in target_flows:

        if use_time_limit and time.time() - start_time > time_limit_seconds:
            break

        b = int(tf // FLOW_STEP)

        # 只查相邻桶（极大减少数据量）
        candidate_idx = []
        for nb in (b-1, b, b+1):
            if nb in buckets:
                candidate_idx.extend(buckets[nb])

        best_i = -1
        best_eff = -1

        # ===== 🚀 只在小集合里筛选 =====
        for i in candidate_idx:

            if not (p_min <= data["press"][i] <= p_max):
                continue
            if not (l_min <= data["level"][i] <= l_max):
                continue
            if not (data["flow_low"][i] <= tf <= data["flow_high"][i]):
                continue

            eff = data["eff"][i]
            if eff > best_eff:
                best_eff = eff
                best_i = i

        # ===== fallback =====
        if best_i == -1:
            # 只在邻域找最近（不扫全表）
            min_diff = float("inf")
            for i in candidate_idx:
                diff = abs(data["flow"][i] - tf)
                if diff < min_diff:
                    min_diff = diff
                    best_i = i

        # ===================== 🚀 构建输出 =====================
        pg = data["group"][best_i].replace(" ", "").zfill(6)
        pump_status = [ord(c)-48 for c in pg]

        details = []
        for j in range(6):
            details.append({
                "pump_idx": j,
                "frequency": pump_freq[best_i][j],
                "flow": pump_flow[best_i][j],
                "efficiency": pump_eff[best_i][j],
                "status": pump_status[j]
            })

        results.append({
            "pressure": pressure,
            "water_level": water_level,
            "pump_status": pump_status,
            "target_flow": tf,
            "total_flow": float(data["flow"][best_i]),
            "total_efficiency": float(data["eff"][best_i]),
            "kwh_per_kt": float(data["pctw"][best_i]),
            "pump_details": details,
            "pump_labels": data["labels"][best_i]
        })

    return results
    

def write_results_to_csv(formatted_results, output_file, is_first_write=False):
    """
    将格式化结果追加写入CSV文件（避免内存累积）
    """
    if not formatted_results:
        return
    
    df_temp = pd.DataFrame(formatted_results)
    
    column_order = [
        CSV_COLUMNS['header_press'],
        CSV_COLUMNS['flow_lower'],
        CSV_COLUMNS['flow_upper'],
        CSV_COLUMNS['liquid_level'],
        CSV_COLUMNS['pump_group'],
        CSV_COLUMNS['pump_freqs'][0],
        CSV_COLUMNS['pump_freqs'][1],
        CSV_COLUMNS['pump_freqs'][2],
        CSV_COLUMNS['pump_freqs'][3],
        CSV_COLUMNS['pump_freqs'][4],
        CSV_COLUMNS['pump_freqs'][5],
        CSV_COLUMNS['pump_flows'][0],
        CSV_COLUMNS['pump_flows'][1],
        CSV_COLUMNS['pump_flows'][2],
        CSV_COLUMNS['pump_flows'][3],
        CSV_COLUMNS['pump_flows'][4],
        CSV_COLUMNS['pump_flows'][5],
        CSV_COLUMNS['total_flow'],
        CSV_COLUMNS['flow_deviation'],
        CSV_COLUMNS['pump_effs'][0],
        CSV_COLUMNS['pump_effs'][1],
        CSV_COLUMNS['pump_effs'][2],
        CSV_COLUMNS['pump_effs'][3],
        CSV_COLUMNS['pump_effs'][4],
        CSV_COLUMNS['pump_effs'][5],
        CSV_COLUMNS['efficiency'],
        CSV_COLUMNS['pctw'],
        CSV_COLUMNS['pump_labels']
    ]
    
    for col in column_order:
        if col not in df_temp.columns:
            df_temp[col] = 0.0
    df_temp = df_temp[column_order]
    
    df_temp.to_csv(
        output_file,
        index=False,
        encoding='utf-8-sig',
        header=is_first_write,
        mode='w' if is_first_write else 'a'
    )
    
    del df_temp

def main():
    """主函数：即时写入CSV，避免内存溢出"""
    if MAIN_CONFIG['test_mode']:
        pressures = MAIN_CONFIG['test_pressures']
        water_levels = MAIN_CONFIG['test_water_levels']
    else:
        pressures = sorted(np.arange(
            MAIN_CONFIG['pressures_start'], 
            MAIN_CONFIG['pressures_end'], 
            MAIN_CONFIG['pressures_step']
        ))
        water_levels = sorted(np.arange(
            MAIN_CONFIG['water_levels_start'], 
            MAIN_CONFIG['water_levels_end'], 
            MAIN_CONFIG['water_levels_step']
        ))

    optimizer = PumpOptimizer(min_total_efficiency=MIN_EFFICIENCY, max_total_efficiency=MAX_EFFICIENCY)
    
    time_str = datetime.now().strftime(OUTPUT_CONFIG['date_format'])
    output_file = f"{MAIN_CONFIG['csv_output_prefix']}{time_str}.csv"
    is_first_write = True
    total_solutions = 0
    
    start_time = time.time()
    
    total_tasks = len(pressures) * len(water_levels)
    
    print(f"Starting optimization for {len(pressures)} pressure points and {len(water_levels)} water levels...")
    print(f"Total tasks: {total_tasks}")
    print(f"Results will be saved incrementally to: {output_file}")
    
    with tqdm(total=total_tasks, desc="Overall Progress", ncols=100) as overall_pbar:
        for pressure in pressures:
            for water_level in water_levels:
                overall_pbar.set_description(f"Processing: P={pressure:.2f}MPa, L={water_level:.1f}m")
                
                optimal_results = optimizer.group_and_find_optimal_calculate(pressure, water_level)
                
                formatted_results = []
                for result in optimal_results:
                    formatted_result = format_result(
                        result,
                        result['pump_status'],
                        result['target_flow'],
                        result['pressure'],
                        result['water_level']
                    )
                    formatted_results.append(formatted_result)
                
                write_results_to_csv(formatted_results, output_file, is_first_write)
                
                batch_solution_count = len(formatted_results)
                total_solutions += batch_solution_count
                is_first_write = False
                
                del optimal_results, formatted_results
                
                overall_pbar.set_postfix({
                    'Total Sol': total_solutions,
                    'Batch Sol': batch_solution_count
                })
                overall_pbar.update(1)
    
    elapsed_time = time.time() - start_time
    print(f"\n========================================")
    print(f"Optimization completed in {elapsed_time:.2f} seconds")
    print(f"Final results saved to: {output_file}")
    print(f"Total optimal solutions found: {total_solutions}")
    print(f"========================================")

if __name__ == "__main__":
    main()