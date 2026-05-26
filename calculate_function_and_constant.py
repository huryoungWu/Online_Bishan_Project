# calculate_function_and_constant.py
import yaml
import numpy as np
from datetime import timedelta
import math

# 加载配置文件
with open('config.yaml', 'r', encoding='utf-8') as f:
    config = yaml.safe_load(f)

# 从配置中加载常量
# 物理常数
DENSITY_WATER = config['constants']['density_water']
GRAVITY = config['constants']['gravity']
EFFICIENCY_DENOMINATOR = config['constants']['efficiency_denominator']
PRESSURE_TO_HEAD = config['constants']['pressure_to_head']
PUMP_LEVEL = config['constants']['pump_level']
FLOW_EPS = config['constants']['flow_eps']
POWER_EPS = config['constants']['power_eps']
PUMP_NUM = config['constants']['pump_num']
DEFAULT_PUMP_NUM = config['constants']['default_pump_num']
TOLERANCE = config['constants']['tolerance']



RULES = config["pump_rules"]
print(f'MY_RULES:{RULES}')
# 泵额定参数
PUMP_RATED_POWER = np.array(config['pump_rated']['powers'])
PUMP_RATED_FLOWS = config['pump_rated']['flows']
POWER_FACTORS = config['pump_rated']['power_factors']

# 泵运行压力区间
PUMP_PRESSURE_RANGE = {int(k): tuple(v) for k, v in config['pump_pressure_range'].items()}

# 约束条件
MIN_PUMP_EFFICIENCY = config['constraints']['min_pump_efficiency']
MAX_PUMP_EFFICIENCY = config['constraints']['max_pump_efficiency']
MIN_EFFICIENCY = config['constraints']['min_efficiency']
MAX_EFFICIENCY = config['constraints']['max_efficiency']
MIN_KWH_PER_KT = config['constraints']['min_kwh_per_kt']
MAX_KWH_PER_KT = config['constraints']['max_kwh_per_kt']
PUMP_FLOW_LIMIT_OFFSET = config['constraints']['pump_flow_limit_offset']

# 流量相关参数
FLOW_ALLOWANCES = config['flow_config']['flow_allowances']
TARGET_FLOW_MIN = config['flow_config']['target_flow_min']
TARGET_FLOW_MAX = config['flow_config']['target_flow_max']
TARGET_FLOW_STEP = config['flow_config']['target_flow_step']
FLOW_GROUP_RANGE = config['flow_config']['flow_group_range']
FLOW_LOWER_OFFSET = config['flow_config']['flow_lower_offset']
FLOW_UPPER_OFFSET = config['flow_config']['flow_upper_offset']
FLOW_TOLERANCE = config['flow_config']['flow_tolerance']
FLOW_DEVIATION_OFFSET = config['flow_config']['flow_deviation_offset']

# 频率配置
MIN_FREQUENCY = config['frequency_config']['min_frequency']
MAX_FREQUENCY = config['frequency_config']['max_frequency']
FREQUENCY_STEP = config['frequency_config']['frequency_step']
VALID_FREQUENCIES = config['frequency_config']['valid_frequencies']

# 泵流量函数系数
PUMP_3D_FLOW_FUNC = {int(k): v for k, v in config['pump_3d_flow_func'].items()}

# 泵功率函数系数
PUMP_3D_POWER_FUNC_METHOD = {int(k): v for k, v in config['pump_3d_power_func_method'].items()}

# ====== 核心计算函数 ======

def calculate_pump_real_input_power(pump_idx, pressure, flow, frequency):
    """
    计算单个泵的功率
    """
    coeffs = PUMP_3D_POWER_FUNC_METHOD[pump_idx]['coeffs']
    
    # 提取各阶项的系数
    c0 = coeffs[0]
    c_p = coeffs[1]
    c_f = coeffs[2]
    c_freq = coeffs[3]
    c_p2 = coeffs[4]
    c_f2 = coeffs[5]
    c_freq2 = coeffs[6]
    c_pf = coeffs[7]
    c_pfreq = coeffs[8]
    c_ffreq = coeffs[9]
    c_p3 = coeffs[10]
    c_f3 = coeffs[11]
    c_freq3 = coeffs[12]
    c_p2f = coeffs[13]
    c_pf2 = coeffs[14]
    c_p2freq = coeffs[15]
    c_pfreq2 = coeffs[16]
    c_f2freq = coeffs[17]
    c_ffreq2 = coeffs[18]
    c_pffreq = coeffs[19]
    
    # 功率曲面公式计算
    power = (
        c0 +
        c_p * pressure + c_f * flow + c_freq * frequency +
        c_p2 * (pressure**2) + c_f2 * (flow**2) + c_freq2 * (frequency**2) +
        c_pf * pressure * flow + c_pfreq * pressure * frequency + c_ffreq * flow * frequency +
        c_p3 * (pressure**3) + c_f3 * (flow**3) + c_freq3 * (frequency**3) +
        c_p2f * (pressure**2) * flow + c_pf2 * pressure * (flow**2) +
        c_p2freq * (pressure**2) * frequency + c_pfreq2 * pressure * (frequency**2) +
        c_f2freq * (flow**2) * frequency + c_ffreq2 * flow * (frequency**2) +
        c_pffreq * pressure * flow * frequency
    )
    
    return max(power, 0)

def check_pump_pressure_valid(pump_idx, pressure):
    """检查单个泵在指定压力下是否可运行"""
    if pump_idx not in PUMP_PRESSURE_RANGE:
        return False
    min_p, max_p = PUMP_PRESSURE_RANGE[pump_idx]
    return min_p <= pressure <= max_p

def check_combination_pressure_valid(pump_status, pressure):
    """检查当前泵组合中所有运行泵的压力是否都在各自的运行区间内"""
    invalid_pumps = []
    active_pumps = [i for i, s in enumerate(pump_status) if s == 1]
    
    for pump_idx in active_pumps:
        if not check_pump_pressure_valid(pump_idx, pressure):
            invalid_pumps.append(pump_idx + 1)
    
    return len(invalid_pumps) == 0, invalid_pumps

def calculate_pump_flow_3d(pump_idx, frequency, actual_pressure):
    """基于三维多项式函数计算单个泵的出口流量"""
    if frequency <= FLOW_EPS:
        return 0.0

    coeffs = PUMP_3D_FLOW_FUNC[pump_idx]['coeffs']
    f, p = frequency, actual_pressure

    f2, f3 = f**2, f**3
    p2, p3 = p**2, p**3

    flow = (coeffs[0] + coeffs[1]*f + coeffs[2]*p + coeffs[3]*f2 + coeffs[4]*p2 +
            coeffs[5]*f*p + coeffs[6]*f3 + coeffs[7]*p3 + coeffs[8]*f2*p + coeffs[9]*f*p2)
    return max(flow, 0.0)

def calculate_pump_input_power(pump_idx, frequency):
    """计算单个泵的输入功率"""
    if frequency <= POWER_EPS:
        return 0.0
    rated_power = PUMP_RATED_POWER[pump_idx]
    power_factor = POWER_FACTORS[pump_idx]

    base_power = rated_power * (frequency / 50) ** 3
    return base_power * power_factor

def calculate_single_pump_output_power(pump_flow, total_pressure, water_level):
    """计算单个泵的输出功率"""
    if pump_flow <= FLOW_EPS:
        return 0.0

    H = total_pressure * PRESSURE_TO_HEAD
    effective_head = H - (water_level - PUMP_LEVEL)
    if effective_head < 0:
        return 0.0

    output_power = (DENSITY_WATER * GRAVITY * pump_flow *
                    effective_head) / EFFICIENCY_DENOMINATOR
    return round(output_power, 4)

def calculate_single_pump_efficiency(pump_output_power, pump_input_power):
    """计算单个泵的效率"""
    efficiency = (pump_output_power / pump_input_power) if pump_input_power > 0 else 0
    return round(efficiency, 2)

def calculate_total_efficiency(total_output_power, total_input_power):
    """计算总管效率"""
    if total_input_power < POWER_EPS or total_output_power < POWER_EPS:
        return 0.0
    efficiency = (total_output_power / total_input_power)
    return round(efficiency, 2)

def calculate_kwh_per_kt(total_input_power, total_flow):
    """计算千吨水电耗"""
    if total_flow < FLOW_EPS or total_input_power < POWER_EPS:
        return 0.0
    return round(total_input_power / (total_flow / 1000), 2)

def format_seconds(seconds):
    """将秒数格式化为 时:分:秒 字符串"""
    return str(timedelta(seconds=round(seconds)))

def generate_running_combination_str(pump_status):
    """生成运行组合字符串"""
    return ''.join(str(s) for s in pump_status)

# def generate_pump_combinations(pump_num=PUMP_NUM, target_flow=None):
#     """
#     生成所有可能的泵运行组合（带流量智能限制）
#     """
#     if target_flow is None:
#         return [[(i >> j) & 1 for j in range(pump_num)] for i in range(1, 2**pump_num)]

#     # 计算最少需要几台泵
#     min_pump_rated_flow = min(PUMP_RATED_FLOWS[:4])  # P1-P4的最小额定流量
#     min_pumps = math.ceil(target_flow / min_pump_rated_flow) - 1
    
#     if min_pumps > pump_num:
#         min_pumps = pump_num
#         max_pumps = pump_num
#     else:
#         min_pumps = max(1, min_pumps)
#         max_pumps = min(min_pumps + 1, pump_num)

#     # 生成满足台数限制的泵组合
#     valid_combinations = []
#     for i in range(1, 2**pump_num):
#         combo = [(i >> j) & 1 for j in range(pump_num)]
#         pump_count = sum(combo)
        
#         if min_pumps <= pump_count <= max_pumps:
#             valid_combinations.append(combo)

#     return valid_combinations

def generate_pump_combinations(pump_num=PUMP_NUM, target_flow=None, pump_rules=RULES):
    """
    生成所有可能的泵运行组合
    
    Args:
        pump_num: Total number of pumps.
        target_flow: Target flow rate for smart filtering.
        pump_rules: Dict with keys:
            - 'always_on': List of indices that must be 1.
            - 'always_off': List of indices that must be 0.
            - 'mutual_exclusion': List of lists, e.g., [[0, 1]], meaning pumps 0 and 1 cannot be ON at the same time.
            - 'min_one_on': List of lists, e.g., [[0, 1]], meaning at least one of pumps 0 or 1 must be ON (cannot be simultaneously OFF).
    """
    if pump_rules is None:
        pump_rules = {}
    
    always_on = pump_rules.get('always_on', [])
    always_off = pump_rules.get('always_off', [])
    mutual_exclusion = pump_rules.get('mutual_exclusion', [])
    min_one_on = pump_rules.get('min_one_on', [])

    # Helper to check if a combination satisfies the static rules
    def satisfies_rules(combo):
        # Check always_on
        for idx in always_on:
            if combo[idx] != 1:
                return False
        
        # Check always_off
        for idx in always_off:
            if combo[idx] != 0:
                return False
        
        # Check mutual_exclusion (cannot be simultaneously ON)
        for group in mutual_exclusion:
            on_count = sum(combo[i] for i in group if i < len(combo))
            if on_count > 1:
                return False
                
        # Check min_one_on (cannot be simultaneously OFF -> at least one must be ON)
        for group in min_one_on:
            on_count = sum(combo[i] for i in group if i < len(combo))
            if on_count == 0:
                return False
                
        return True

    if target_flow is None:
        # Generate all combinations
        all_combos = [[(i >> j) & 1 for j in range(pump_num)] for i in range(1, 2**pump_num)]
        # Filter by rules
        return [combo for combo in all_combos if satisfies_rules(combo)]

    # Calculate minimum pumps needed based on flow
    # Note: Ensure PUMP_RATED_FLOWS has enough elements
    safe_rated_flows = PUMP_RATED_FLOWS[:pump_num]
    if not safe_rated_flows:
        return []
        
    min_pump_rated_flow = min(safe_rated_flows) 
    if min_pump_rated_flow == 0:
        min_pumps = 1
    else:
        min_pumps = math.ceil(target_flow / min_pump_rated_flow) - 1
    
    if min_pumps > pump_num:
        min_pumps = pump_num
        max_pumps = pump_num
    else:
        min_pumps = max(1, min_pumps)
        max_pumps = min(min_pumps + 1, pump_num)

    # Generate valid combinations
    valid_combinations = []
    for i in range(1, 2**pump_num):
        combo = [(i >> j) & 1 for j in range(pump_num)]
        pump_count = sum(combo)
        
        # Quick check on pump count before detailed rule checking
        if min_pumps <= pump_count <= max_pumps:
            if satisfies_rules(combo):
                valid_combinations.append(combo)
    return valid_combinations
def is_possible_combination(pump_status, target_flow, target_pressure):
    """判断泵组合是否可能满足流量需求和压力约束"""
    active_pumps = [i for i, s in enumerate(pump_status) if s == 1]
    if not active_pumps:
        return False

    # 检查压力约束
    for pump_idx in active_pumps:
        if not check_pump_pressure_valid(pump_idx, target_pressure):
            return False

    # 检查流量约束
    total_min_flow = sum(PUMP_RATED_FLOWS[i] for i in active_pumps) * 0
    total_max_flow = sum(PUMP_RATED_FLOWS[i] for i in active_pumps)

    return total_min_flow <= target_flow <= total_max_flow