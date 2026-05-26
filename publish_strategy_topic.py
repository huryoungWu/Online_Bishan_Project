import json
import paho.mqtt.client as mqtt
from datetime import datetime
import time
from final_brute_search_api import get_pump_strategy
import yaml
from typing import List, Dict, Tuple
import copy

# 加载配置文件
with open('config.yaml', 'r', encoding='utf-8') as f:
    config = yaml.safe_load(f)

DEFAULTS = config['defaults']

# ======================= 配置常量 =======================
MQTT_BROKER = "192.168.10.30"
MQTT_PORT = 1883
TOPIC_SUBSCRIBE = "data/device_id"
TOPIC_PUBLISH = "pump/strategy/result"

PUMP_COUNT = 6
PUMP_STATUS_KEYS = [f"V14_{i}" for i in range(PUMP_COUNT)]

DEFAULT_FLOAT_VALUE = 0.0
DEFAULT_INT_VALUE = 0
DEFAULT_PUMP_GROUP_STATUS = "0"

TIME_FORMAT = "%H%M"
DATETIME_FORMAT = "%Y-%m-%d %H:%M:%S"

FILTER_STEPS_CONFIG = (
    "压力筛->流量筛->液位1筛->强制开始筛->强制关闭筛->"
    "互斥筛->时间筛->权重筛->换泵最少筛->能耗最低"
)

MODEL_ID = DEFAULTS['model_id']

# ====================== 从配置文件读取泵限制参数 ======================
PUMP_LIMITS = config['pump_limits']
MAX_PUMP_RUN_TIME = PUMP_LIMITS['max_pump_run_time']           # 最大运行时长(秒)
MAX_PUMP_STOP_TIME = PUMP_LIMITS['max_pump_stop_time']         # 最大关闭时长(秒)
MAX_PUMP_SWITCH_COUNT = PUMP_LIMITS['max_pump_switch_count']   # 最大启停次数
# ===============================================================================

# ======================= 泵状态跟踪器 =======================
class PumpStatisticsTracker:
    def __init__(self, pump_count: int = 6):
        self.pump_count = pump_count
        self.last_pump_states = [0] * pump_count
        self.last_state_change_time = datetime.now()
        self.last_calculation_time = datetime.now()
        self.cumulative_run_times = [0] * pump_count
        self.cumulative_stop_times = [0] * pump_count
        
        # 开关次数统计（必须 开→关→开 才算1次）
        self.pump_switch_counts = [0] * pump_count
        self.pump_start_flags = [False] * pump_count  # 记录是否刚开启
        self.pump_stop_flags = [False] * pump_count   # 记录是否刚关闭
        
        self.initialized = False

    def update_statistics(self, current_pump_states: List[int]) -> Tuple[List[int], List[int], List[int]]:
        current_time = datetime.now()
        if not self.initialized:
            self.last_pump_states = copy.deepcopy(current_pump_states)
            self.last_state_change_time = current_time
            self.last_calculation_time = current_time
            self.initialized = True
            return [0]*self.pump_count, [0]*self.pump_count, [0]*self.pump_count

        time_diff = int((current_time - self.last_calculation_time).total_seconds())
        switch_counts = [0]*self.pump_count
        run_times = [0]*self.pump_count
        stop_times = [0]*self.pump_count

        for i in range(self.pump_count):
            cur = current_pump_states[i]
            last = self.last_pump_states[i]

            # ====================== 修改2：启停次数统计逻辑 ======================
            # 规则：开 → 关 → 开 才算一次完整启停
            if last == 0 and cur == 1:
                # 0→1：启动
                self.pump_start_flags[i] = True
            elif last == 1 and cur == 0:
                # 1→0：停止
                self.pump_stop_flags[i] = True
            # 满足：开过 + 关过 → 计数+1，并重置标志
            if self.pump_start_flags[i] and self.pump_stop_flags[i]:
                self.pump_switch_counts[i] += 1
                switch_counts[i] = 1
                self.pump_start_flags[i] = False
                self.pump_stop_flags[i] = False
            # ====================================================================

            # 时长统计（保持不变）
            if last == 1:
                self.cumulative_run_times[i] += time_diff
                run_times[i] = time_diff
            else:
                self.cumulative_stop_times[i] += time_diff
                stop_times[i] = time_diff

        self.last_pump_states = copy.deepcopy(current_pump_states)
        self.last_calculation_time = current_time
        return switch_counts, run_times, stop_times

    def get_total_statistics(self) -> Tuple[List[int], List[float], List[float]]:
        return copy.deepcopy(self.pump_switch_counts), \
               copy.deepcopy(self.cumulative_run_times), \
               copy.deepcopy(self.cumulative_stop_times)

# ======================= 工具类 =======================
class FastPumpExtractor:
    def __init__(self, json_data):
        self.tag_map = {item['tag']: item['value'] for item in json_data.get('d', [])}

    def get_float(self, key, default=DEFAULT_FLOAT_VALUE):
        try:
            return float(self.tag_map.get(key, default))
        except:
            return default

    def get_int(self, key, default=DEFAULT_INT_VALUE):
        try:
            return int(self.tag_map.get(key, default))
        except:
            return default

    def get_current_pump_states(self) -> List[int]:
        return [self.get_int(f"V14_{i}") for i in range(PUMP_COUNT)]

    def _build_pump_group_status(self):
        return ''.join([str(self.get_int(f"V14_{i}")) for i in range(PUMP_COUNT)])

    def _build_pump_group_status_is_false(self):
        return ''.join([str(self.get_int(f"故障反馈{i+1}")) for i in range(PUMP_COUNT)])

    def _build_request_data(self):
        print(f'self.get_float("Instant_flow"):{self.get_float("Instant_flow")}')
        return {
            "target_pressure": self.get_float("target_pressure"),
            "real_pressure": self.get_float("Real_Pressure"),
            "flow": self.get_float("Instant_flow"),
            "head": self.get_float("P_Z"),
            "liquid_level": self.get_float("Liquid_level_1"),
            "pump_group": self._build_pump_group_status(),
            "recommend_off": self._build_pump_group_status_is_false(),
            "current_time": datetime.now().strftime(TIME_FORMAT)
        }

    def build_request(self, recommend_on: str, recommend_weight: str):
        data = self._build_request_data()
        return {
            "requests": [{
                "Recommend_On": recommend_on,
                "Recommend_Weight": recommend_weight,
                "LiquidLevel1": data["liquid_level"],
                "FilterStepsConfig": FILTER_STEPS_CONFIG,
                "Header_Press": data["target_pressure"],
                "LiquidLevel2": data["liquid_level"],
                "Current_Time": data["current_time"],
                "model_id": MODEL_ID,
                "Current_Pump_Group": data["pump_group"],
                "flow": data["flow"],
                "Recommend_Off": data["recommend_off"]
            }],
            "meta": {
                "real_pressure": data["real_pressure"],
                "total_head": data["head"],
                "timestamp": datetime.now().strftime(DATETIME_FORMAT)
            }
        }

# ======================= 核心：权重计算（不变） =======================
def calculate_weight_string(switch_counts, run_times, stop_times):
    """
    根据泵的运行统计数据计算权重字符串和推荐开启策略
    
    参数:
    - switch_counts: 启停次数列表
    - run_times: 运行时长列表  
    - stop_times: 停止时长列表
    
    返回:
    - weight_str: 6位权重字符串
    - on_str: 推荐开启策略字符串
    """
    eps = 1e-6
    
    # 归一化处理
    total_run_times = sum(run_times)
    total_stop_times = sum(stop_times)
    total_switch_counts = sum(switch_counts)
    
    # 归一化运行时长、停止时长和启停次数
    normalized_run_times = [t / (total_run_times + eps) for t in run_times] if total_run_times > 0 else [0] * len(run_times)
    normalized_stop_times = [t / (total_stop_times + eps) for t in stop_times] if total_stop_times > 0 else [0] * len(stop_times)
    normalized_switch_counts = [c / (total_switch_counts + eps) for c in switch_counts] if total_switch_counts > 0 else [0] * len(switch_counts)
    
    # 计算权重分数：运行时间权重0.3 + 停止时间权重0.3 + 启停次数权重0.4
    # 注意：对于权重来说，运行时间越长、停止时间越短、启停次数越少应该得分越高
    weights = []
    for nr, ns, nc in zip(normalized_run_times, normalized_stop_times, normalized_switch_counts):
        # 运行时间：越长越好
        run_score = nr
        
        # 停止时间：越短越好，所以取反
        stop_score = 1.0 - ns
        
        # 启停次数：越少越好，所以取反
        switch_score = 1.0 - nc
        
        # 组合得分
        combined_score = 0.3 * run_score + 0.3 * stop_score + 0.4 * switch_score
        weights.append(combined_score)

    # 归一化权重到1-9的范围
    min_w = min(weights)
    max_w = max(weights)
    range_w = max_w - min_w if max_w != min_w else 1.0
    digit_weights = [int(8 * (w - min_w) / range_w) + 1 for w in weights]
    weight_str = ''.join(map(str, digit_weights))

    # 选出权重最高的5个泵开启
    sorted_idx = sorted(range(6), key=lambda i: digit_weights[i], reverse=True)
    on_list = ['0']*6
    for i in sorted_idx[:5]:
        on_list[i] = '1'
    on_str = ''.join(on_list)

    return weight_str, on_str

# ======================= MQTT 处理器 =======================
class MQTTReceiver:
    def __init__(self, broker, port, topic):
        self.broker = broker
        self.port = port
        self.topic = topic
        self.pump_tracker = PumpStatisticsTracker(PUMP_COUNT)

    def on_connect(self, client, userdata, flags, rc):
        if rc == 0:
            print("✅ MQTT连接成功")
            client.subscribe(self.topic)
        else:
            print(f"❌ MQTT连接失败，错误码: {rc}")

    def _publish_strategy_result(self, client, strategy_result):
        try:
            msg = json.dumps(strategy_result, ensure_ascii=False)
            res = client.publish(TOPIC_PUBLISH, msg)
            if res.rc == 0:
                print("✅ 策略结果发布成功")
        except Exception as e:
            print(f"❌ 发布失败: {e}")

    def _print_pump_statistics(self, current_states, switch_counts, run_times, stop_times):
        total_switches, total_runs, total_stops = self.pump_tracker.get_total_statistics()
        print(f"\n{'='*60}")
        print(f"📊 泵统计信息 [{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}]")
        print(f"当前泵状态:      {current_states}")
        print(f"总开闭次数:      {total_switches}")
        print(f"总运行时长(s):   {[round(t,1) for t in total_runs]}")
        print(f"总关闭时长(s):   {[round(t,1) for t in total_stops]}")
        print(f"{'='*60}\n")

    # ====================== 超限自动更新 recommend_off ======================
    def update_recommend_off_by_limits(self, original_off_str, run_times, stop_times, switch_counts):
        off_list = list(original_off_str)
        for i in range(PUMP_COUNT):
            # 运行超时 / 关闭超时 / 启停次数超限 → 强制关闭(1)
            run_over = run_times[i] >= MAX_PUMP_RUN_TIME[i]
            stop_over = stop_times[i] >= MAX_PUMP_STOP_TIME[i]
            switch_over = switch_counts[i] >= MAX_PUMP_SWITCH_COUNT[i]
            # 任意超限 → 设为1，否则保持原值
            if run_over or stop_over or switch_over:
                off_list[i] = '1'
            else:
                # 不超限则恢复原始故障状态
                off_list[i] = original_off_str[i]
        print(f"✅ recommend_off: {''.join(off_list)}")
        return ''.join(off_list)
    # ============================================================================

    def on_message(self, client, userdata, msg):
        try:
            data = json.loads(msg.payload.decode('utf-8'))
            extractor = FastPumpExtractor(data)
            current_pump_states = extractor.get_current_pump_states()
            self.pump_tracker.update_statistics(current_pump_states)

            self._print_pump_statistics(current_pump_states, None, None, None)

            total_switches, total_runs, total_stops = self.pump_tracker.get_total_statistics()
            weight_str, recommend_on = calculate_weight_string(total_switches, total_runs, total_stops)

            print(f"✅ 泵权重(6位字符串):  {weight_str}")
            print(f"✅ 推荐开启策略:       {recommend_on}")

            # ====================== 应用修改1：自动修正 recommend_off ======================
            original_recommend_off = extractor._build_pump_group_status_is_false()
            final_recommend_off = self.update_recommend_off_by_limits(
                original_recommend_off, total_runs, total_stops, total_switches
            )
            # ==============================================================================

            # 构建请求
            req = extractor.build_request(recommend_on, weight_str)
            req["requests"][0]["Recommend_Off"] = final_recommend_off

            params = {
                "target_pressure": req["requests"][0]["Header_Press"],
                "target_flow": req["requests"][0]["flow"],
                "liquid_level_1": req["requests"][0]["LiquidLevel1"],
                "current_pump_group": req["requests"][0]["Current_Pump_Group"],
                "current_time": req["requests"][0]["Current_Time"],
                "model_id": req["requests"][0]["model_id"],
                "recommend_weight": req["requests"][0]["Recommend_Weight"],
                "recommend_on": req["requests"][0]["Recommend_On"],
                "recommend_off": req["requests"][0]["Recommend_Off"]
            }
            strategy = get_pump_strategy(**params)
            self._publish_strategy_result(client, strategy)

        except Exception as e:
            print(f"❌ 处理异常: {e}")

    def start(self):
        client = mqtt.Client()
        client.on_connect = self.on_connect
        client.on_message = self.on_message
        client.connect(self.broker, self.port, 5)
        print("🚀 服务已启动，等待MQTT消息...")
        client.loop_forever()

# ======================= 主函数 =======================
def main():
    receiver = MQTTReceiver(MQTT_BROKER, MQTT_PORT, TOPIC_SUBSCRIBE)
    receiver.start()

if __name__ == "__main__":
    main()