import json
import paho.mqtt.client as mqtt
from datetime import datetime
import time
from final_brute_search_api import get_pump_strategy
import yaml
from typing import List, Tuple
import copy
import itertools

# ======================= 加载配置文件 =======================
with open('config.yaml', 'r', encoding='utf-8') as f:
    config = yaml.safe_load(f)

DEFAULTS = config['defaults']

# ======================= 配置常量 =======================
MQTT_BROKER = "192.168.10.30"
MQTT_PORT = 1883

# 发布话题
TOPIC_PUBLISH = "pump/strategy/result"

PUMP_COUNT = 6

DEFAULT_FLOAT_VALUE = 0.0
DEFAULT_INT_VALUE = 0

TIME_FORMAT = "%H%M"
DATETIME_FORMAT = "%Y-%m-%d %H:%M:%S"

FILTER_STEPS_CONFIG = (
    "压力筛->流量筛->液位1筛->强制开始筛->强制关闭筛->"
    "互斥筛->时间筛->权重筛->换泵最少筛->能耗最低"
)

MODEL_ID = DEFAULTS['model_id']

# ====================== 每个泵的最大阈值 ======================
MAX_PUMP_RUN_TIME = [86400, 86400, 86400, 86400, 86400, 86400]
MAX_PUMP_STOP_TIME = [10, 86400, 86400, 86400, 86400, 86400]
MAX_PUMP_SWITCH_COUNT = [1000, 1000, 1000, 1000, 1000, 1000]

# ======================================================================
# ====================== 静态模拟数据 ============================
# ======================================================================

SIMULATED_DATA_LIST = [

    # 数据1
    {
        "target_pressure": 0.42,
        "Real_Pressure": 0.40,
        "Instant_flow": 320.0,
        "P_Z": 28.5,
        "Liquid_level_1": 4.8,

        # 泵状态
        "pump_states": [1, 0, 1, 0, 0, 1],

        # 故障反馈
        "fault_states": [0, 0, 0, 0, 0, 0]
    },

    # 数据2
    {
        "target_pressure": 0.43,
        "Real_Pressure": 0.41,
        "Instant_flow": 340.0,
        "P_Z": 29.1,
        "Liquid_level_1": 4.7,

        "pump_states": [1, 1, 0, 0, 0, 1],
        "fault_states": [0, 0, 0, 0, 0, 0]
    },

    # 数据3
    {
        "target_pressure": 0.45,
        "Real_Pressure": 0.44,
        "Instant_flow": 360.0,
        "P_Z": 30.2,
        "Liquid_level_1": 4.6,

        "pump_states": [0, 1, 1, 0, 1, 0],
        "fault_states": [0, 0, 0, 0, 0, 0]
    },

    # 数据4
    {
        "target_pressure": 0.46,
        "Real_Pressure": 0.45,
        "Instant_flow": 390.0,
        "P_Z": 31.0,
        "Liquid_level_1": 4.5,

        "pump_states": [0, 0, 1, 1, 1, 0],
        "fault_states": [0, 0, 0, 0, 0, 0]
    },

    # 数据5
    {
        "target_pressure": 0.44,
        "Real_Pressure": 0.43,
        "Instant_flow": 350.0,
        "P_Z": 29.8,
        "Liquid_level_1": 4.9,

        "pump_states": [1, 0, 0, 1, 0, 1],
        "fault_states": [0, 0, 0, 0, 0, 0]
    }
]

# 循环生成器
SIM_DATA_CYCLE = itertools.cycle(SIMULATED_DATA_LIST)

# ======================================================================
# ======================= 泵统计类 =======================
# ======================================================================

class PumpStatisticsTracker:

    def __init__(self, pump_count: int = 6):

        self.pump_count = pump_count

        self.last_pump_states = [0] * pump_count

        self.last_calculation_time = datetime.now()

        self.cumulative_run_times = [0] * pump_count
        self.cumulative_stop_times = [0] * pump_count

        # 开关次数
        self.pump_switch_counts = [0] * pump_count

        self.pump_start_flags = [False] * pump_count
        self.pump_stop_flags = [False] * pump_count

        self.initialized = False

    def update_statistics(
        self,
        current_pump_states: List[int]
    ) -> Tuple[List[int], List[int], List[int]]:

        current_time = datetime.now()

        if not self.initialized:

            self.last_pump_states = copy.deepcopy(current_pump_states)

            self.last_calculation_time = current_time

            self.initialized = True

            return (
                [0] * self.pump_count,
                [0] * self.pump_count,
                [0] * self.pump_count
            )

        time_diff = int(
            (current_time - self.last_calculation_time).total_seconds()
        )

        switch_counts = [0] * self.pump_count
        run_times = [0] * self.pump_count
        stop_times = [0] * self.pump_count

        for i in range(self.pump_count):

            cur = current_pump_states[i]
            last = self.last_pump_states[i]

            # ====================== 启停统计 ======================

            # 0 -> 1
            if last == 0 and cur == 1:
                self.pump_start_flags[i] = True

            # 1 -> 0
            elif last == 1 and cur == 0:
                self.pump_stop_flags[i] = True

            # 开->关->开
            if self.pump_start_flags[i] and self.pump_stop_flags[i]:

                self.pump_switch_counts[i] += 1

                switch_counts[i] = 1

                self.pump_start_flags[i] = False
                self.pump_stop_flags[i] = False

            # ====================== 时长统计 ======================

            if last == 1:

                self.cumulative_run_times[i] += time_diff

                run_times[i] = time_diff

            else:

                self.cumulative_stop_times[i] += time_diff

                stop_times[i] = time_diff

        self.last_pump_states = copy.deepcopy(current_pump_states)

        self.last_calculation_time = current_time

        return switch_counts, run_times, stop_times

    def get_total_statistics(self):

        return (
            copy.deepcopy(self.pump_switch_counts),
            copy.deepcopy(self.cumulative_run_times),
            copy.deepcopy(self.cumulative_stop_times)
        )

# ======================================================================
# ======================= 模拟数据提取器 =======================
# ======================================================================

class SimulatedPumpExtractor:

    def __init__(self, sim_data):

        self.sim_data = sim_data

    def get_float(self, key, default=DEFAULT_FLOAT_VALUE):

        try:
            return float(self.sim_data.get(key, default))
        except:
            return default

    def get_int(self, key, default=DEFAULT_INT_VALUE):

        # V14_0 ~ V14_5
        if key.startswith("V14_"):

            idx = int(key.split("_")[1])

            return int(self.sim_data["pump_states"][idx])

        # 故障反馈1 ~ 故障反馈6
        if key.startswith("故障反馈"):

            idx = int(key.replace("故障反馈", "")) - 1

            return int(self.sim_data["fault_states"][idx])

        return int(default)

    def get_current_pump_states(self) -> List[int]:

        return self.sim_data["pump_states"]

    def _build_pump_group_status(self):

        return ''.join(
            map(str, self.sim_data["pump_states"])
        )

    def _build_pump_group_status_is_false(self):

        return ''.join(
            map(str, self.sim_data["fault_states"])
        )

    def _build_request_data(self):

        print(
            f'self.get_float("Instant_flow"): '
            f'{self.get_float("Instant_flow")}'
        )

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

    def build_request(
        self,
        recommend_on: str,
        recommend_weight: str
    ):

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
                "timestamp": datetime.now().strftime(
                    DATETIME_FORMAT
                )
            }
        }

# ======================================================================
# ======================= 权重计算 =======================
# ======================================================================

def calculate_weight_string(
    switch_counts,
    run_times,
    stop_times
):

    eps = 1e-6

    weights = []

    for s, r, t in zip(
        switch_counts,
        run_times,
        stop_times
    ):

        load_score = (
            0.6 * (r / (r + t + eps))
            + 0.4 * (s / (sum(switch_counts) + eps))
        )

        w = 1.0 - load_score

        weights.append(w)

    min_w = min(weights)
    max_w = max(weights)

    range_w = max_w - min_w if max_w != min_w else 1.0

    digit_weights = [

        int(
            9 * (w - min_w) / range_w
        ) + 1

        for w in weights
    ]

    weight_str = ''.join(map(str, digit_weights))

    sorted_idx = sorted(
        range(6),
        key=lambda i: digit_weights[i],
        reverse=True
    )

    on_list = ['0'] * 6

    for i in sorted_idx[:5]:
        on_list[i] = '1'

    on_str = ''.join(on_list)

    return weight_str, on_str

# ======================================================================
# ======================= 主模拟器 =======================
# ======================================================================

class PumpSimulator:

    def __init__(self):

        self.pump_tracker = PumpStatisticsTracker(PUMP_COUNT)

        # MQTT发布客户端
        self.mqtt_client = mqtt.Client()

        try:

            self.mqtt_client.connect(
                MQTT_BROKER,
                MQTT_PORT,
                5
            )

            self.mqtt_client.loop_start()

            print("✅ MQTT发布客户端连接成功")

        except Exception as e:

            print(f"❌ MQTT连接失败: {e}")

    # ==================================================================
    # 发布策略结果
    # ==================================================================

    def publish_strategy_result(self, strategy_result):

        try:

            msg = json.dumps(
                strategy_result,
                ensure_ascii=False
            )

            result = self.mqtt_client.publish(
                TOPIC_PUBLISH,
                msg
            )

            if result.rc == 0:

                print(
                    f"✅ 已发布到MQTT话题: "
                    f"{TOPIC_PUBLISH}"
                )

            else:

                print(
                    f"❌ MQTT发布失败，错误码: "
                    f"{result.rc}"
                )

        except Exception as e:

            print(f"❌ MQTT发布异常: {e}")

    # ==================================================================
    # recommend_off自动修正
    # ==================================================================

    def update_recommend_off_by_limits(
        self,
        original_off_str,
        run_times,
        stop_times,
        switch_counts
    ):

        off_list = list(original_off_str)

        for i in range(PUMP_COUNT):

            run_over = (
                run_times[i] >= MAX_PUMP_RUN_TIME[i]
            )

            stop_over = (
                stop_times[i] >= MAX_PUMP_STOP_TIME[i]
            )

            switch_over = (
                switch_counts[i] >= MAX_PUMP_SWITCH_COUNT[i]
            )

            if run_over or stop_over or switch_over:

                off_list[i] = '1'

            else:

                off_list[i] = original_off_str[i]

        print(f"✅ recommend_off: {''.join(off_list)}")

        return ''.join(off_list)

    # ==================================================================
    # 打印统计
    # ==================================================================

    def print_statistics(self, current_states):

        total_switches, total_runs, total_stops = (
            self.pump_tracker.get_total_statistics()
        )

        print(f"\n{'=' * 60}")

        print(
            f"📊 泵统计信息 "
            f"[{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}]"
        )

        print(f"当前泵状态:      {current_states}")

        print(f"总开闭次数:      {total_switches}")

        print(
            f"总运行时长(s):   "
            f"{[round(t, 1) for t in total_runs]}"
        )

        print(
            f"总关闭时长(s):   "
            f"{[round(t, 1) for t in total_stops]}"
        )

        print(f"{'=' * 60}\n")

    # ==================================================================
    # 主循环
    # ==================================================================

    def run(self):

        print("🚀 模拟服务启动，每2秒生成一次数据...\n")

        while True:

            try:

                # 获取模拟数据
                sim_data = next(SIM_DATA_CYCLE)

                extractor = SimulatedPumpExtractor(sim_data)

                current_pump_states = (
                    extractor.get_current_pump_states()
                )

                # 更新统计
                self.pump_tracker.update_statistics(
                    current_pump_states
                )

                # 打印统计
                self.print_statistics(
                    current_pump_states
                )

                # 获取累计统计
                total_switches, total_runs, total_stops = (
                    self.pump_tracker.get_total_statistics()
                )

                # 计算权重
                weight_str, recommend_on = (
                    calculate_weight_string(
                        total_switches,
                        total_runs,
                        total_stops
                    )
                )

                print(
                    f"✅ 泵权重(6位字符串): "
                    f"{weight_str}"
                )

                print(
                    f"✅ 推荐开启策略: "
                    f"{recommend_on}"
                )

                # 原始recommend_off
                original_recommend_off = (
                    extractor._build_pump_group_status_is_false()
                )

                # 修正recommend_off
                final_recommend_off = (
                    self.update_recommend_off_by_limits(
                        original_recommend_off,
                        total_runs,
                        total_stops,
                        total_switches
                    )
                )

                # 构建请求
                req = extractor.build_request(
                    recommend_on,
                    weight_str
                )

                req["requests"][0]["Recommend_Off"] = (
                    final_recommend_off
                )

                # 接口参数
                params = {

                    "target_pressure":
                        req["requests"][0]["Header_Press"],

                    "target_flow":
                        req["requests"][0]["flow"],

                    "liquid_level_1":
                        req["requests"][0]["LiquidLevel1"],

                    "current_pump_group":
                        req["requests"][0]["Current_Pump_Group"],

                    "current_time":
                        req["requests"][0]["Current_Time"],

                    "model_id":
                        req["requests"][0]["model_id"],

                    "recommend_weight":
                        req["requests"][0]["Recommend_Weight"],

                    "recommend_on":
                        req["requests"][0]["Recommend_On"],

                    "recommend_off":
                        req["requests"][0]["Recommend_Off"]
                }

                # 调用策略接口
                strategy = get_pump_strategy(**params)

                # 打印策略
                print("\n🎯 返回策略结果:")

                print(
                    json.dumps(
                        strategy,
                        ensure_ascii=False,
                        indent=2
                    )
                )

                # 发布MQTT
                self.publish_strategy_result(strategy)

                print("\n⏳ 等待2秒...\n")

                # 2秒频率
                time.sleep(2)

            except Exception as e:

                print(f"❌ 处理异常: {e}")

                time.sleep(2)

# ======================================================================
# ======================= 主函数 =======================
# ======================================================================

def main():

    simulator = PumpSimulator()

    simulator.run()

if __name__ == "__main__":

    main()