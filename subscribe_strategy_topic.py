import json
import paho.mqtt.client as mqtt
from datetime import datetime
import time

from final_brute_search_api import get_pump_strategy

# MQTT配置
MQTT_BROKER = "192.168.10.30"
MQTT_PORT = 1883
TOPIC_SUBSCRIBE = "pump/strategy/result"


class FastPumpExtractor:
    """极简高性能数据提取器"""

    def __init__(self, json_data):
        # 一次性构建映射（核心优化点）
        self.tag_map = {item['tag']: item['value'] for item in json_data.get('d', [])}

    def get_float(self, key, default=0.0):
        try:
            return float(self.tag_map.get(key, default))
        except:
            return default

    def get_int(self, key, default=0):
        try:
            return int(self.tag_map.get(key, default))
        except:
            return default

    def build_request(self):
        """构建目标JSON结构"""

        # ===== 核心字段 =====
        target_pressure = self.get_float("target_pressure", 0)
        real_pressure = self.get_float("Real_Pressure", 0)
        flow = self.get_float("Instant_flow", 0)
        head = self.get_float("P_Z", 0)
        liquid_level = self.get_float("Liquid_level_1", 0)

        # ===== 泵组状态（关键）=====
        pump_group_list = []
        for i in range(1, 7):
            pump_group_list.append(str(self.get_int(f"1_P{i}_QT{i}", 0)))

        pump_group = ''.join(pump_group_list)

        # ===== 当前时间 =====
        current_time = datetime.now().strftime("%H%M")

        # ===== 构建请求 =====
        request = {
            "requests": [
                {
                    "Recommend_On": "000000",
                    "Recommend_Weight": "222222",
                    "LiquidLevel1": liquid_level,
                    "FilterStepsConfig": "压力筛->流量筛->液位1筛->强制开始筛->强制关闭筛->互斥筛->时间筛->权重筛->换泵最少筛->能耗最低",
                    "Header_Press": target_pressure,
                    "LiquidLevel2": liquid_level,
                    "Current_Time": current_time,
                    "model_id": "Default_strategy",
                    "Current_Pump_Group": pump_group,
                    "flow": flow,
                    "Recommend_Off": "000000"
                }
            ],

            # ===== 附加信息（你要的当前状态）=====
            "meta": {
                "real_pressure": real_pressure,
                "total_head": head,
                "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            }
        }

        return request


class MQTTReceiver:

    def __init__(self, broker, port, topic):
        self.broker = broker
        self.port = port
        self.topic = topic
        self.client = None

    def on_connect(self, client, userdata, flags, rc):
        if rc == 0:
            print("✅ MQTT连接成功")
            client.subscribe(self.topic)
        else:
            print("❌ MQTT连接失败")

    def on_message(self, client, userdata, msg):
        try:
            print(msg.payload.decode('utf-8'))

            # # ===== 关键：处理完立即断开 =====
            # client.disconnect()

        except Exception as e:
            print(f"❌ 处理错误: {e}")
            client.disconnect()

    def start(self):
        self.client = mqtt.Client()
        self.client.on_connect = self.on_connect
        self.client.on_message = self.on_message

        print("🚀 启动MQTT监听...")
        self.client.connect(self.broker, self.port, 5)

        # 阻塞直到disconnect
        self.client.loop_forever()


def main():
    receiver = MQTTReceiver(MQTT_BROKER, MQTT_PORT, TOPIC_SUBSCRIBE)
    receiver.start()


if __name__ == "__main__":
    main()