import requests
import json
from datetime import datetime
def get_pump_strategy_from_server(header_press, flow, liquid_level_1, current_pump_group, current_time, 
                                  server_ip="192.168.10.184", port=5000):
    """
    从泵策略服务器获取泵组策略
    
    参数:
    - header_press: 目标压力
    - flow: 目标流量
    - liquid_level_1: 液位1
    - current_pump_group: 当前泵组状态
    - current_time: 当前时间
    - server_ip: 服务器IP地址
    - port: 服务器端口
    
    返回: 服务器返回的原始JSON数据
    """
    
    # 构造请求数据
    request_data = {
        "Header_Press": header_press,
        "flow": flow,
        "LiquidLevel1": liquid_level_1,
        "Current_Pump_Group": current_pump_group,
        "Current_Time": current_time
    }
    
    # 构建完整的请求体
    payload = {
        "requests": [request_data]
    }
    
    # 服务器地址
    url = f"http://{server_ip}:{port}/pump-strategy"
    
    try:
        # 发送POST请求
        response = requests.post(
            url, 
            json=payload,
            headers={"Content-Type": "application/json"},
            timeout=30
        )
        
        # 直接返回服务器响应
        return response.json()
        
    except requests.exceptions.RequestException as e:
        return {"error": f"请求失败: {str(e)}"}
    except json.JSONDecodeError:
        return {"error": "无法解析服务器响应"}

# 使用示例
if __name__ == "__main__":
    # 示例调用
    result = get_pump_strategy_from_server(
        header_press=0.5,          # 目标压力
        flow=5000,                  # 目标流量
        liquid_level_1=2.5,        # 液位1
        current_pump_group="010011",  # 当前泵组状态
        current_time=f"{datetime.now().hour:02d}{datetime.now().minute:02d}"  # 当前时间
    )
    
    print(result)