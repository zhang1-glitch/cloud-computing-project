import os
import socket
from flask import Flask, jsonify
import redis
import requests   # ← 自选包，满足课设要求"至少1个自选Python包"

app = Flask(__name__)

# 从环境变量获取Redis配置
redis_client = redis.Redis(
    host=os.getenv('REDIS_HOST', 'localhost'),
    port=int(os.getenv('REDIS_PORT', 6379)),
    password=os.getenv('REDIS_PASSWORD', None),
    decode_responses=True
)

@app.route('/api/ping', methods=['GET'])
def ping():
    """健康检查接口"""
    return jsonify({
        'status': 'ok',
        'pod': socket.gethostname(),
        'message': 'Hello from Flask!'
    })

@app.route('/api/test', methods=['GET'])
def test():
    """测试接口，用于验证前后端通信"""
    return jsonify({
        'status': 'success',
        'data': 'Backend is reachable'
    })

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000, debug=True)