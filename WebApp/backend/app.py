#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
CGaG Web Application Backend
Academic Research Interface for Cross-Domain Gaze Estimation
"""

import os
import json
import subprocess
import threading
import time
from datetime import datetime
from flask import Flask, request, jsonify, render_template
from flask_cors import CORS
import yaml
from pathlib import Path

app = Flask(__name__)
CORS(app)

# Configuration
CGAG_PATH = "../../CGaG"  # Path to CGaG source code
RESULTS_PATH = "../../CGaG/checkpoint"

class CGaGManager:
    """Manages CGaG training and inference operations"""
    
    def __init__(self):
        self.active_processes = {}
        self.results_history = []
    
    def get_available_configs(self):
        """Get list of available configuration files"""
        config_path = os.path.join(CGAG_PATH, "config")
        configs = []
        if os.path.exists(config_path):
            for file in os.listdir(config_path):
                if file.endswith('.yaml'):
                    configs.append({
                        'name': file,
                        'path': os.path.join(config_path, file),
                        'description': self._get_config_description(file)
                    })
        return configs
    
    import os
import json
import subprocess
import threading
import time
from datetime import datetime
from flask import Flask, request, jsonify, render_template
from flask_cors import CORS
import yaml
from pathlib import Path

# ========== 路径设置（基于 app.py 的绝对路径） ==========
BASE_DIR = Path(__file__).resolve().parent          # .../WebApp/backend
WEBAPP_DIR = BASE_DIR.parent                        # .../WebApp
ROOT_DIR = WEBAPP_DIR.parent                        # .../CGaG-MAIN

TEMPLATE_DIR = WEBAPP_DIR / "templates"             # .../WebApp/templates
STATIC_DIR   = WEBAPP_DIR / "static"                # 如需静态资源可创建该目录

# 显式指定模板/静态目录，避免默认到 backend/templates
app = Flask(
    __name__,
    template_folder=str(TEMPLATE_DIR),
    static_folder=str(STATIC_DIR)  # 没有也不影响
)
CORS(app)

# 打印确认（启动时看控制台）
print("Template dir:", TEMPLATE_DIR)
print("index.html exists:", (TEMPLATE_DIR / "index.html").exists())

# ========== 业务相关目录，避免使用 ../../ 这类相对路径 ==========
CGAG_PATH    = str(ROOT_DIR / "CGaG")                        # 原 ../../CGaG
RESULTS_PATH = str(ROOT_DIR / "CGaG" / "checkpoint")         # 原 ../../CGaG/checkpoint
print("CGAG_PATH:", CGAG_PATH)
print("RESULTS_PATH:", RESULTS_PATH)


class CGaGManager:
    """Manages CGaG training and inference operations"""

    def __init__(self):
        self.active_processes = {}
        self.results_history = []

    def get_available_configs(self):
        """Get list of available configuration files"""
        config_path = os.path.join(CGAG_PATH, "config")
        configs = []
        if os.path.exists(config_path):
            for file in os.listdir(config_path):
                if file.endswith('.yaml'):
                    configs.append({
                        'name': file,
                        'path': os.path.join(config_path, file),
                        'description': self._get_config_description(file)
                    })
        return configs

    def _get_config_description(self, config_name):
        """Get description for configuration file"""
        descriptions = {
            'test_config.yaml': 'Quick test with 2 samples, 1 epoch',
            'minimal_config.yaml': 'Minimal test with 50 samples, 2 epochs',
            'small_data_config.yaml': 'Small dataset with 1000 samples, 5 epochs',
            'real_data_config.yaml': 'Full dataset with 18,952 samples, 20 epochs',
            'mpii2mpii.yaml': 'MPII dataset training configuration',
            'eth2eth.yaml': 'ETH dataset training configuration',
            'gaze360togaze360.yaml': 'Gaze360 dataset training configuration'
        }
        return descriptions.get(config_name, 'Custom configuration')

    def start_training(self, config_name, custom_params=None):
        """Start CGaG training process"""
        process_id = f"train_{int(time.time())}"

        def run_training():
            try:
                config_path = os.path.join(CGAG_PATH, "config", config_name)
                cmd = [
                    "python",  # 确保系统 PATH 中有 python；否则改成具体 python.exe 路径
                    os.path.join(CGAG_PATH, "train_cgag.py"),
                    "-s", config_path
                ]

                # 切换到 CGaG 源码目录运行
                process = subprocess.Popen(
                    cmd,
                    cwd=CGAG_PATH,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True
                )

                self.active_processes[process_id] = {
                    'process': process,
                    'type': 'training',
                    'config': config_name,
                    'start_time': datetime.now(),
                    'status': 'running'
                }

                stdout, stderr = process.communicate()

                if process.returncode == 0:
                    self.active_processes[process_id]['status'] = 'completed'
                    self.active_processes[process_id]['output'] = stdout
                else:
                    self.active_processes[process_id]['status'] = 'failed'
                    self.active_processes[process_id]['error'] = stderr

            except Exception as e:
                self.active_processes[process_id]['status'] = 'failed'
                self.active_processes[process_id]['error'] = str(e)

        thread = threading.Thread(target=run_training, daemon=True)  # 守护线程，随主进程退出
        thread.start()
        return process_id

    def get_process_status(self, process_id):
        """Get status of a running process"""
        if process_id in self.active_processes:
            status = self.active_processes[process_id].copy()
            # 运行中时可读最新输出（可选增强）
            proc = status.get('process')
            if proc and status.get('status') == 'running' and proc.poll() is None:
                # 不阻塞地尝试读取部分缓冲（这里简单返回状态即可）
                pass
            return status
        return None

    def get_training_results(self):
        """Get available training results"""
        results = []
        if os.path.exists(RESULTS_PATH):
            for folder in os.listdir(RESULTS_PATH):
                folder_path = os.path.join(RESULTS_PATH, folder)
                if os.path.isdir(folder_path):
                    checkpoint_path = os.path.join(folder_path, "checkpoint")
                    # 如果你的保存结构不是 folder/checkpoint/*.pth，
                    # 请改这段为实际结构。例如直接在 folder_path 下找 .pth
                    search_dir = checkpoint_path if os.path.exists(checkpoint_path) else folder_path
                    checkpoints = [f for f in os.listdir(search_dir) if f.endswith('.pth')]
                    if checkpoints:
                        results.append({
                            'name': folder,
                            'checkpoints': checkpoints,
                            'path': folder_path,
                            'created': datetime.fromtimestamp(os.path.getctime(folder_path))
                        })
        return sorted(results, key=lambda x: x['created'], reverse=True)


# Initialize CGaG manager
cgag_manager = CGaGManager()

# ========== 路由 ==========
@app.route('/')
def index():
    """Main application page"""
    return render_template('index.html')

@app.route('/api/configs')
def get_configs():
    """Get available configuration files"""
    configs = cgag_manager.get_available_configs()
    return jsonify(configs)

@app.route('/api/train', methods=['POST'])
def start_training_api():
    """Start training process"""
    data = request.json or {}
    config_name = data.get('config')
    custom_params = data.get('params', {})

    if not config_name:
        return jsonify({'error': 'Configuration name required'}), 400

    process_id = cgag_manager.start_training(config_name, custom_params)
    return jsonify({'process_id': process_id, 'status': 'started'})

@app.route('/api/status/<process_id>')  # 修复：使用 <process_id> 而非 &lt;...&gt;
def get_status(process_id):
    """Get process status"""
    status = cgag_manager.get_process_status(process_id)
    if status:
        # 去掉不可序列化对象（如 Popen），否则 jsonify 会报错
        status.pop('process', None)
        return jsonify(status)
    return jsonify({'error': 'Process not found'}), 404

@app.route('/api/results')
def get_results():
    """Get training results"""
    results = cgag_manager.get_training_results()
    return jsonify(results)

@app.route('/api/system/info')
def get_system_info():
    """Get system information"""
    try:
        import torch
        import psutil

        info = {
            'python_version': f"{os.sys.version_info.major}.{os.sys.version_info.minor}.{os.sys.version_info.micro}",
            'pytorch_version': torch.__version__,
            'cuda_available': torch.cuda.is_available(),
            'cuda_version': torch.version.cuda if torch.cuda.is_available() else None,
            'gpu_count': torch.cuda.device_count() if torch.cuda.is_available() else 0,
            'gpu_name': torch.cuda.get_device_name(0) if torch.cuda.is_available() and torch.cuda.device_count() > 0 else None,
            'cpu_count': psutil.cpu_count(),
            'memory_total': psutil.virtual_memory().total,
            'memory_available': psutil.virtual_memory().available
        }
        return jsonify(info)
    except Exception as e:
        # 例如未安装 torch，会返回 500 和错误信息
        return jsonify({'error': str(e)}), 500

if __name__ == '__main__':
    print("Starting CGaG Web Application on port 8080...")
    print("Access at: http://localhost:8080")
    app.run(debug=True, host='127.0.0.1', port=8080, use_reloader=False)