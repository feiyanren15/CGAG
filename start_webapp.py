#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
CGaG Dataset Web Application
Interactive dataset selection and training interface
"""

import os
import sys
import webbrowser
import socket
import json
import subprocess
import threading
import time
from http.server import HTTPServer, SimpleHTTPRequestHandler
from pathlib import Path

class CGaGDatasetHandler(SimpleHTTPRequestHandler):
    def do_GET(self):
        if self.path == '/':
            self.send_response(200)
            self.send_header('Content-type', 'text/html; charset=utf-8')
            self.end_headers()
            
            html_content = """
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>CGaG Dataset Training Interface</title>
    <style>
        body { font-family: Arial, sans-serif; margin: 20px; background: #f5f5f5; }
        .container { max-width: 1400px; margin: 0 auto; background: white; padding: 30px; border-radius: 10px; box-shadow: 0 2px 10px rgba(0,0,0,0.1); }
        .header { text-align: center; margin-bottom: 30px; }
        .header h1 { color: #2c3e50; margin-bottom: 10px; }
        .section { margin: 20px 0; padding: 20px; border: 1px solid #ecf0f1; border-radius: 8px; }
        .section h2 { color: #34495e; margin-top: 0; }
        .dataset-grid { display: grid; grid-template-columns: repeat(auto-fill, minmax(300px, 1fr)); gap: 15px; margin: 20px 0; }
        .dataset-card { padding: 15px; border: 2px solid #ecf0f1; border-radius: 8px; cursor: pointer; transition: all 0.3s; }
        .dataset-card:hover { border-color: #3498db; box-shadow: 0 2px 8px rgba(0,0,0,0.1); }
        .dataset-card.selected { border-color: #27ae60; background: #d5f4e6; }
        .dataset-name { font-weight: bold; color: #2c3e50; margin-bottom: 5px; }
        .dataset-info { font-size: 0.9em; color: #7f8c8d; }
        .controls { display: flex; gap: 10px; margin: 20px 0; flex-wrap: wrap; }
        .btn { padding: 10px 20px; border: none; border-radius: 5px; cursor: pointer; font-weight: bold; }
        .btn-primary { background: #3498db; color: white; }
        .btn-success { background: #27ae60; color: white; }
        .btn-warning { background: #f39c12; color: white; }
        .btn:disabled { background: #bdc3c7; cursor: not-allowed; }
        .btn:hover:not(:disabled) { opacity: 0.8; }
        .status { padding: 10px; margin: 10px 0; border-radius: 5px; }
        .status.info { background: #d1ecf1; color: #17a2b8; }
        .status.success { background: #d5f4e6; color: #27ae60; }
        .status.warning { background: #fff3cd; color: #856404; }
        .output { background: #2c3e50; color: #ecf0f1; padding: 15px; border-radius: 5px; font-family: monospace; margin: 10px 0; max-height: 300px; overflow-y: auto; }
        .progress { width: 100%; height: 20px; background: #ecf0f1; border-radius: 10px; overflow: hidden; margin: 10px 0; }
        .progress-bar { height: 100%; background: #3498db; transition: width 0.3s; }
        .config-section { display: grid; grid-template-columns: repeat(auto-fit, minmax(200px, 1fr)); gap: 15px; margin: 15px 0; }
        .config-item { padding: 10px; background: #f8f9fa; border-radius: 5px; }
        .config-item label { display: block; font-weight: bold; margin-bottom: 5px; }
        .config-item input, .config-item select { width: 100%; padding: 5px; border: 1px solid #ddd; border-radius: 3px; }
    </style>
</head>
<body>
    <div class="container">
        <div class="header">
            <h1>CGaG Dataset Training Interface</h1>
            <p>Select datasets and configure training parameters</p>
        </div>

        <div class="section">
            <h2>Available Datasets</h2>
            <div class="status info">
                <strong>Select one or more datasets for training:</strong>
            </div>
            <div class="dataset-grid" id="dataset-grid">
                <div class="text-center">Loading datasets...</div>
            </div>
        </div>

        <div class="section">
            <h2>Training Configuration</h2>
            <div class="config-section">
                <div class="config-item">
                    <label>Batch Size:</label>
                    <input type="number" id="batch-size" value="4" min="1" max="32">
                </div>
                <div class="config-item">
                    <label>Epochs:</label>
                    <input type="number" id="epochs" value="5" min="1" max="100">
                </div>
                <div class="config-item">
                    <label>Learning Rate:</label>
                    <input type="number" id="learning-rate" value="0.0008" step="0.0001" min="0.0001" max="0.01">
                </div>
                <div class="config-item">
                    <label>Model Name:</label>
                    <input type="text" id="model-name" value="custom_model" placeholder="Enter model name">
                </div>
            </div>
        </div>

        <div class="section">
            <h2>Training Controls</h2>
            <div class="controls">
                <button class="btn btn-primary" id="btn-start-training" disabled>Start Training</button>
                <button class="btn btn-success" id="btn-test-model" disabled>Test Model</button>
                <button class="btn btn-warning" id="btn-visualize" disabled>Visualize Results</button>
            </div>
        </div>

        <div class="section">
            <h2>Training Progress</h2>
            <div id="progress-section" style="display: none;">
                <div class="progress">
                    <div class="progress-bar" id="progress-bar" style="width: 0%"></div>
                </div>
                <div id="progress-text">Ready to start training...</div>
            </div>
        </div>

        <div class="section">
            <h2>Output Log</h2>
            <div class="output" id="output-log">
                Ready to start training. Select datasets and click "Start Training".
            </div>
        </div>

        <div class="section">
            <h2>Results</h2>
            <div id="results-section">
                <div class="status info">No results yet. Complete training to see results here.</div>
            </div>
        </div>
    </div>

    <script>
        let selectedDatasets = [];
        let trainingProcess = null;

        // Load available datasets
        async function loadDatasets() {
            try {
                const response = await fetch('/api/datasets');
                if (!response.ok) {
                    throw new Error('Failed to fetch datasets');
                }
                const datasets = await response.json();
                displayDatasets(datasets);
            } catch (error) {
                console.error('Error loading datasets:', error);
                document.getElementById('dataset-grid').innerHTML = '<div class="text-center text-danger">Error loading datasets: ' + error.message + '</div>';
            }
        }

        function displayDatasets(datasets) {
            const grid = document.getElementById('dataset-grid');
            
            // Check if datasets is an array
            if (!Array.isArray(datasets)) {
                console.error('Datasets is not an array:', datasets);
                grid.innerHTML = '<div class="text-center text-danger">Error: Invalid dataset format</div>';
                return;
            }
            
            if (datasets.length === 0) {
                grid.innerHTML = '<div class="text-center text-warning">No datasets found</div>';
                return;
            }
            
            grid.innerHTML = datasets.map(dataset => `
                <div class="dataset-card" data-dataset="${dataset.name}" onclick="toggleDataset('${dataset.name}')">
                    <div class="dataset-name">${dataset.name}</div>
                    <div class="dataset-info">
                        <div>Images: ${dataset.image_count}</div>
                        <div>Size: ${dataset.size_mb} MB</div>
                        <div>Type: ${dataset.type}</div>
                    </div>
                </div>
            `).join('');
        }

        function toggleDataset(datasetName) {
            const card = document.querySelector(`[data-dataset="${datasetName}"]`);
            const index = selectedDatasets.indexOf(datasetName);
            
            if (index > -1) {
                selectedDatasets.splice(index, 1);
                card.classList.remove('selected');
            } else {
                selectedDatasets.push(datasetName);
                card.classList.add('selected');
            }
            
            updateButtonStates();
        }

        function updateButtonStates() {
            const hasSelection = selectedDatasets.length > 0;
            document.getElementById('btn-start-training').disabled = !hasSelection;
            document.getElementById('btn-test-model').disabled = !hasSelection;
            document.getElementById('btn-visualize').disabled = !hasSelection;
        }

        async function startTraining() {
            if (selectedDatasets.length === 0) {
                logOutput('Please select at least one dataset');
                return;
            }
            
            const config = {
                datasets: selectedDatasets,
                batch_size: parseInt(document.getElementById('batch-size').value),
                epochs: parseInt(document.getElementById('epochs').value),
                learning_rate: parseFloat(document.getElementById('learning-rate').value),
                model_name: document.getElementById('model-name').value
            };
            
            document.getElementById('progress-section').style.display = 'block';
            document.getElementById('btn-start-training').disabled = true;
            
            try {
                logOutput('Starting training with config: ' + JSON.stringify(config, null, 2));
                
                const response = await fetch('/api/train', {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify(config)
                });
                
                if (!response.ok) {
                    throw new Error('HTTP ' + response.status + ': ' + response.statusText);
                }
                
                const result = await response.json();
                if (result.success) {
                    logOutput('Training started successfully!');
                    monitorTraining();
                } else {
                    logOutput('Error: ' + (result.error || 'Unknown error'));
                    document.getElementById('btn-start-training').disabled = false;
                }
            } catch (error) {
                logOutput('Error starting training: ' + error.message);
                document.getElementById('btn-start-training').disabled = false;
            }
        }

        async function monitorTraining() {
            const interval = setInterval(async () => {
                try {
                    const response = await fetch('/api/training-status');
                    if (!response.ok) {
                        throw new Error('Failed to get training status');
                    }
                    const status = await response.json();
                    
                    if (status.running) {
                        updateProgress(status.progress, status.current_epoch, status.total_epochs);
                        if (status.output) {
                            logOutput(status.output);
                        }
                    } else {
                        clearInterval(interval);
                        document.getElementById('btn-start-training').disabled = false;
                        if (status.success) {
                            logOutput('Training completed successfully!');
                            loadResults();
                        } else {
                            logOutput('Training failed: ' + (status.error || 'Unknown error'));
                        }
                    }
                } catch (error) {
                    logOutput('Error monitoring training: ' + error.message);
                    clearInterval(interval);
                    document.getElementById('btn-start-training').disabled = false;
                }
            }, 5000); // Check every 5 seconds (reduced frequency)
        }

        function updateProgress(progress, current, total) {
            document.getElementById('progress-bar').style.width = progress + '%';
            document.getElementById('progress-text').textContent = `Epoch ${current}/${total} (${progress}%)`;
        }

        function logOutput(message) {
            const log = document.getElementById('output-log');
            const timestamp = new Date().toLocaleTimeString();
            log.innerHTML += `[${timestamp}] ${message}\\n`;
            log.scrollTop = log.scrollHeight;
        }

        async function loadResults() {
            try {
                const response = await fetch('/api/results');
                if (!response.ok) {
                    throw new Error('Failed to load results');
                }
                const results = await response.json();
                displayResults(results);
            } catch (error) {
                logOutput('Error loading results: ' + error.message);
            }
        }

        function displayResults(results) {
            const section = document.getElementById('results-section');
            if (results.length === 0) {
                section.innerHTML = '<div class="status info">No results available yet.</div>';
                return;
            }
            
            section.innerHTML = results.map(result => `
                <div class="dataset-card">
                    <div class="dataset-name">${result.name}</div>
                    <div class="dataset-info">
                        <div>Created: ${new Date(result.created).toLocaleString()}</div>
                        <div>Checkpoints: ${result.checkpoints.length}</div>
                        <div>Status: ${result.status}</div>
                    </div>
                </div>
            `).join('');
        }

        async function testModel() {
            if (selectedDatasets.length === 0) {
                logOutput('Please select at least one dataset');
                return;
            }
            
            try {
                logOutput('Starting model test...');
                const response = await fetch('/api/test', {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify({ datasets: selectedDatasets })
                });
                
                if (!response.ok) {
                    throw new Error('HTTP ' + response.status + ': ' + response.statusText);
                }
                
                const result = await response.json();
                if (result.success) {
                    logOutput('Model test started successfully!');
                } else {
                    logOutput('Error: ' + (result.error || 'Unknown error'));
                }
            } catch (error) {
                logOutput('Error starting test: ' + error.message);
            }
        }

        async function visualizeResults() {
            if (selectedDatasets.length === 0) {
                logOutput('Please select at least one dataset');
                return;
            }
            
            try {
                logOutput('Starting visualization...');
                const response = await fetch('/api/visualize', {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify({ datasets: selectedDatasets })
                });
                
                if (!response.ok) {
                    throw new Error('HTTP ' + response.status + ': ' + response.statusText);
                }
                
                const result = await response.json();
                if (result.success) {
                    logOutput('Visualization started successfully!');
                } else {
                    logOutput('Error: ' + (result.error || 'Unknown error'));
                }
            } catch (error) {
                logOutput('Error starting visualization: ' + error.message);
            }
        }

        // Event listeners
        document.getElementById('btn-start-training').addEventListener('click', startTraining);
        document.getElementById('btn-test-model').addEventListener('click', testModel);
        document.getElementById('btn-visualize').addEventListener('click', visualizeResults);

        // Initialize
        loadDatasets();
    </script>
</body>
</html>
            """
            self.wfile.write(html_content.encode('utf-8'))
        
        elif self.path == '/api/datasets':
            self.send_response(200)
            self.send_header('Content-type', 'application/json')
            self.end_headers()
            
            try:
                # Get available datasets
                datasets = self.get_available_datasets()
                # Ensure datasets is always an array
                if not isinstance(datasets, list):
                    datasets = []
                self.wfile.write(json.dumps(datasets).encode('utf-8'))
            except Exception as e:
                print(f"Error getting datasets: {e}")
                # Return empty array on error
                self.wfile.write(json.dumps([]).encode('utf-8'))
        
        elif self.path == '/api/training-status':
            self.send_response(200)
            self.send_header('Content-type', 'application/json')
            self.end_headers()
            
            try:
                status = self.get_training_status()
                self.wfile.write(json.dumps(status).encode('utf-8'))
            except Exception as e:
                error_response = {'error': str(e)}
                self.wfile.write(json.dumps(error_response).encode('utf-8'))
        
        elif self.path == '/api/results':
            self.send_response(200)
            self.send_header('Content-type', 'application/json')
            self.end_headers()
            
            try:
                results = self.get_training_results()
                self.wfile.write(json.dumps(results).encode('utf-8'))
            except Exception as e:
                error_response = {'error': str(e)}
                self.wfile.write(json.dumps(error_response).encode('utf-8'))
        
        else:
            super().do_GET()
    
    def do_POST(self):
        """Handle POST requests"""
        if self.path == '/api/train':
            self.send_response(200)
            self.send_header('Content-type', 'application/json')
            self.end_headers()
            
            try:
                # Start training process
                content_length = int(self.headers.get('Content-Length', 0))
                if content_length == 0:
                    raise ValueError("No content provided")
                
                post_data = self.rfile.read(content_length)
                config = json.loads(post_data.decode('utf-8'))
                
                result = self.start_training_process(config)
                self.wfile.write(json.dumps(result).encode('utf-8'))
            except Exception as e:
                error_response = {'success': False, 'error': str(e)}
                self.wfile.write(json.dumps(error_response).encode('utf-8'))
        
        elif self.path == '/api/test':
            self.send_response(200)
            self.send_header('Content-type', 'application/json')
            self.end_headers()
            
            try:
                content_length = int(self.headers.get('Content-Length', 0))
                post_data = self.rfile.read(content_length)
                config = json.loads(post_data.decode('utf-8'))
                
                result = self.start_test_process(config)
                self.wfile.write(json.dumps(result).encode('utf-8'))
            except Exception as e:
                error_response = {'success': False, 'error': str(e)}
                self.wfile.write(json.dumps(error_response).encode('utf-8'))
        
        elif self.path == '/api/visualize':
            self.send_response(200)
            self.send_header('Content-type', 'application/json')
            self.end_headers()
            
            try:
                content_length = int(self.headers.get('Content-Length', 0))
                post_data = self.rfile.read(content_length)
                config = json.loads(post_data.decode('utf-8'))
                
                result = self.start_visualize_process(config)
                self.wfile.write(json.dumps(result).encode('utf-8'))
            except Exception as e:
                error_response = {'success': False, 'error': str(e)}
                self.wfile.write(json.dumps(error_response).encode('utf-8'))
        
        else:
            self.send_response(404)
            self.end_headers()
    
    def get_available_datasets(self):
        """Get list of available datasets"""
        datasets = []
        dataset_path = 'dataset'
        
        # Add demo dataset first
        demo_path = os.path.join(dataset_path, 'demo')
        if os.path.exists(demo_path):
            demo_images_path = os.path.join(demo_path, 'images')
            if os.path.exists(demo_images_path):
                demo_persons = [d for d in os.listdir(demo_images_path) 
                              if os.path.isdir(os.path.join(demo_images_path, d))]
                for person in demo_persons:
                    person_path = os.path.join(demo_images_path, person)
                    images = [f for f in os.listdir(person_path) if f.endswith('.png')]
                    if images:
                        datasets.append({
                            'name': person,
                            'path': person_path,
                            'image_count': len(images),
                            'size_mb': self.get_directory_size_mb(person_path),
                            'type': 'demo'
                        })
        
        try:
            if os.path.exists(dataset_path):
                # Main dataset
                images_path = os.path.join(dataset_path, 'images')
                if os.path.exists(images_path):
                    image_count = sum(len(files) for _, _, files in os.walk(images_path))
                    size_mb = sum(os.path.getsize(os.path.join(root, file)) 
                                 for root, dirs, files in os.walk(images_path) 
                                 for file in files) / (1024 * 1024)
                    
                    datasets.append({
                        'name': 'Full Dataset',
                        'type': 'Complete',
                        'image_count': image_count,
                        'size_mb': round(size_mb, 1),
                        'path': dataset_path
                    })
                
                # Individual person datasets
                images_path = os.path.join(dataset_path, 'images')
                if os.path.exists(images_path):
                    for person_dir in os.listdir(images_path):
                        person_path = os.path.join(images_path, person_dir)
                        if os.path.isdir(person_path):
                            image_count = len([f for f in os.listdir(person_path) if f.endswith('.png')])
                            if image_count > 0:
                                size_mb = sum(os.path.getsize(os.path.join(person_path, f)) 
                                             for f in os.listdir(person_path) 
                                             if f.endswith('.png')) / (1024 * 1024)
                                
                                datasets.append({
                                    'name': person_dir,
                                    'type': 'Person',
                                    'image_count': image_count,
                                    'size_mb': round(size_mb, 1),
                                    'path': person_path
                                })
        except Exception as e:
            print(f"Error getting datasets: {e}")
        
        return datasets
    
    def get_directory_size_mb(self, directory_path):
        """Get directory size in MB"""
        try:
            total_size = 0
            for dirpath, dirnames, filenames in os.walk(directory_path):
                for filename in filenames:
                    filepath = os.path.join(dirpath, filename)
                    if os.path.exists(filepath):
                        total_size += os.path.getsize(filepath)
            return round(total_size / (1024 * 1024), 1)
        except Exception:
            return 0.0
    
    def start_training_process(self, config):
        """Start training process"""
        try:
            # Create temporary config file
            config_content = self.generate_config(config)
            config_path = 'CGaG/config/temp_config.yaml'
            
            with open(config_path, 'w', encoding='utf-8') as f:
                f.write(config_content)
            
            # Start training from CGaG directory
            cmd = ['python', 'train_cgag.py', '-s', 'config/temp_config.yaml']
            process = subprocess.Popen(cmd, cwd='CGaG', 
                                     stdout=subprocess.PIPE, 
                                     stderr=subprocess.PIPE, 
                                     text=True)
            
            # Store process reference
            self.server.training_process = process
            
            return {'success': True, 'message': 'Training started'}
        except Exception as e:
            return {'success': False, 'error': str(e)}
    
    def start_test_process(self, config):
        """Start test process"""
        try:
            # Use existing config or create temp one
            config_path = 'CGaG/config/test_config.yaml'
            if not os.path.exists(config_path):
                config_content = self.generate_config(config)
                config_path = 'CGaG/config/temp_test_config.yaml'
                with open(config_path, 'w', encoding='utf-8') as f:
                    f.write(config_content)
            
            # Start test from CGaG directory with correct config path
            cmd = ['python', 'test_cgag.py', '-s', os.path.basename(config_path)]
            process = subprocess.Popen(cmd, cwd='CGaG', 
                                     stdout=subprocess.PIPE, 
                                     stderr=subprocess.PIPE, 
                                     text=True)
            
            # Store process reference
            self.server.test_process = process
            
            return {'success': True, 'message': 'Test started'}
        except Exception as e:
            return {'success': False, 'error': str(e)}
    
    def start_visualize_process(self, config):
        """Start visualization process"""
        try:
            # Determine which config to use based on dataset
            datasets = config.get('datasets', [])
            is_demo = any('DEMO' in dataset for dataset in datasets)
            
            if is_demo:
                config_path = 'CGaG/config/demo_config.yaml'
            else:
                config_path = 'CGaG/config/test_config.yaml'
            
            # Check if config exists, create temp one if needed
            if not os.path.exists(config_path):
                config_content = self.generate_config(config)
                config_path = 'CGaG/config/temp_vis_config.yaml'
                with open(config_path, 'w', encoding='utf-8') as f:
                    f.write(config_content)
            
            # Start visualization from CGaG directory with correct config path
            cmd = ['python', 'visualize_cgag.py', '-s', os.path.basename(config_path)]
            process = subprocess.Popen(cmd, cwd='CGaG', 
                                     stdout=subprocess.PIPE, 
                                     stderr=subprocess.PIPE, 
                                     text=True)
            
            # Store process reference
            self.server.visualize_process = process
            
            return {'success': True, 'message': 'Visualization started'}
        except Exception as e:
            return {'success': False, 'error': str(e)}
    
    def generate_config(self, config):
        """Generate YAML config from web interface"""
        # Determine if using demo dataset
        datasets = config.get('datasets', [])
        is_demo = any('DEMO' in dataset for dataset in datasets)
        
        if is_demo:
            # Use demo dataset
            image_path = '../dataset/demo/images'
            label_path = '../dataset/demo/labels.txt'
            header = False  # Demo dataset now uses same format as main dataset
        else:
            # Use main dataset
            image_path = '../dataset/images'
            label_path = '../dataset/labels.txt'
            header = False
        
        yaml_content = f"""train:
    params:
        batch_size: {config['batch_size']}
        epoch: {config['epochs']}
        lr: {config['learning_rate']}
        device: [0]
        use_apxe: False
        latent_dim: 256
        temper: 0.07
        coeff_contrast_all: 0.2
        coeff_contrast_app: 0.1
        coeff_embedding_consistency: 1
        coeff_orth: 1
        coeff_gaze: 5
        coeff_rec: 10
        coeff_per: 1
        coeff_generate: 0.1
        coeff_discriminate: 0.1
        pool_size: 1280
        gan_mode: lsgan
    ab: False
    data:
        image_path: {image_path}
        label_path: {label_path}
        header: {str(header).lower()}
        name: mpii
        isFolder: False
    pretrain:
        enable: False
        path:
    save:
        metapath: ./checkpoint
        folder: {config['model_name']}_run
        model_name: {config['model_name']}
        step: 1
    use_tensorboard: True
    tensorboard_path: ./tensorboard/{config['model_name']}

test:
    data:
        image_path: {image_path}
        label_path: {label_path}
        name: mpii
        header: {str(header).lower()}
        isFolder: False
    data_s:
        image_path: {image_path}
        label_path: {label_path}
        name: mpii
        header: {str(header).lower()}
        isFolder: False
        big_train: False
    data_t:
        image_path: {image_path}
        label_path: {label_path}
        name: mpii
        header: {str(header).lower()}
        isFolder: False
        big_train: False
    load:
        begin_step: 1
        end_step: {config['epochs']}
        steps: 1
    savename: evaluation
    visname: visualization
"""
        return yaml_content
    
    def get_training_status(self):
        """Get current training status"""
        if hasattr(self.server, 'training_process') and self.server.training_process:
            process = self.server.training_process
            if process.poll() is None:
                # Process is still running
                # Try to read some output
                try:
                    # Read available output without blocking
                    import select
                    if hasattr(select, 'select'):
                        ready, _, _ = select.select([process.stdout], [], [], 0.1)
                        if ready:
                            output = process.stdout.read(1024)
                            if output:
                                # Parse training progress from output
                                progress_info = self.parse_training_progress(output)
                                return {
                                    'running': True,
                                    'progress': progress_info['progress'],
                                    'current_epoch': progress_info['current_epoch'],
                                    'total_epochs': progress_info['total_epochs'],
                                    'output': output
                                }
                except:
                    pass
                
                return {
                    'running': True,
                    'progress': 0,  # Start at 0%
                    'current_epoch': 1,
                    'total_epochs': 5,  # Default, will be updated from config
                    'output': 'Training in progress...'
                }
            else:
                # Process finished
                stdout, stderr = process.communicate()
                return {
                    'running': False,
                    'success': process.returncode == 0,
                    'output': stdout if process.returncode == 0 else stderr,
                    'error': stderr if process.returncode != 0 else None,
                    'return_code': process.returncode
                }
        else:
            return {
                'running': False,
                'success': False,
                'output': 'No training process',
                'error': 'No training process found - training may not have started properly'
            }
    
    def parse_training_progress(self, output):
        """Parse training progress from output"""
        import re
        
        # Default values
        progress = 0
        current_epoch = 1
        total_epochs = 5
        
        try:
            # Look for epoch pattern like "[1/5]: [10/100]"
            epoch_match = re.search(r'\[(\d+)/(\d+)\]:\s*\[(\d+)/(\d+)\]', output)
            if epoch_match:
                current_epoch = int(epoch_match.group(1))
                total_epochs = int(epoch_match.group(2))
                current_batch = int(epoch_match.group(3))
                total_batches = int(epoch_match.group(4))
                
                # Calculate progress: (epoch-1)/total_epochs + (batch/total_batches)/total_epochs
                epoch_progress = (current_epoch - 1) / total_epochs
                batch_progress = (current_batch / total_batches) / total_epochs
                progress = int((epoch_progress + batch_progress) * 100)
                
        except Exception as e:
            # If parsing fails, use default values
            pass
        
        return {
            'progress': min(progress, 100),
            'current_epoch': current_epoch,
            'total_epochs': total_epochs
        }
    
    def get_training_results(self):
        """Get training results"""
        results = []
        checkpoint_path = 'CGaG/checkpoint'
        
        try:
            if os.path.exists(checkpoint_path):
                for folder in os.listdir(checkpoint_path):
                    folder_path = os.path.join(checkpoint_path, folder)
                    if os.path.isdir(folder_path):
                        checkpoint_dir = os.path.join(folder_path, 'checkpoint')
                        checkpoints = []
                        if os.path.exists(checkpoint_dir):
                            checkpoints = [f for f in os.listdir(checkpoint_dir) if f.endswith('.pth')]
                        
                        # Check for visualization results
                        vis_results = []
                        vis_dir = os.path.join(folder_path, 'visualization')
                        if os.path.exists(vis_dir):
                            vis_results = [f for f in os.listdir(vis_dir) if f.endswith(('.png', '.jpg', '.jpeg'))]
                        
                        if checkpoints or vis_results:
                            # Fix timestamp issue - use modification time instead of creation time
                            try:
                                # Get the most recent file modification time in the folder
                                latest_time = 0
                                for root, dirs, files in os.walk(folder_path):
                                    for file in files:
                                        file_path = os.path.join(root, file)
                                        if os.path.exists(file_path):
                                            file_time = os.path.getmtime(file_path)
                                            latest_time = max(latest_time, file_time)
                                
                                # If no files found, use current time
                                if latest_time == 0:
                                    latest_time = time.time()
                                    
                                created_time = latest_time
                            except Exception:
                                # Fallback to current time if there's any error
                                created_time = time.time()
                            
                            results.append({
                                'name': folder,
                                'checkpoints': checkpoints,
                                'visualizations': vis_results,
                                'created': created_time,
                                'status': 'Completed'
                            })
        except Exception as e:
            print(f"Error getting results: {e}")
        
        return results

def find_available_port(start_port=5000):
    """Find an available port"""
    for port in range(start_port, start_port + 100):
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        result = sock.connect_ex(('127.0.0.1', port))
        sock.close()
        if result != 0:
            return port
    return None

def main():
    print("CGaG Dataset Training Interface")
    print("=" * 50)
    
    # Check CGaG
    if os.path.exists('CGaG'):
        print("CGaG source found")
    else:
        print("CGaG source not found")
    
    # Find available port
    port = find_available_port()
    if not port:
        print("No available ports found!")
        return
    
    print(f"Port {port} is available")
    
    # Start server
    server = HTTPServer(('127.0.0.1', port), CGaGDatasetHandler)
    
    print(f"Starting web server...")
    print(f"URL: http://localhost:{port}")
    print("Press Ctrl+C to stop")
    print("=" * 50)
    
    # Open browser
    def open_browser():
        time.sleep(1)
        webbrowser.open(f'http://localhost:{port}')
    
    threading.Thread(target=open_browser, daemon=True).start()
    
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("Web application stopped")
        server.shutdown()

if __name__ == "__main__":
    main()
